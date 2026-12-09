"""VR-only Parquet adapters. Shared utils/ sources are imported without mutation."""
import copy
import math
from pathlib import Path
import numpy as np
import awkward as ak
from concurrent.futures import ThreadPoolExecutor

from utils.data.config import DataConfig as BaseDataConfig, _md5
from utils.data.fileio import _attach_source_entry_idx
from utils.data.preprocess import (WeightMaker as BaseWeightMaker, _apply_selection,
                                   _build_new_variables, _clean_up)
from utils.data.tools import _concat, _get_variable_names
from utils.dataset import (SimpleIterDataset as BaseDataset, _SimpleIter as BaseIter,
                           _finalize_inputs, _get_reweight_indices)
from utils.logger import _logger, warn_once


def auto_config_path(data_config_file):
    # Match SimpleIterDataset's naming: the hash is of the source YAML bytes.
    return Path(str(data_config_file).replace('.yaml', '.%s.auto.yaml' % _md5(data_config_file)))


class DataConfig(BaseDataConfig):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        weights = self.options.get('weights') or {}
        self.reweight_slice_axis = weights.get('reweight_slice_axis')
        if self.reweight_slice_axis is not None:
            if self.reweight_slice_axis not in self.reweight_branches:
                raise ValueError('reweight_slice_axis must be one of the reweight_vars')
            if self.reweight_method != 'flat':
                raise ValueError('VR R-slice weighting requires the flat method')


def _read_parquet(filepath, branches, load_range=None):
    import pyarrow.parquet as pq
    branches = list(branches)
    columns = branches
    with pq.ParquetFile(filepath) as parquet:
        metadata = parquet.metadata
        n_full = metadata.num_rows
        if 'entry_idx' in branches and 'entry_idx' not in parquet.schema_arrow.names:
            columns = [b for b in branches if b != 'entry_idx']
        start, stop = 0, n_full
        if load_range is not None:
            start = math.trunc(load_range[0] * n_full)
            stop = max(start + 1, math.trunc(load_range[1] * n_full))
            start, stop, _ = slice(start, stop).indices(n_full)
        groups, offset, first_offset = [], 0, 0
        for index in range(metadata.num_row_groups):
            end = offset + metadata.row_group(index).num_rows
            if offset < stop and end > start:
                if not groups:
                    first_offset = offset
                groups.append(index)
            offset = end
        if not groups:
            empty_groups = [0] if metadata.num_row_groups else None
            outputs = ak.from_parquet(filepath, columns=columns, row_groups=empty_groups)[:0]
            return _attach_source_entry_idx(outputs, start, branches)
    # Keep the existing source-entry bookkeeping while pruning unused row groups.
    outputs = ak.from_parquet(filepath, columns=columns, row_groups=groups)
    outputs = outputs[start - first_offset:stop - first_offset]
    return _attach_source_entry_idx(outputs, start, branches)



def _read_files(filelist, branches, load_ranges=None, show_progressbar=False, **kwargs):
    arrays = []
    for index, path in enumerate(filelist):
        if not str(path).endswith('.parquet'):
            raise ValueError('The VR cache reader accepts Parquet only: ' + str(path))
        interval = None if load_ranges is None else load_ranges[index]
        arrays.append(_read_parquet(path, branches, interval))
    if not arrays:
        raise RuntimeError('No VR Parquet files to read')
    return _concat(arrays)


def _build_weights(table, data_config, reweight_hists=None, warn=_logger.warning):
    if data_config.weight_name is None:
        raise RuntimeError('Error when building weights: `weight_name` is None!')
    if data_config.use_precomputed_weights:
        return ak.to_numpy(table[data_config.weight_name])
    else:
        branches, bins = data_config.reweight_branches, data_config.reweight_bins
        rwgt_sel = None
        if data_config.reweight_discard_under_overflow:
            rwgt_sel = np.ones(len(table), dtype=bool)
            for branch, edges in zip(branches, bins):
                rwgt_sel = rwgt_sel & (table[branch] >= min(edges)) & (table[branch] <= max(edges))
        # init w/ wgt=0: events not belonging to any class in `reweight_classes` will get a weight of 0 at the end
        wgt = np.zeros(len(table), dtype='float32')
        sum_evts = 0
        if reweight_hists is None:
            reweight_hists = data_config.reweight_hists
        for label, hist in reweight_hists.items():
            pos = table[label] == 1
            if rwgt_sel is not None:
                pos = (pos & rwgt_sel)
            indices = tuple(np.clip(np.digitize(ak.to_numpy(table[branch][pos]), edges) - 1,
                                    a_min=0, a_max=len(edges) - 2)
                            for branch, edges in zip(branches, bins))
            wgt[pos] = hist[indices]
            sum_evts += np.sum(pos)
        if sum_evts != len(table):
            warn(
                'Not all selected events used in the reweighting. '
                'Check consistency between `selection` and `reweight_classes` definition, or with the `reweight_vars` binnings '
                '(under- and overflow bins are discarded by default, unless `reweight_discard_under_overflow` is set to `False` in the `weights` section).',
            )
        if data_config.reweight_basewgt:
            wgt *= ak.to_numpy(table[data_config.basewgt_name])
        return wgt



class WeightMaker(BaseWeightMaker):
    def read_file(self, filelist):
        self.keep_branches = set(self._data_config.reweight_branches + self._data_config.reweight_classes)
        if self._data_config.reweight_basewgt:
            self.keep_branches.add(self._data_config.basewgt_name)
        self.load_branches = set()

        # 递归收集所有依赖的新变量
        def collect_dependencies(var_name, collected_vars):
            if var_name in collected_vars:
                return
            collected_vars.add(var_name)
            if var_name in self._data_config.var_funcs:
                expr = self._data_config.var_funcs[var_name]
                dependencies = _get_variable_names(expr)
                for dep in dependencies:
                    if dep in self._data_config.var_funcs:
                        collect_dependencies(dep, collected_vars)
                    else:
                        self.load_branches.add(dep)
            else:
                self.load_branches.add(var_name)

        # 收集所有需要的新变量及其依赖
        all_needed_vars = set()
        for k in self.keep_branches:
            collect_dependencies(k, all_needed_vars)

        if self._data_config.selection:
            self.load_branches.update(_get_variable_names(self._data_config.selection))
        _logger.debug('[WeightMaker] keep_branches:\n  %s', ','.join(self.keep_branches))
        _logger.debug('[WeightMaker] all_needed_vars:\n  %s', ','.join(all_needed_vars))
        _logger.debug('[WeightMaker] load_branches:\n  %s', ','.join(self.load_branches))
        table = _read_files(filelist, self.load_branches, show_progressbar=True, treename=self._data_config.treename)
        table = _apply_selection(table, self._data_config.selection)
        table = _build_new_variables(
            table, {k: v for k, v in self._data_config.var_funcs.items() if k in all_needed_vars})
        table = _clean_up(table, self.load_branches - all_needed_vars)
        return table


    def _make_raw_hists(self, table):
        branches, bins = self._data_config.reweight_branches, self._data_config.reweight_bins
        if not self._data_config.reweight_discard_under_overflow:
            # clip variables to be within bin ranges
            for branch, edges in zip(branches, bins):
                _logger.info('Clipping `%s` to [%s, %s] to compute the shapes for reweighting.',
                             branch, min(edges), max(edges))
                table[branch] = np.clip(table[branch], min(edges), max(edges))

        _logger.info('Using %d events to make weights', len(table))

        sum_evts = 0
        raw_hists = {}
        for label in self._data_config.reweight_classes:
            pos = (table[label] == 1)
            values = np.column_stack([ak.to_numpy(table[branch][pos]) for branch in branches])
            hist, _ = np.histogramdd(values, bins=bins)
            sum_evts += hist.sum()
            if self._data_config.reweight_basewgt:
                w = ak.to_numpy(table[self._data_config.basewgt_name][pos])
                hist, _ = np.histogramdd(values, weights=w, bins=bins)
            raw_hists[label] = hist.astype('float32')
        return raw_hists, sum_evts, len(table)


    def _make_weights_from_raw_hists(self, raw_hists, sum_evts, total_events, table=None):
        cfg = self._data_config
        axis_name = cfg.reweight_slice_axis
        if axis_name is None:
            # The baseline flat formula is reused on populated classes only.
            present = [name for name in cfg.reweight_classes if np.any(raw_hists[name] > 0)]
            if not present:
                raise ValueError('No populated classes found when making reweight histograms')
            options = copy.deepcopy(cfg.options)
            class_weights = dict(zip(cfg.reweight_classes, cfg.class_weights))
            options['weights']['reweight_classes'] = present
            options['weights']['class_weights'] = [class_weights[name] for name in present]
            engine = BaseWeightMaker([], DataConfig(print_info=False, **options))
            calculated = engine._make_weights_from_raw_hists(
                {name: raw_hists[name] for name in present}, sum_evts, total_events, table=table)
            return {name: calculated[name] if name in calculated else np.zeros_like(hist)
                    for name, hist in raw_hists.items()}
        axis = cfg.reweight_branches.index(axis_name)
        bins = cfg.reweight_bins[axis]
        result = {name: np.zeros_like(hist) for name, hist in raw_hists.items()}
        options = copy.deepcopy(cfg.options)
        options['weights'].pop('reweight_slice_axis', None)
        options['weights']['reweight_vars'].pop(axis_name)
        engine = WeightMaker([], DataConfig(print_info=False, **options))
        populated = False
        for index in range(len(bins)-1):
            sliced = {name: np.take(hist,index,axis=axis) for name,hist in raw_hists.items()}
            count = sum(hist.sum() for hist in sliced.values())
            if count == 0:
                continue
            populated = True
            subset = None
            if table is not None:
                values = ak.to_numpy(table[axis_name])
                slots = np.clip(np.digitize(values,bins)-1,0,len(bins)-2)
                selected = slots == index
                if cfg.reweight_discard_under_overflow:
                    selected &= (values >= bins[0]) & (values <= bins[-1])
                subset = table[selected]
            calculated = engine._make_weights_from_raw_hists(sliced,count,count,table=subset)
            selection = [slice(None)]*len(cfg.reweight_bins)
            selection[axis] = index
            for name in result:
                result[name][tuple(selection)] = calculated[name]
        if not populated:
            raise ValueError('No populated classes found when making reweight histograms')
        return result


def _preprocess(table, config, options):
    if len(table) == 0:
        return {}, np.empty(0,dtype=np.int64)
    table = _apply_selection(table,config.selection if options['training'] else config.test_time_selection)
    if len(table) == 0:
        return {}, np.empty(0,dtype=np.int64)
    table = _build_new_variables(table,config.var_funcs)
    if config.label_type != 'custom':
        raise ValueError('VR training expects custom classification/regression targets')
    count = config.options['labels'].get('num_classes')
    truth = ak.to_numpy(table[config.label_names[0]])
    if count is not None and np.any((truth < 0) | (truth >= count)):
        raise ValueError('Invalid VR classification target')
    if options['reweight'] and config.weight_name is not None:
        weights = _build_weights(table,config,warn=warn_once)
        indices = _get_reweight_indices(weights,up_sample=options['up_sample'],
                                        weight_scale=options['weight_scale'],max_resample=options['max_resample'])
    else:
        indices = np.arange(len(table))
    if options['shuffle']:
        np.random.shuffle(indices)
    return _finalize_inputs(table,config),indices


def _load_next(config,files,ranges,options):
    return _preprocess(_read_files(files,config.load_branches,ranges),config,options)


class VRIter(BaseIter):
    def _try_get_next(self, init=False):
        if self.ipos >= len(self.load_filelist_and_ranges):
            if init:
                raise RuntimeError('Nothing to load for VR worker')
            if self._infinity_mode and not self._in_memory:
                self.restart()
            else:
                self.prefetch = None
            return
        files,ranges = self.load_filelist_and_ranges[self.ipos]
        if self._async_load:
            if hasattr(self,'executor'):
                self.executor.shutdown(wait=False)
                del self.prefetch
                del self.executor
            self.executor = ThreadPoolExecutor(max_workers=1)
            self.prefetch = self.executor.submit(_load_next,self._data_config,files,ranges,self._sampler_options)
        else:
            self.prefetch = _load_next(self._data_config,files,ranges,self._sampler_options)
        self.ipos += 1


class VRDataset(BaseDataset):
    def __init__(self,file_dict,data_config_file,for_training=True,**kwargs):
        data_config_file = str(data_config_file)
        auto_file = auto_config_path(data_config_file)
        config = DataConfig.load(auto_file if auto_file.exists() else data_config_file)
        if for_training and config.weight_name and config.reweight_hists is None:
            raise ValueError('Prepare VR MD weights with scripts/prepare_vr_training.py before training')
        if config._missing_standardization_info:
            raise ValueError('VR cache requires fixed manual standardization')
        super().__init__(file_dict,data_config_file,for_training=for_training,**kwargs)

    def __iter__(self):
        if self._iters is None:
            return VRIter(**{key:copy.deepcopy(self.__dict__[key]) for key in self._init_args})
        import torch.utils.data
        info = torch.utils.data.get_worker_info()
        worker = info.id if info is not None else 0
        if worker not in self._iters:
            self._iters[worker] = VRIter(**{key:copy.deepcopy(self.__dict__[key]) for key in self._init_args})
        return self._iters[worker]
