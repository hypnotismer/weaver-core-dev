#!/usr/bin/env python
"""Export frozen-backbone latents for one checkpoint over a file list.

Sophonpp (dual cls) writes both pre-FC heads from the original ``*_state.pt``:
  latent_cls  -- cls_blocks / cls_token
  latent_aux  -- cls_blocks_aux / cls_token_aux
Sophon writes the single pre-FC vector ``latent``.

Each input file is mirrored under
  <out-root>/<task>/<model-name>/<path relative to /publicfs>
with the extension replaced by ``.parquet``. Rows are events that pass the
yaml test-time selection, in the same order as the source file. ``entry_idx``
is the row index in the source file before selection, so a parquet row is not
the same position as the original event unless every event passed.
"""

import os

# One BLAS thread per process. Parallelism is across files, not inside one op.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('ARROW_NUM_THREADS', '1')

import argparse
import queue
import signal
import sys
import threading
import time

import awkward as ak
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

WEAVER_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if WEAVER_ROOT not in sys.path:
    sys.path.insert(0, WEAVER_ROOT)

from utils.data.config import DataConfig
from utils.data.fileio import _read_files
from utils.data.preprocess import _apply_selection, _build_new_variables
from utils.dataset import _finalize_inputs
from utils.import_tools import import_module

_PART = import_module(
    os.path.join(WEAVER_ROOT, 'networks', 'ParticleTransformer2024Plus.py'), 'ParT')
_DUAL = import_module(
    os.path.join(WEAVER_ROOT, 'networks', 'pheno2', 'example_SophonSharedBody_dual_cls_blocks.py'),
    'SophonDual')
ParticleTransformer = _PART.ParticleTransformer
ParticleTransformer_dual_cls = _DUAL.ParticleTransformer_dual_cls

_BACKBONE = dict(
    pair_input_dim=4,
    use_pre_activation_pair=True,
    embed_dims=[128, 512, 128],
    pair_embed_dims=[64, 64, 64],
    num_heads=8,
    num_layers=8,
    num_cls_layers=2,
    block_params=None,
    cls_block_params={'dropout': 0, 'attn_dropout': 0, 'activation_dropout': 0},
    activation='gelu',
    trim=True,
    for_inference=False,
    use_amp=True,
)


def _output_path(out_root, task, model_name, src):
    rel = os.path.abspath(src)
    prefix = '/publicfs/'
    if rel.startswith(prefix):
        rel = rel[len(prefix):]
    else:
        rel = rel.lstrip('/')
    stem, _ext = os.path.splitext(rel)
    return os.path.join(out_root, task, model_name, stem + '.parquet')


def _load_mod_state(path):
    state = torch.load(path, map_location='cpu')
    if not isinstance(state, dict):
        raise RuntimeError('Checkpoint is not a state_dict: %s' % path)
    mod_state = {}
    for key, value in state.items():
        name = key[7:] if key.startswith('module.') else key
        if name.startswith('mod.'):
            mod_state[name[len('mod.'):]] = value
    if not mod_state:
        raise RuntimeError('No mod.* weights in %s' % path)
    return mod_state


def _build_model(kind, input_dim):
    if kind == 'sophopp':
        model = ParticleTransformer_dual_cls(
            input_dim=input_dim,
            num_classes=None,
            fc_params=None,
            dual_cls_blocks=True,
            **_BACKBONE)
        return model, True
    if kind == 'sophon':
        model = ParticleTransformer(
            input_dim=input_dim,
            num_classes=188,
            fc_params=[(512, 0.1)],
            **_BACKBONE)
        return model, False
    raise ValueError('Unknown model kind %s' % kind)


def _check_load(model, mod_state, kind, path):
    missing, unexpected = model.load_state_dict(mod_state, strict=False)
    missing = list(missing)
    unexpected = list(unexpected)
    if kind == 'sophopp':
        needed = ('cls_token_aux', 'cls_blocks_aux')
        absent = [name for name in needed if not any(key.startswith(name) for key in mod_state)]
        if absent:
            raise RuntimeError(
                '%s is missing original aux-head weights %s. Use net_epoch-*_state.pt, not *_state_re.pt.'
                % (path, absent))
    if missing:
        raise RuntimeError('Missing backbone weights from %s: %s' % (path, missing))
    if unexpected:
        print('Unexpected keys ignored (%d), first: %s' % (len(unexpected), unexpected[:8]))
    n_aux = sum(1 for key in mod_state if key.startswith('cls_blocks_aux') or key.startswith('cls_token_aux'))
    print('Loaded %d mod tensors from %s (aux tensors %d)' % (len(mod_state), path, n_aux))


def _prepare_file(path, data_config):
    table = _read_files([path], list(data_config.load_branches), treename=data_config.treename)
    n_raw = len(table)
    table = ak.with_field(table, np.arange(n_raw, dtype=np.int64), 'entry_idx')
    # Same branch as test: for_training=False uses test_time_selection,
    # which falls back to selection when the yaml does not override it.
    table = _apply_selection(table, data_config.test_time_selection)
    if len(table) == 0:
        return None
    entry_idx = np.asarray(ak.to_numpy(table['entry_idx']), dtype=np.int64)
    table = _build_new_variables(table, data_config.var_funcs)
    arrays = _finalize_inputs(table, data_config)
    arrays['entry_idx'] = entry_idx
    return arrays


def _is_oom(exc):
    if isinstance(exc, getattr(torch.cuda, 'OutOfMemoryError', ())):
        return True
    return isinstance(exc, RuntimeError) and 'out of memory' in str(exc).lower()


class _InferStep(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, feat, vec, msk):
        encoded, padding_mask = self.model._forward_encoder(feat, v=vec, mask=msk)
        return self.model._forward_aggregator(encoded, padding_mask)


def _enable_compile(model):
    step = _InferStep(model).eval()
    try:
        compiled = torch.compile(step, dynamic=True)
    except Exception as exc:
        print('torch.compile unavailable (%s), using eager forward' % exc, flush=True)
        return step, False
    print('torch.compile is on. The first batches are slow while kernels are built.', flush=True)
    return compiled, True


def _forward_once(step, dual, arrays, device, batch_size, compiled):
    features = arrays['_pf_features']
    vectors = arrays['_pf_vectors']
    mask = arrays['_pf_mask']
    n = features.shape[0]
    cls_parts = []
    aux_parts = []
    use_cuda = device.type == 'cuda'
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            feat = features[start:stop].to(device, non_blocking=use_cuda)
            vec = vectors[start:stop].to(device, non_blocking=use_cuda)
            msk = mask[start:stop].to(device, non_blocking=use_cuda)
            try:
                with torch.amp.autocast('cuda', enabled=use_cuda):
                    hidden = step(feat, vec, msk)
            except Exception:
                if not compiled:
                    raise
                print('Compiled forward failed, falling back to eager', flush=True)
                eager = step._orig_mod if hasattr(step, '_orig_mod') else step
                with torch.amp.autocast('cuda', enabled=use_cuda):
                    hidden = eager(feat, vec, msk)
                step = eager
                compiled = False
            if dual:
                x_cls, x_aux = hidden
                cls_parts.append(x_cls.float().cpu().numpy())
                aux_parts.append(x_aux.float().cpu().numpy())
            else:
                cls_parts.append(hidden.float().cpu().numpy())
            del feat, vec, msk, hidden
    latent_cls = np.concatenate(cls_parts, axis=0)
    latent_aux = np.concatenate(aux_parts, axis=0) if dual else None
    return latent_cls, latent_aux, step, compiled


def _forward(step, dual, arrays, device, batch_size, compiled):
    bs = batch_size
    while True:
        try:
            latent_cls, latent_aux, step, compiled = _forward_once(
                step, dual, arrays, device, bs, compiled)
            return latent_cls, latent_aux, step, compiled
        except Exception as exc:
            if device.type != 'cuda' or not _is_oom(exc) or bs <= 512:
                raise
            torch.cuda.empty_cache()
            bs = max(512, bs // 2)
            print('CUDA out of memory, retry this file at batch size %d' % bs, flush=True)


def _write(path, arrays, latent_cls, latent_aux):
    payload = {
        'entry_idx': _to_numpy(arrays['entry_idx']).astype(np.int64, copy=False),
        'truth_label': _to_numpy(arrays['truth_label']).astype(np.int64, copy=False),
        'jet_pt': _to_numpy(arrays['jet_pt']).astype(np.float32, copy=False),
        'jet_sdmass': _to_numpy(arrays['jet_sdmass']).astype(np.float32, copy=False),
        'latent_cls': np.asarray(latent_cls, dtype=np.float32),
    }
    if latent_aux is not None:
        payload['latent_aux'] = np.asarray(latent_aux, dtype=np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    ak.to_parquet(ak.Array(payload), tmp)
    os.replace(tmp, path)


def _default_workers():
    # train_Sophon_finetune_{xww,wcharge}.sh test uses --num-workers 4.
    # Two jobs share the node, so each keeps that same worker count.
    return 4


def _to_tensor(value):
    return torch.from_numpy(np.ascontiguousarray(value))


def _to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class _FileIter(IterableDataset):
    """Test-style loader: each worker owns a slice of files and yields batches.

    Same split as ``test_load`` (``fetch_by_files``, ``fetch_step=1``).
    A file stays on one worker, so its batches stay in source order.
    The last flag tells the main process when that file can be written.
    """

    def __init__(self, files, data_config, batch_size):
        self.files = list(files)
        self.data_config = data_config
        self.batch_size = batch_size

    def __iter__(self):
        files = self.files
        worker = torch.utils.data.get_worker_info()
        if worker is not None:
            files = files[worker.id::worker.num_workers]
        for src in files:
            print('Reading %s' % src, flush=True)
            arrays = _prepare_file(src, self.data_config)
            if arrays is None:
                yield src, None, True
                continue
            n = int(arrays['entry_idx'].shape[0])
            for start in range(0, n, self.batch_size):
                stop = min(start + self.batch_size, n)
                batch = {key: _to_tensor(value[start:stop]) for key, value in arrays.items()}
                yield src, batch, stop == n


class _AsyncWriter:
    def __init__(self):
        self._queue = queue.Queue(maxsize=2)
        self.error = None
        self._thread = threading.Thread(target=self._loop, name='parquet-writer', daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                _write(*item)
            except Exception as exc:
                self.error = exc
                return

    def submit(self, dest, arrays, latent_cls, latent_aux):
        payload = (
            dest,
            {
                'entry_idx': arrays['entry_idx'],
                'truth_label': arrays['truth_label'],
                'jet_pt': arrays['jet_pt'],
                'jet_sdmass': arrays['jet_sdmass'],
            },
            latent_cls,
            latent_aux,
        )
        while True:
            if self.error is not None:
                raise self.error
            if not self._thread.is_alive():
                raise RuntimeError('Parquet writer stopped')
            try:
                self._queue.put(payload, timeout=1)
                return
            except queue.Full:
                continue

    def close(self):
        if self._thread.is_alive():
            try:
                self._queue.put(None, timeout=30)
            except queue.Full:
                pass
            self._thread.join(timeout=120)
        if self.error is not None:
            raise self.error


def _abort(loader, message):
    """Kill DataLoader workers and exit. Joining them deadlocks after Ctrl+C."""
    print(message, flush=True)
    iterator = getattr(loader, '_iterator', None) if loader is not None else None
    workers = getattr(iterator, '_workers', None) or []
    for worker in workers:
        if worker.is_alive():
            worker.kill()
    try:
        with open('/proc/%d/task/%d/children' % (os.getpid(), os.getpid())) as handle:
            children = handle.read().split()
    except OSError:
        children = []
    for token in children:
        try:
            os.kill(int(token), signal.SIGKILL)
        except OSError:
            pass
    os._exit(130)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=('wcharge', 'xww'))
    parser.add_argument('--data-config', required=True)
    parser.add_argument('--model-kind', required=True, choices=('sophopp', 'sophon'))
    parser.add_argument('--model-name', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--file-list', required=True, help='Text file, one input path per line')
    parser.add_argument('--out-root', default='/publicfs/cms/user/kouzx/Sophonpp_infer')
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--num-workers', type=int, default=_default_workers(),
                        help='DataLoader workers, same role as --num-workers in weaver test.')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.num_workers < 0:
        raise RuntimeError('--num-workers must be >= 0')

    with open(args.file_list) as handle:
        files = [line.strip() for line in handle if line.strip() and not line.startswith('#')]
    if not files:
        raise RuntimeError('Empty file list: %s' % args.file_list)

    data_config = DataConfig.load(args.data_config, load_observers=True)
    input_dim = len(data_config.input_dicts['pf_features'])
    model, dual = _build_model(args.model_kind, input_dim)
    mod_state = _load_mod_state(args.checkpoint)
    _check_load(model, mod_state, args.model_kind, args.checkpoint)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(1)
    model.to(device)
    model.eval()

    n_skip = 0
    todo = []
    for src in files:
        dest = _output_path(args.out_root, args.task, args.model_name, src)
        empty_mark = dest + '.empty'
        if not args.overwrite and (os.path.exists(dest) or os.path.exists(empty_mark)):
            n_skip += 1
            continue
        if not os.path.exists(src):
            raise RuntimeError('Missing input file %s' % src)
        todo.append(src)

    n_workers = min(args.num_workers, len(todo))
    print(
        'Device %s, files %d (todo %d, skip %d), kind=%s dual=%s, batch=%d, workers=%d'
        % (device, len(files), len(todo), n_skip, args.model_kind, dual, args.batch_size, n_workers),
        flush=True)
    if not todo:
        print('Finished %s: wrote 0, skipped %d existing' % (args.model_name, n_skip), flush=True)
        return

    step, compiled = _enable_compile(model)

    # test_load: fetch_by_files + fetch_step=1, DataLoader pin_memory, drop_last=False.
    # batch_size=None keeps one file intact so each parquet stays aligned with its source.
    loader_kwargs = dict(
        batch_size=None,
        num_workers=n_workers,
        pin_memory=(device.type == 'cuda'),
    )
    if n_workers > 0:
        loader_kwargs['prefetch_factor'] = 2
    loader = DataLoader(_FileIter(todo, data_config, args.batch_size), **loader_kwargs)
    signal.signal(signal.SIGINT, lambda signum, frame: _abort(loader, 'Interrupted, killing workers'))
    signal.signal(signal.SIGTERM, lambda signum, frame: _abort(loader, 'Terminated, killing workers'))
    print('Workers started. The first line appears after a file has been read.', flush=True)

    n_done = 0
    n_events_done = 0
    t_run = time.perf_counter()
    last_print = t_run
    writer = _AsyncWriter()
    failed = None
    parts = {}
    try:
        for src, arrays, is_last in loader:
            dest = _output_path(args.out_root, args.task, args.model_name, src)
            if arrays is None:
                print('No events after selection: %s' % src, flush=True)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                open(dest + '.empty', 'a').close()
                n_done += 1
                continue
            latent_cls, latent_aux, step, compiled = _forward(
                step, dual, arrays, device, args.batch_size, compiled)
            slot = parts.get(src)
            if slot is None:
                slot = {
                    'entry_idx': [], 'truth_label': [], 'jet_pt': [], 'jet_sdmass': [],
                    'latent_cls': [], 'latent_aux': [],
                }
                parts[src] = slot
            slot['entry_idx'].append(_to_numpy(arrays['entry_idx']))
            slot['truth_label'].append(_to_numpy(arrays['truth_label']))
            slot['jet_pt'].append(_to_numpy(arrays['jet_pt']))
            slot['jet_sdmass'].append(_to_numpy(arrays['jet_sdmass']))
            slot['latent_cls'].append(latent_cls)
            if latent_aux is not None:
                slot['latent_aux'].append(latent_aux)
            n_events_done += int(latent_cls.shape[0])
            del arrays, latent_cls, latent_aux
            now = time.perf_counter()
            if not is_last and now - last_print < 5:
                continue
            last_print = now
            print(
                'Processed %d events, running %.0f ev/s, current %s'
                % (n_events_done, n_events_done / max(now - t_run, 1e-6), os.path.basename(src)),
                flush=True)
            if not is_last:
                continue
            merged = {key: np.concatenate(slot[key], axis=0) for key in slot if slot[key]}
            if merged['latent_cls'].shape[0] != merged['entry_idx'].shape[0]:
                raise RuntimeError('Row mismatch for %s' % src)
            writer.submit(dest, merged, merged['latent_cls'], merged.get('latent_aux'))
            n_file = int(merged['entry_idx'].shape[0])
            del parts[src], merged
            n_done += 1
            dt = time.perf_counter() - t_run
            print(
                'Wrote %d events, running %.0f ev/s -> %s'
                % (n_file, n_events_done / max(dt, 1e-6), dest),
                flush=True)
    except KeyboardInterrupt:
        _abort(loader, 'Interrupted, killing workers')
    except Exception as exc:
        failed = exc
    try:
        writer.close()
    except Exception as exc:
        if failed is None:
            failed = exc
    if failed is not None:
        raise failed
    print('Finished %s: wrote %d, skipped %d existing' % (args.model_name, n_done, n_skip), flush=True)


if __name__ == '__main__':
    main()
