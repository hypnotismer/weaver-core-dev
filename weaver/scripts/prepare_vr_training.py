#!/usr/bin/env python3
"""Validate a frozen VR cache and fit MD weights using training events only."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

WEAVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEAVER))
from vr_parquet_data import DataConfig, WeightMaker, auto_config_path
from utils.logger import _configLogger

INPUTS = ('cpf_features', 'cpf_vectors', 'cpf_mask', 'npf_features', 'npf_vectors', 'npf_mask',
          'sv_features', 'sv_vectors', 'sv_mask', 'jet_features')
TRAIN_SELECTION = 'event_split<8000'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_config(config, manifest):
    cfg = DataConfig.load(config)
    if tuple(cfg.input_names) != INPUTS or cfg.input_dicts['jet_features'] != ['fj_jetR']:
        raise ValueError('Expected the nine particle groups followed by the continuous R input')
    if cfg.options['labels']['num_classes'] != 375 or len(cfg.label_names) != 3:
        raise ValueError('Expected 375 classes and two regression targets')
    if cfg.reweight_branches != ('fj_pt', 'fj_sdmass', 'fj_jetR') or cfg.reweight_slice_axis != 'fj_jetR':
        raise ValueError('Expected independent pT/mass reweighting in each R slice')
    missing = set(cfg.load_branches) - set(manifest['columns'])
    if missing:
        raise ValueError('Config requires columns absent from the cache: ' + str(sorted(missing)))
    return cfg


def audit(data_dir, manifest, workers=8):
    """Check every expected file and matching completion marker; no bulk data reads."""
    candidates, missing, file_dict = [], [], {}
    for sample, records in manifest['samples'].items():
        folder = data_dir / sample
        try:
            with os.scandir(folder) as entries:
                names = {entry.name for entry in entries}
        except FileNotFoundError:
            names = set()
        expected_names = {stem + '.parquet' for stem, _, _ in records}
        extra = {name for name in names if name.endswith('.parquet')} - expected_names
        if extra:
            raise ValueError(f'Unexpected Parquet files in {folder}: {sorted(extra)[:5]}')
        file_dict[sample] = []
        for stem, size, mtime in records:
            path = folder / (stem + '.parquet')
            if path.name not in names or stem + '.done.json' not in names:
                missing.append(str(path))
            else:
                candidates.append((path, size, mtime))
                file_dict[sample].append(str(path))

    def verify(record):
        path, size, mtime = record
        try:
            info = json.loads(path.with_suffix('.done.json').read_text())
            if (info.get('fingerprint') != manifest['fingerprint'] or info.get('source_size') != size
                    or info.get('source_mtime_ns') != mtime or info.get('output_bytes') != path.stat().st_size):
                return str(path), 0, 0
            return None, info['rows'], info['output_bytes']
        except (OSError, ValueError, KeyError):
            return str(path), 0, 0

    rows = output_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for error, count, size in pool.map(verify, candidates):
            if error:
                missing.append(error)
            else:
                rows += count
                output_bytes += size
    summary = dict(total_files=manifest['total_files'], valid_files=manifest['total_files']-len(missing),
                   incomplete_files=len(missing), rows=rows, output_bytes=output_bytes,
                   first_incomplete=missing[:8])
    return file_dict, summary


def prepare_weights(cfg, file_dict, output, provenance, remake=False):
    """Save weights into a base-selection config so validation remains disjoint."""
    output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = output.with_suffix('.provenance.json')
    with output.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not remake and output.exists() and sidecar.exists():
            saved = json.loads(sidecar.read_text())
            if saved.get('key') != provenance['key'] or saved.get('prepared_sha256') != digest(output):
                raise ValueError('Prepared config differs from its source/provenance; choose a new prefix or VR_REMAKE_WEIGHTS=1')
            cached = DataConfig.load(output)
            if cached.reweight_hists is None or cached.selection != cfg.selection:
                raise ValueError('Prepared config has missing weights or changed selection')
            print('Reusing prepared MD weights: ' + str(output), flush=True)
            return
        if not remake and (output.exists() or sidecar.exists()):
            raise ValueError('Incomplete prepared config; inspect it or set VR_REMAKE_WEIGHTS=1')
        fit_options = copy.deepcopy(cfg.options)
        fit_options['selection'] = f'({cfg.selection}) & ({TRAIN_SELECTION})'
        fit_cfg = DataConfig(print_info=False, **fit_options)
        fit_cfg = WeightMaker(file_dict, fit_cfg).produce()
        # Keep the base selection for train.py to apply train/val masks separately.
        cfg.options['weights']['reweight_hists'] = {key: value.tolist() for key, value in fit_cfg.reweight_hists.items()}
        temporary = output.with_suffix('.yaml.tmp')
        cfg.dump(temporary)
        temporary.replace(output)
        provenance['prepared_sha256'] = digest(output)
        tmp_meta = sidecar.with_suffix('.json.tmp')
        tmp_meta.write_text(json.dumps(provenance, indent=2)+'\n')
        tmp_meta.replace(sidecar)
        print('Prepared MD weights from event_split<8000: ' + str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--output', type=Path, help='defaults to <config>.<source-md5>.auto.yaml')
    parser.add_argument('--log-file', type=Path, help='weight log path; defaults to next to the output YAML')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--remake-weights', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    cfg = validate_config(args.config, manifest)
    file_dict, summary = audit(args.data_dir, manifest)
    print(json.dumps(summary, indent=2), flush=True)
    if summary['incomplete_files']:
        raise SystemExit('VR cache is incomplete. Finish conversion before starting full training.')
    import pyarrow.parquet as pq
    for sample, paths in file_dict.items():
        schema = pq.read_schema(paths[0])
        absent = set(cfg.load_branches) - set(schema.names)
        if absent:
            raise ValueError(f'Missing Parquet columns in {sample}: {sorted(absent)}')
    print('PASS: cache completeness, schema, 375 classes, 2 targets, and continuous R input', flush=True)
    if args.check_only:
        return
    if args.output is None:
        args.output = auto_config_path(args.config)
    provenance = dict(base_config_sha256=digest(args.config), manifest_sha256=digest(args.manifest),
                      cache_fingerprint=manifest['fingerprint'], train_selection=TRAIN_SELECTION)
    provenance['key'] = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    log_file = args.log_file if args.log_file is not None else args.output.parent/'prepare_weights.log'
    _configLogger('weaver', filename=str(log_file))
    prepare_weights(cfg, file_dict, args.output, provenance, remake=args.remake_weights)


if __name__ == '__main__':
    main()
