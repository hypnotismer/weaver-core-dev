#!/usr/bin/env python3
"""Reuse MD weights or fit them from the available VR Parquet training events."""
import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sys

WEAVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEAVER))
from vr_parquet_data import DataConfig, WeightMaker, auto_config_path
from utils.logger import _configLogger

TRAIN_SELECTION = 'event_split<8000'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parquet_files(data_dir, samples):
    """Use the same sample directories as before, without per-file metadata."""
    return {sample: sorted(str(p) for p in (data_dir / sample).glob('*.parquet'))
            for sample in samples}


def prepare_weights(cfg, data_dir, samples, output, provenance, remake=False):
    """Save weights into a base-selection config so validation remains disjoint."""
    output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = output.with_suffix('.provenance.json')
    with output.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not remake and output.exists() and sidecar.exists():
            saved = json.loads(sidecar.read_text())
            if saved.get('key') != provenance['key'] or saved.get('prepared_sha256') != digest(output):
                raise ValueError('Prepared config differs from its source/provenance; choose a new prefix or VR_REMAKE_WEIGHTS=1')
            # The trainer loads this YAML; avoid parsing the weight tables twice.
            print('Reusing prepared MD weights: ' + str(output), flush=True)
            return
        if not remake and (output.exists() or sidecar.exists()):
            raise ValueError('Incomplete prepared config; inspect it or set VR_REMAKE_WEIGHTS=1')
        file_dict = parquet_files(data_dir, samples)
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
    cfg = DataConfig.load(args.config)
    if args.check_only:
        # Only an explicit check inspects Parquet schemas. A normal launch with
        # cached weights does not need to scan the dataset before torchrun.
        import pyarrow.parquet as pq
        files = parquet_files(args.data_dir, manifest['samples'])
        for sample, paths in files.items():
            if not paths:
                raise SystemExit(f'No Parquet files in {args.data_dir / sample}')
            missing = set(cfg.load_branches) - set(pq.read_schema(paths[0]).names)
            if missing:
                raise ValueError(f'Missing Parquet columns in {sample}: {sorted(missing)}')
        print(f'{len(files)} samples, {sum(map(len, files.values()))} Parquet files, '
              'one schema checked per sample', flush=True)
        return
    if args.output is None:
        args.output = auto_config_path(args.config)
    provenance = dict(base_config_sha256=digest(args.config), manifest_sha256=digest(args.manifest),
                      cache_fingerprint=manifest['fingerprint'], train_selection=TRAIN_SELECTION)
    provenance['key'] = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    log_file = args.log_file if args.log_file is not None else args.output.parent/'prepare_weights.log'
    _configLogger('weaver', filename=str(log_file))
    prepare_weights(cfg, args.data_dir, manifest['samples'], args.output, provenance,
                    remake=args.remake_weights)


if __name__ == '__main__':
    main()
