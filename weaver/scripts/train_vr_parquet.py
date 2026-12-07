#!/usr/bin/env python3
"""Use the existing trainer with the VR-specific Dataset in this entrypoint only."""
import importlib.util
from pathlib import Path
import sys

WEAVER = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(WEAVER))
from vr_parquet_data import VRDataset


def load_trainer():
    spec = importlib.util.spec_from_file_location('vr_train_entry',WEAVER/'train.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # Select the Dataset in this private trainer instance. No shared module is patched.
    module.SimpleIterDataset = VRDataset
    return module


if __name__ == '__main__':
    load_trainer().main()
