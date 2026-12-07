#!/usr/bin/env python
"""Merge raw xww training files into one parquet per directory.

Source is the original ROOT / JetClassII parquet, not the latent export.
Training files only: signal ntuples 0-63, QCD_0000-0055.
entry_idx is the row number in that source file before the kinematic cut.
Kept events also pass
  (jet_pt > 200) & (jet_pt < 2500) & (jet_sdmass > 20) & (jet_sdmass < 500)
which is the selection used in training.
  train0p5k: entry_idx % 1000 == 0
  train5k:   entry_idx % 100 == 0
  train50k:  entry_idx % 10 == 0
Signal jet_label is the value training injects from the file path.

Output under /publicfs/cms/user/kouzx/Sophonpp_infer/xww/{train0p5k,train5k,train50k}/
with condor_output/tagger_ext/<ratio>_ntuple/train.parquet
and datasets/JetClassII/Pythia/QCD.parquet.
"""

import os
import time

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import uproot

OUT_ROOT = "/publicfs/cms/user/kouzx/Sophonpp_infer/xww"
HWW = "/publicfs/cms/user/licq/condor_output/tagger_ext"
QCD_DIR = "/publicfs/cms/user/licq/datasets/JetClassII/Pythia"

SUBSETS = (("train0p5k", 1000), ("train5k", 100), ("train50k", 10))
RATIOS = (("0p2", 10000), ("0p4", 10001), ("0p6432", 10002), ("0p8", 10003))


def _selected(table, mod, jet_label=None):
    idx = np.arange(len(table), dtype=np.int64)
    pt = np.asarray(table["jet_pt"])
    mass = np.asarray(table["jet_sdmass"])
    keep = (
        (idx % mod == 0)
        & (pt > 200)
        & (pt < 2500)
        & (mass > 20)
        & (mass < 500)
    )
    out = table[keep]
    out = ak.with_field(out, idx[keep], "entry_idx")
    if jet_label is not None and len(out):
        out = ak.with_field(out, np.full(len(out), jet_label, dtype=np.int32), "jet_label")
    return out


class Writer:
    def __init__(self, path):
        self.path = path
        self.tmp = path + ".tmp"
        self.writer = None
        self.n = 0
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(self.tmp):
            os.remove(self.tmp)

    def write(self, table):
        if len(table) == 0:
            return
        arrow = ak.to_arrow_table(table)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.tmp, arrow.schema, compression="snappy")
        elif arrow.schema != self.writer.schema:
            arrow = arrow.cast(self.writer.schema)
        self.writer.write_table(arrow)
        self.n += len(table)

    def close(self):
        if self.writer is None:
            raise RuntimeError("no rows for %s" % self.path)
        self.writer.close()
        os.replace(self.tmp, self.path)


def signal_path(subset, ratio):
    return os.path.join(
        OUT_ROOT, subset, "condor_output", "tagger_ext",
        "train_hyy4q_fixmassrat_%s_ntuple" % ratio, "train.parquet")


def qcd_path(subset):
    return os.path.join(
        OUT_ROOT, subset, "datasets", "JetClassII", "Pythia", "QCD.parquet")


def main():
    t0 = time.time()
    for ratio, label in RATIOS:
        writers = {name: Writer(signal_path(name, ratio)) for name, _mod in SUBSETS}
        print("signal %s" % ratio, flush=True)
        for i in range(64):
            path = os.path.join(HWW, "train_hyy4q_fixmassrat_%s_ntuple" % ratio, "ntuples_%d.root" % i)
            with uproot.open(path) as handle:
                table = handle["tree"].arrays(library="ak")
            for name, mod in SUBSETS:
                writers[name].write(_selected(table, mod, jet_label=label))
            if i % 8 == 7:
                print("  %s file %d  %s" % (
                    ratio, i, " ".join("%s=%d" % (n, w.n) for n, w in writers.items())), flush=True)
        for writer in writers.values():
            writer.close()
            print("wrote %d -> %s" % (writer.n, writer.path), flush=True)

    writers = {name: Writer(qcd_path(name)) for name, _mod in SUBSETS}
    print("QCD", flush=True)
    for i in range(56):
        path = os.path.join(QCD_DIR, "QCD_%04d.parquet" % i)
        table = ak.from_parquet(path)
        for name, mod in SUBSETS:
            writers[name].write(_selected(table, mod))
        if i % 8 == 7:
            print("  QCD %04d  %s" % (
                i, " ".join("%s=%d" % (n, w.n) for n, w in writers.items())), flush=True)
    for writer in writers.values():
        writer.close()
        print("wrote %d -> %s" % (writer.n, writer.path), flush=True)
    print("done in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
