#!/usr/bin/env python3
"""
Fit 27 QCD class weights (priors) so that genlabelonly-cont and Sophon
Xbb-vs-QCD ROC curves are as close as possible.

Discriminants (same pi for both models):
  Sophon:  d = s_0 / (s_0 + sum_i pi_i * s_i)
  cont:    d = exp(s_bb) / (exp(s_bb) + sum_i pi_i * exp(s_i))

Objective (on opt sample):
  mean_t ( log10 FPR_cont(t) - log10 FPR_soph(t) )^2
  + small L2 pull toward empirical class fractions

NOTE on hardware
  GPU (V100) is NOT used / not helpful: only 27 parameters + repeated ROC
  sorts (CPU). A fat CPU node (e.g. 12 cores + 200GB RAM) is ideal —
  use large --n-*-opt or --full-opt. Keep BLAS single-threaded to avoid
  oversubscription while sklearn/numpy sort.

Usage (from weaver/):
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  # recommended on a 12c/200GB node:
  python scripts/opt_qcd_prior_match_roc.py --full-opt --maxfev 1200
  # or subsample:
  python scripts/opt_qcd_prior_match_roc.py --n-sig-opt 200000 --n-bkg-opt 800000

Outputs (default under ./):
  roc_bb_vs_qcd_prior_opt.png
  qcd_prior_emp_vs_opt.png
  qcd_prior_opt.npz
  qcd_prior_opt.txt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot
from scipy.optimize import minimize
from sklearn.metrics import auc, roc_curve


QCD_IDX = list(range(161, 188))


def log(t0: float, msg: str) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def softmax_pi(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def prep_cont_exp(bb: np.ndarray, q: np.ndarray):
    """Return (exp(bb-m), exp(q-m)) with per-event max for stability."""
    m = np.maximum(bb, q.max(axis=1))
    ebb = np.exp(bb - m)
    eq = np.exp(q - m[:, None])
    return ebb.astype(np.float32), eq.astype(np.float32)


def map_qcd_names(gen_qcd: str, entry_stop: int = 300_000) -> dict[int, str]:
    tg = uproot.open(gen_qcd)["Events"]
    lab_keys = [k for k in tg.keys() if k.startswith("label_QCD_")]
    arr = tg.arrays(["cls_index"] + lab_keys, library="np", entry_stop=entry_stop)
    name_of: dict[int, str] = {}
    for i in QCD_IDX:
        m = arr["cls_index"] == i
        if not m.any():
            continue
        for k in lab_keys:
            if arr[k][m].mean() > 0.99:
                name_of[i] = k
                break
    if len(name_of) != 27:
        missing = [i for i in QCD_IDX if i not in name_of]
        raise RuntimeError(f"Failed to map QCD class names, missing={missing}")
    return name_of


def load_arrays(args, name_of: dict[int, str], t0: float):
    qkeys = [f"score_label_{i}" for i in QCD_IDX]
    ckeys = [f"score_cont_{name_of[i]}" for i in QCD_IDX]

    log(t0, "load Sophon scores")
    soph_s = uproot.open(args.soph_res)["Events"].arrays(
        ["score_label_0"] + qkeys, library="np", cut="cls_index==0"
    )
    soph_b = uproot.open(args.soph_qcd)["Events"].arrays(
        ["cls_index", "score_label_0"] + qkeys, library="np"
    )
    mb = (soph_b["cls_index"] >= 161) & (soph_b["cls_index"] <= 187)

    log(t0, "load genlabelonly cont scores")
    gen_s = uproot.open(args.gen_res)["Events"].arrays(
        ["score_cont_label_X_bb"] + ckeys, library="np", cut="cls_index==0"
    )
    gen_b = uproot.open(args.gen_qcd)["Events"].arrays(
        ["cls_index", "score_cont_label_X_bb"] + ckeys, library="np"
    )

    S_bb = soph_s["score_label_0"].astype(np.float32)
    S_q = np.stack([soph_s[k].astype(np.float32) for k in qkeys], 1)
    B_bb = soph_b["score_label_0"][mb].astype(np.float32)
    B_q = np.stack([soph_b[k][mb].astype(np.float32) for k in qkeys], 1)

    G_bb_s = gen_s["score_cont_label_X_bb"].astype(np.float32)
    G_q_s = np.stack([gen_s[k].astype(np.float32) for k in ckeys], 1)
    G_bb_b = gen_b["score_cont_label_X_bb"][mb].astype(np.float32)
    G_q_b = np.stack([gen_b[k][mb].astype(np.float32) for k in ckeys], 1)

    return S_bb, S_q, B_bb, B_q, G_bb_s, G_q_s, G_bb_b, G_q_b


def make_opt_pack(
    S_bb, S_q, B_bb, B_q, G_bb_s, G_q_s, G_bb_b, G_q_b, n_sig_opt, n_bkg_opt, seed
):
    rng = np.random.default_rng(seed)
    nsig, nbkg = len(S_bb), len(B_bb)
    si = rng.choice(nsig, min(n_sig_opt, nsig), replace=False)
    bi = rng.choice(nbkg, min(n_bkg_opt, nbkg), replace=False)

    Ge_s, Gq_s = prep_cont_exp(G_bb_s[si], G_q_s[si])
    Ge_b, Gq_b = prep_cont_exp(G_bb_b[bi], G_q_b[bi])
    y = np.concatenate(
        [np.ones(len(si), np.int8), np.zeros(len(bi), np.int8)]
    )
    return {
        "So_bb": S_bb[si],
        "So_q": S_q[si],
        "Bo_bb": B_bb[bi],
        "Bo_q": B_q[bi],
        "Ge_s": Ge_s,
        "Gq_s": Gq_s,
        "Ge_b": Ge_b,
        "Gq_b": Gq_b,
        "y": y,
    }


def scores_from_pi(pack, pi: np.ndarray):
    pi = pi.astype(np.float32)
    ds = np.concatenate(
        [
            pack["So_bb"] / (pack["So_bb"] + pack["So_q"] @ pi),
            pack["Bo_bb"] / (pack["Bo_bb"] + pack["Bo_q"] @ pi),
        ]
    )
    dg = np.concatenate(
        [
            pack["Ge_s"] / (pack["Ge_s"] + pack["Gq_s"] @ pi),
            pack["Ge_b"] / (pack["Ge_b"] + pack["Gq_b"] @ pi),
        ]
    )
    return dg, ds


def fpr_at_tpr(y, score, tpr_grid):
    fpr, tpr, _ = roc_curve(y, score)
    return np.interp(tpr_grid, tpr, fpr)


def cont_full(bb, q, pi):
    pi = np.asarray(pi, dtype=np.float64)
    m = np.maximum(bb, q.max(axis=1))
    ebb = np.exp(bb - m)
    eq = np.exp(q - m[:, None])
    return ebb / (ebb + eq @ pi)


def eval_full(S_bb, S_q, B_bb, B_q, G_bb_s, G_q_s, G_bb_b, G_q_b, pi, tpr_grid, tag, t0):
    pi32 = pi.astype(np.float32)
    nsig, nbkg = len(S_bb), len(B_bb)
    ds = np.concatenate(
        [S_bb / (S_bb + S_q @ pi32), B_bb / (B_bb + B_q @ pi32)]
    )
    dg = np.concatenate(
        [cont_full(G_bb_s, G_q_s, pi), cont_full(G_bb_b, G_q_b, pi)]
    )
    y = np.concatenate([np.ones(nsig, np.int8), np.zeros(nbkg, np.int8)])
    fpr_g, tpr_g, _ = roc_curve(y, dg)
    fpr_s, tpr_s, _ = roc_curve(y, ds)
    ag, as_ = auc(fpr_g, tpr_g), auc(fpr_s, tpr_s)
    fg = np.interp(tpr_grid, tpr_g, fpr_g)
    fs = np.interp(tpr_grid, tpr_s, fpr_s)
    dlog = float(
        np.mean(
            np.abs(
                np.log10(np.clip(fg, 1e-6, 1))
                - np.log10(np.clip(fs, 1e-6, 1))
            )
        )
    )
    log(
        t0,
        f"[{tag}] AUC cont={ag:.6f} soph={as_:.6f} "
        f"|dAUC|={abs(ag - as_):.6f} mean|dlog10FPR|={dlog:.4f}",
    )
    for te in (0.3, 0.5, 0.7, 0.9):
        a = float(np.interp(te, tpr_g, fpr_g))
        b = float(np.interp(te, tpr_s, fpr_s))
        log(
            t0,
            f"  @eps={te}: FPR_c={a:.3e} FPR_s={b:.3e} ratio={a / max(b, 1e-12):.3f}",
        )
    return fpr_g, tpr_g, ag, fpr_s, tpr_s, as_, dlog


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    pred = root / "predict"
    gen_pref = (
        "Sophon-CLIP_official_separate_cls_attention_beta_1_alpha_0p5_soften_0_"
        "proj_512_main_cont_512_0.1_512_0.1_512_0.1_gen_cont_256_0.1_160_genlabelonly"
    )
    soph_pref = "Sophon_official_IHEP_2048_3e-3_more_epoch_1"
    p.add_argument("--gen-res", type=Path, default=pred / gen_pref / "pred_Res2P.root")
    p.add_argument("--gen-qcd", type=Path, default=pred / gen_pref / "pred_QCD.root")
    p.add_argument("--soph-res", type=Path, default=pred / soph_pref / "pred_Res2P.root")
    p.add_argument("--soph-qcd", type=Path, default=pred / soph_pref / "pred_QCD.root")
    p.add_argument("--outdir", type=Path, default=root)
    p.add_argument(
        "--n-sig-opt",
        type=int,
        default=200_000,
        help="signal events in opt sample; ignored if --full-opt",
    )
    p.add_argument(
        "--n-bkg-opt",
        type=int,
        default=800_000,
        help="QCD events in opt sample; ignored if --full-opt",
    )
    p.add_argument(
        "--full-opt",
        action="store_true",
        help="use all signal+QCD events for optimization (needs ~tens of GB RAM)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--maxiter", type=int, default=60)
    p.add_argument("--maxfev", type=int, default=1200)
    p.add_argument("--lam-emp", type=float, default=1e-3, help="L2 pull to empirical prior")
    p.add_argument(
        "--method",
        default="Powell",
        choices=["Powell", "Nelder-Mead", "L-BFGS-B"],
        help="Powell recommended (no finite-diff gradient; L-BFGS-B is slow)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    args.outdir.mkdir(parents=True, exist_ok=True)

    for path in (args.gen_res, args.gen_qcd, args.soph_res, args.soph_qcd):
        if not path.is_file():
            raise FileNotFoundError(path)

    log(t0, "reweighted empirical prior from YAML (not raw N_i/N)")
    yaml_path = Path(
        "/afs/ihep.ac.cn/users/k/kouzx/mlgpu/weaver-core/weaver/"
        "data_pheno/JetClassII_v2/JetClassII_full_CLIP_nonscale_manual.yaml"
    )
    import yaml
    try:
        from yaml import CSafeLoader as Loader
    except Exception:
        from yaml import SafeLoader as Loader
    with open(yaml_path) as f:
        cfg = yaml.load(f, Loader=Loader)
    ww = cfg["weights"]
    x_bins = np.asarray(ww["reweight_vars"]["jet_pt"], dtype=np.float64)
    y_bins = np.asarray(ww["reweight_vars"]["jet_sdmass"], dtype=np.float64)
    hist = np.asarray(ww["reweight_hists"]["label_QCD"], dtype=np.float64)
    kin = uproot.open(str(args.soph_qcd))["Events"].arrays(
        ["cls_index", "jet_pt", "jet_sdmass"], library="np"
    )
    cls = kin["cls_index"]
    mb = (cls >= 161) & (cls <= 187)
    cls, pt, mass = cls[mb], kin["jet_pt"][mb].astype(np.float64), kin["jet_sdmass"][mb].astype(np.float64)
    in_range = (
        (pt >= x_bins.min()) & (pt <= x_bins.max())
        & (mass >= y_bins.min()) & (mass <= y_bins.max())
    )
    wgt = np.zeros(len(cls), dtype=np.float64)
    xi = np.clip(np.digitize(pt, x_bins) - 1, 0, len(x_bins) - 2)
    yi = np.clip(np.digitize(mass, y_bins) - 1, 0, len(y_bins) - 2)
    wgt[in_range] = hist[xi[in_range], yi[in_range]]
    counts = np.array([(cls == i).sum() for i in QCD_IDX], dtype=np.float64)
    wsum = np.array([wgt[cls == i].sum() for i in QCD_IDX], dtype=np.float64)
    prior_raw = counts / counts.sum()
    prior_emp = wsum / wsum.sum()
    log(t0, f"QCD_light raw={prior_raw[-1]:.4f} reweight={prior_emp[-1]:.4f}")

    log(t0, "map QCD class names")
    name_of = map_qcd_names(str(args.gen_qcd))
    names = [name_of[i].replace("label_", "") for i in QCD_IDX]

    S_bb, S_q, B_bb, B_q, G_bb_s, G_q_s, G_bb_b, G_q_b = load_arrays(
        args, name_of, t0
    )
    nsig, nbkg = len(S_bb), len(B_bb)
    log(t0, f"full Nsig={nsig} Nbkg={nbkg}")

    if args.full_opt:
        n_sig_opt, n_bkg_opt = nsig, nbkg
        log(t0, "FULL-OPT: using all events for optimization")
    else:
        n_sig_opt, n_bkg_opt = args.n_sig_opt, args.n_bkg_opt
    pack = make_opt_pack(
        S_bb, S_q, B_bb, B_q, G_bb_s, G_q_s, G_bb_b, G_q_b,
        n_sig_opt, n_bkg_opt, args.seed,
    )
    log(t0, f"opt sample: nsig={len(pack['So_bb'])} nbkg={len(pack['Bo_bb'])}")

    tpr_grid = np.array(
        [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95], dtype=np.float64
    )
    n_eval = [0]

    def objective(z):
        n_eval[0] += 1
        pi = softmax_pi(z)
        dg, ds = scores_from_pi(pack, pi)
        lg = np.log10(np.clip(fpr_at_tpr(pack["y"], dg, tpr_grid), 1e-6, 1))
        ls = np.log10(np.clip(fpr_at_tpr(pack["y"], ds, tpr_grid), 1e-6, 1))
        loss_roc = float(np.mean((lg - ls) ** 2))
        loss_emp = float(np.sum((pi - prior_emp) ** 2))
        return loss_roc + args.lam_emp * loss_emp

    z0 = np.log(prior_emp + 1e-12)
    z0 -= z0.mean()
    t1 = time.time()
    init_loss = objective(z0)
    log(t0, f"init loss={init_loss:.6e}; one-eval wall={time.time() - t1:.3f}s")

    n_eval[0] = 0
    opt_kw = dict(maxiter=args.maxiter, disp=True)
    if args.method == "Powell":
        opt_kw.update(maxfev=args.maxfev, xtol=1e-4, ftol=1e-6)
    elif args.method == "Nelder-Mead":
        opt_kw.update(maxfev=args.maxfev, xatol=1e-4, fatol=1e-6)
    else:
        # L-BFGS-B uses FD gradients: ~28 evals/iter — avoid unless necessary
        opt_kw.update(maxfun=args.maxfev, ftol=1e-12)

    log(t0, f"optimize with {args.method}...")
    res = minimize(objective, z0, method=args.method, options=opt_kw)
    pi_opt = softmax_pi(res.x)
    log(
        t0,
        f"opt done success={res.success} msg={res.message} "
        f"nit={getattr(res, 'nit', '?')} nfev={res.nfev} "
        f"fun={res.fun:.6e} tracked_evals={n_eval[0]}",
    )

    log(t0, "full-data evaluation")
    _ = eval_full(
        S_bb, S_q, B_bb, B_q, G_bb_s, G_q_s, G_bb_b, G_q_b,
        np.ones(27) / 27, tpr_grid, "uniform", t0,
    )
    _ = eval_full(
        S_bb, S_q, B_bb, B_q, G_bb_s, G_q_s, G_bb_b, G_q_b,
        prior_emp, tpr_grid, "empirical", t0,
    )
    fpr_g, tpr_g, ag, fpr_s, tpr_s, as_, dlog = eval_full(
        S_bb, S_q, B_bb, B_q, G_bb_s, G_q_s, G_bb_b, G_q_b,
        pi_opt, tpr_grid, "optimized", t0,
    )

    # text table
    txt_path = args.outdir / "qcd_prior_opt.txt"
    lines = [
        f"{'idx':>4} {'name':16} {'count':>10} {'emp':>10} {'opt':>10} {'opt/emp':>10}",
    ]
    print(lines[0], flush=True)
    for i, n, c, pe, po in zip(QCD_IDX, names, counts.astype(int), prior_emp, pi_opt):
        line = f"{i:4d} {n:16} {c:10d} {pe:10.6f} {po:10.6f} {po / max(pe, 1e-12):10.3f}"
        print(line, flush=True)
        lines.append(line)
    lines.append("")
    lines.append(f"AUC cont={ag:.6f} soph={as_:.6f} |dAUC|={abs(ag - as_):.6f}")
    lines.append(f"mean|dlog10FPR|={dlog:.6f}")
    lines.append(f"method={args.method} nfev={res.nfev} fun={res.fun:.6e}")
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    np.savez(
        args.outdir / "qcd_prior_opt.npz",
        idx=np.array(QCD_IDX),
        names=np.array(names),
        counts=counts,
        wsum=wsum,
        prior_raw=prior_raw,
        prior_emp=prior_emp,
        prior_opt=pi_opt,
        nfev=res.nfev,
        fun=res.fun,
        auc_cont=ag,
        auc_soph=as_,
        mean_abs_dlog10fpr=dlog,
    )

    # ROC plot
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1, label="Random")
    ax.plot(
        tpr_g, fpr_g, color="#c0392b", lw=2.2,
        label=f"genlabelonly cont (AUC={ag:.4f})",
    )
    ax.plot(
        tpr_s, fpr_s, color="#2980b9", lw=2.2,
        label=f"Sophon score (AUC={as_:.4f})",
    )
    ax.set_xlabel("Signal efficiency (Xbb TPR)")
    ax.set_ylabel("Background efficiency (QCD FPR)")
    ax.set_xlim(0, 1)
    ax.set_ylim(1e-4, 1)
    ax.set_yscale("log")
    ax.set_title("Xbb vs QCD (scipy-optimized class weights)")
    ax.legend(frameon=False, fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.outdir / "roc_bb_vs_qcd_prior_opt.png", dpi=160)
    plt.close(fig)

    # prior bars
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(27)
    w = 0.4
    ax.bar(x - w / 2, prior_emp, w, label="reweighted (YAML)", color="#2980b9")
    ax.bar(x + w / 2, pi_opt, w, label="optimized", color="#8e44ad")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{i}\n{n.replace('QCD_', '')}" for i, n in zip(QCD_IDX, names)],
        fontsize=7,
    )
    ax.set_ylabel("weight")
    ax.set_yscale("log")
    ax.set_title("QCD class weights: empirical vs optimized")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.outdir / "qcd_prior_emp_vs_opt.png", dpi=160)
    plt.close(fig)

    log(t0, f"wrote outputs under {args.outdir}")
    log(t0, "ALL DONE")


if __name__ == "__main__":
    main()
