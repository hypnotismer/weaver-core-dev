#!/usr/bin/env python3
"""
Full Xbb/Xcc vs QCD analysis suite (CPU; GPU not used):

  1) per-QCD-class ROC grid HTML (3 cols x 9 rows)
  2) overall ROC with no prior (pi_i = 1)
  3) overall ROC with empirical prior (pi_i = N_i / N)
  4) scipy prior optimization to match cont vs Sophon ROCs
  5) overall ROC + prior bar chart + npz/txt for optimized weights

Usage (from weaver/):
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl

  # Xcc vs QCD (what you want now)
  python scripts/run_sig_vs_qcd_suite.py --signal cc --full-opt --maxfev 1200

  # Xbb vs QCD (same pipeline)
  python scripts/run_sig_vs_qcd_suite.py --signal bb --full-opt --maxfev 1200

  # skip stages if needed
  python scripts/run_sig_vs_qcd_suite.py --signal cc --skip-perclass
  python scripts/run_sig_vs_qcd_suite.py --signal cc --skip-opt --prior-npz PATH/qcd_prior_opt_cc.npz
"""

from __future__ import annotations

import argparse
import html as html_lib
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
SIG = {
    "bb": dict(cls=0, soph_key="score_label_0", cont_key="score_cont_label_X_bb", tag="Xbb", short="bb"),
    "cc": dict(cls=1, soph_key="score_label_1", cont_key="score_cont_label_X_cc", tag="Xcc", short="cc"),
}


def log(t0: float, msg: str) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def softmax_pi(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def softmax2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = np.maximum(a, b)
    ea, eb = np.exp(a - m), np.exp(b - m)
    return ea / (ea + eb)


def prep_cont_exp(sig: np.ndarray, q: np.ndarray):
    m = np.maximum(sig, q.max(axis=1))
    return np.exp(sig - m).astype(np.float32), np.exp(q - m[:, None]).astype(np.float32)


def cont_d(sig: np.ndarray, q: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """pi can be ones (no prior) or any positive weights; not required to sum to 1."""
    pi = np.asarray(pi, dtype=np.float64)
    m = np.maximum(sig, q.max(axis=1))
    es = np.exp(sig - m)
    eq = np.exp(q - m[:, None])
    return es / (es + eq @ pi)


def soph_d(sig: np.ndarray, q: np.ndarray, pi: np.ndarray) -> np.ndarray:
    pi = np.asarray(pi, dtype=np.float32)
    return sig / (sig + q @ pi)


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


def default_paths(root: Path):
    pred = root / "predict"
    gen_pref = (
        "Sophon-CLIP_official_separate_cls_attention_beta_1_alpha_0p5_soften_0_"
        "proj_512_main_cont_512_0.1_512_0.1_512_0.1_gen_cont_256_0.1_160_genlabelonly"
    )
    soph_pref = "Sophon_official_IHEP_2048_3e-3_more_epoch_1"
    return {
        "gen_res": pred / gen_pref / "pred_Res2P.root",
        "gen_qcd": pred / gen_pref / "pred_QCD.root",
        "soph_res": pred / soph_pref / "pred_Res2P.root",
        "soph_qcd": pred / soph_pref / "pred_QCD.root",
    }


def plot_roc_pair(fpr_g, tpr_g, ag, fpr_s, tpr_s, as_, out, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1, label="Random")
    ax.plot(tpr_g, fpr_g, color="#c0392b", lw=2.2, label=f"genlabelonly cont (AUC={ag:.4f})")
    ax.plot(tpr_s, fpr_s, color="#2980b9", lw=2.2, label=f"Sophon score (AUC={as_:.4f})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.set_ylim(1e-4, 1)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def roc_from_scores(y, dg, ds):
    fpr_g, tpr_g, _ = roc_curve(y, dg)
    fpr_s, tpr_s, _ = roc_curve(y, ds)
    return fpr_g, tpr_g, auc(fpr_g, tpr_g), fpr_s, tpr_s, auc(fpr_s, tpr_s)


def parse_args():
    root = Path(__file__).resolve().parents[1]
    dflt = default_paths(root)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--signal", choices=["bb", "cc"], required=True)
    p.add_argument("--gen-res", type=Path, default=dflt["gen_res"])
    p.add_argument("--gen-qcd", type=Path, default=dflt["gen_qcd"])
    p.add_argument("--soph-res", type=Path, default=dflt["soph_res"])
    p.add_argument("--soph-qcd", type=Path, default=dflt["soph_qcd"])
    p.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="default: weaver/roc_{bb|cc}_vs_qcd/",
    )
    p.add_argument("--n-sig-opt", type=int, default=200_000)
    p.add_argument("--n-bkg-opt", type=int, default=800_000)
    p.add_argument("--full-opt", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--maxiter", type=int, default=60)
    p.add_argument("--maxfev", type=int, default=1200)
    p.add_argument("--lam-emp", type=float, default=1e-3)
    p.add_argument("--method", default="Powell", choices=["Powell", "Nelder-Mead", "L-BFGS-B"])
    p.add_argument("--skip-perclass", action="store_true")
    p.add_argument("--skip-overall", action="store_true", help="skip noprior/emp overall ROC")
    p.add_argument("--skip-opt", action="store_true")
    p.add_argument("--prior-npz", type=Path, default=None, help="reuse optimized prior; skip optimize")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    meta = SIG[args.signal]
    sig_cls = meta["cls"]
    soph_key = meta["soph_key"]
    cont_key = meta["cont_key"]
    tag = meta["tag"]
    short = meta["short"]

    root = Path(__file__).resolve().parents[1]
    outdir = args.outdir or (root / f"roc_{short}_vs_qcd")
    outdir.mkdir(parents=True, exist_ok=True)
    perclass_dir = outdir / f"roc_{short}_vs_qcd_perclass"
    perclass_dir.mkdir(parents=True, exist_ok=True)

    for path in (args.gen_res, args.gen_qcd, args.soph_res, args.soph_qcd):
        if not path.is_file():
            raise FileNotFoundError(path)

    log(t0, f"signal={tag} cls={sig_cls} outdir={outdir}")

    # ---- names / empirical prior ----
    log(t0, "reweighted empirical prior from YAML (not raw N_i/N)")
    yaml_path = (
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
    cls_q = kin["cls_index"]
    mb_q = (cls_q >= 161) & (cls_q <= 187)
    cls_q = cls_q[mb_q]
    pt = kin["jet_pt"][mb_q].astype(np.float64)
    mass = kin["jet_sdmass"][mb_q].astype(np.float64)
    in_range = (
        (pt >= x_bins.min()) & (pt <= x_bins.max())
        & (mass >= y_bins.min()) & (mass <= y_bins.max())
    )
    wgt = np.zeros(len(cls_q), dtype=np.float64)
    xi = np.clip(np.digitize(pt, x_bins) - 1, 0, len(x_bins) - 2)
    yi = np.clip(np.digitize(mass, y_bins) - 1, 0, len(y_bins) - 2)
    wgt[in_range] = hist[xi[in_range], yi[in_range]]
    counts = np.array([(cls_q == i).sum() for i in QCD_IDX], dtype=np.float64)
    wsum = np.array([wgt[cls_q == i].sum() for i in QCD_IDX], dtype=np.float64)
    prior_emp = wsum / wsum.sum()
    name_of = map_qcd_names(str(args.gen_qcd))
    names = [name_of[i].replace("label_", "") for i in QCD_IDX]
    qkeys = [f"score_label_{i}" for i in QCD_IDX]
    ckeys = [f"score_cont_{name_of[i]}" for i in QCD_IDX]

    # ---- load scores once ----
    log(t0, "load Sophon")
    cut_sig = f"cls_index=={sig_cls}"
    soph_s = uproot.open(str(args.soph_res))["Events"].arrays(
        ["cls_index", soph_key] + qkeys, library="np", cut=cut_sig
    )
    soph_b = uproot.open(str(args.soph_qcd))["Events"].arrays(
        ["cls_index", soph_key] + qkeys, library="np"
    )
    mb = (soph_b["cls_index"] >= 161) & (soph_b["cls_index"] <= 187)

    log(t0, "load genlabelonly cont")
    gen_s = uproot.open(str(args.gen_res))["Events"].arrays(
        ["cls_index", cont_key] + ckeys, library="np", cut=cut_sig
    )
    gen_b = uproot.open(str(args.gen_qcd))["Events"].arrays(
        ["cls_index", cont_key] + ckeys, library="np"
    )

    S_sig = soph_s[soph_key].astype(np.float32)
    S_q = np.stack([soph_s[k].astype(np.float32) for k in qkeys], 1)
    B_sig = soph_b[soph_key][mb].astype(np.float32)
    B_q = np.stack([soph_b[k][mb].astype(np.float32) for k in qkeys], 1)
    G_sig_s = gen_s[cont_key].astype(np.float32)
    G_q_s = np.stack([gen_s[k].astype(np.float32) for k in ckeys], 1)
    G_sig_b = gen_b[cont_key][mb].astype(np.float32)
    G_q_b = np.stack([gen_b[k][mb].astype(np.float32) for k in ckeys], 1)
    cls_b = soph_b["cls_index"][mb]

    nsig, nbkg = len(S_sig), len(B_sig)
    y_all = np.concatenate([np.ones(nsig, np.int8), np.zeros(nbkg, np.int8)])
    log(t0, f"Nsig={nsig} Nbkg={nbkg}")

    tpr_grid = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95], dtype=np.float64)

    def overall_with_pi(pi, tag_pi, out_png, title_extra):
        pi = np.asarray(pi, dtype=np.float64)
        ds = np.concatenate([soph_d(S_sig, S_q, pi), soph_d(B_sig, B_q, pi)])
        dg = np.concatenate([cont_d(G_sig_s, G_q_s, pi), cont_d(G_sig_b, G_q_b, pi)])
        fpr_g, tpr_g, ag, fpr_s, tpr_s, as_ = roc_from_scores(y_all, dg, ds)
        fg = np.interp(tpr_grid, tpr_g, fpr_g)
        fs = np.interp(tpr_grid, tpr_s, fpr_s)
        dlog = float(
            np.mean(
                np.abs(np.log10(np.clip(fg, 1e-6, 1)) - np.log10(np.clip(fs, 1e-6, 1)))
            )
        )
        log(
            t0,
            f"[{tag_pi}] AUC cont={ag:.6f} soph={as_:.6f} "
            f"|dAUC|={abs(ag - as_):.6f} mean|dlog10FPR|={dlog:.4f}",
        )
        plot_roc_pair(
            fpr_g, tpr_g, ag, fpr_s, tpr_s, as_,
            out_png,
            title=f"{tag} vs QCD ({title_extra})",
            xlabel=f"Signal efficiency ({tag} TPR)",
            ylabel="Background efficiency (QCD FPR)",
        )
        return dict(auc_cont=ag, auc_soph=as_, dlog=dlog, fpr_g=fpr_g, tpr_g=tpr_g, fpr_s=fpr_s, tpr_s=tpr_s)

    # ---- 1) per-class HTML ----
    if not args.skip_perclass:
        log(t0, "per-class ROCs + HTML")
        rows_meta = []
        for j, i in enumerate(QCD_IDX):
            name = name_of[i]
            cont_k = f"score_cont_{name}"
            short_n = name.replace("label_", "")
            m = cls_b == i
            nb = int(m.sum())
            # Sophon 2-class
            d_s = np.concatenate(
                [
                    S_sig / (S_sig + S_q[:, j]),
                    B_sig[m] / (B_sig[m] + B_q[m, j]),
                ]
            )
            y = np.concatenate([np.ones(nsig, np.int32), np.zeros(nb, np.int32)])
            d_g = np.concatenate(
                [
                    softmax2(G_sig_s, G_q_s[:, j]),
                    softmax2(G_sig_b[m], G_q_b[m, j]),
                ]
            )
            fpr_g, tpr_g, ag, fpr_s, tpr_s, as_ = roc_from_scores(y, d_g, d_s)
            fname = f"roc_{short}_vs_qcd{i}_{short_n}.png"
            plot_roc_pair(
                fpr_g, tpr_g, ag, fpr_s, tpr_s, as_,
                perclass_dir / fname,
                title=f"{tag} vs class {i} ({short_n})\nNsig={nsig}, Nbkg={nb}",
                xlabel=f"Signal efficiency ({tag} TPR)",
                ylabel=f"Background efficiency ({short_n} FPR)",
            )
            rows_meta.append((i, short_n, fname, ag, as_, nb))
            log(t0, f"  {i} {short_n}: AUC cont={ag:.6f} soph={as_:.6f} Nbkg={nb}")

        parts = [
            "<!DOCTYPE html>",
            "<html><head><meta charset='utf-8'>",
            f"<title>{tag} vs each QCD class ROC</title>",
            "<style>",
            "body{font-family:sans-serif;margin:16px;background:#fafafa;}",
            "h1{font-size:20px;margin:0 0 8px;}",
            "p{color:#444;margin:0 0 16px;}",
            ".grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;}",
            ".card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px;}",
            ".card img{width:100%;height:auto;display:block;}",
            ".card .cap{font-size:12px;color:#333;margin-top:6px;line-height:1.35;}",
            "</style></head><body>",
            f"<h1>{tag} vs each QCD subclass (27 classes)</h1>",
            "<p>genlabelonly cont (softmax of {s_sig,s_c}) vs Sophon "
            f"(s_{sig_cls}/(s_{sig_cls}+s_c)). Signal: Res2P {tag}. "
            "Background: QCD events with cls_index=c.</p>",
            '<div class="grid">',
        ]
        for i, short_n, fname, ag, as_, nb in rows_meta:
            parts.append('<div class="card">')
            parts.append(f'<img src="{html_lib.escape(fname)}" alt="class {i}">')
            parts.append(
                f'<div class="cap"><b>{i}</b> {html_lib.escape(short_n)} &nbsp;|&nbsp; '
                f"Nbkg={nb} &nbsp;|&nbsp; cont AUC={ag:.4f}, Sophon AUC={as_:.4f}</div>"
            )
            parts.append("</div>")
        parts += ["</div>", "</body></html>"]
        (perclass_dir / "index.html").write_text("\n".join(parts), encoding="utf-8")
        log(t0, f"HTML -> {perclass_dir / 'index.html'}")

    # ---- 2/3) overall noprior + empirical ----
    if not args.skip_overall:
        log(t0, "overall ROC: no prior (pi_i=1)")
        overall_with_pi(
            np.ones(27, dtype=np.float64),
            "noprior",
            outdir / f"roc_{short}_vs_qcd.png",
            "no prior, pi_i=1",
        )
        log(t0, "overall ROC: empirical prior")
        overall_with_pi(
            prior_emp,
            "empirical",
            outdir / f"roc_{short}_vs_qcd_prior_emp.png",
            "QCD scores × class prior",
        )

    # ---- 4/5) optimize + optimized ROC ----
    pi_opt = None
    if args.prior_npz is not None:
        d = np.load(args.prior_npz, allow_pickle=True)
        pi_opt = d["prior_opt"]
        log(t0, f"loaded prior from {args.prior_npz}")
    elif not args.skip_opt:
        log(t0, "optimize priors (Powell)")
        if args.full_opt:
            n_sig_opt, n_bkg_opt = nsig, nbkg
            log(t0, "FULL-OPT")
        else:
            n_sig_opt, n_bkg_opt = args.n_sig_opt, args.n_bkg_opt
        rng = np.random.default_rng(args.seed)
        si = rng.choice(nsig, min(n_sig_opt, nsig), replace=False)
        bi = rng.choice(nbkg, min(n_bkg_opt, nbkg), replace=False)
        Ge_s, Gq_s = prep_cont_exp(G_sig_s[si], G_q_s[si])
        Ge_b, Gq_b = prep_cont_exp(G_sig_b[bi], G_q_b[bi])
        So_s, So_q = S_sig[si], S_q[si]
        Bo_s, Bo_q = B_sig[bi], B_q[bi]
        y_opt = np.concatenate([np.ones(len(si), np.int8), np.zeros(len(bi), np.int8)])
        log(t0, f"opt sample nsig={len(si)} nbkg={len(bi)}")

        def fprs(score):
            fpr, tpr, _ = roc_curve(y_opt, score)
            return np.interp(tpr_grid, tpr, fpr)

        n_eval = [0]

        def objective(z):
            n_eval[0] += 1
            pi = softmax_pi(z).astype(np.float32)
            ds = np.concatenate([So_s / (So_s + So_q @ pi), Bo_s / (Bo_s + Bo_q @ pi)])
            dg = np.concatenate([Ge_s / (Ge_s + Gq_s @ pi), Ge_b / (Ge_b + Gq_b @ pi)])
            lg = np.log10(np.clip(fprs(dg), 1e-6, 1))
            ls = np.log10(np.clip(fprs(ds), 1e-6, 1))
            return float(np.mean((lg - ls) ** 2) + args.lam_emp * np.sum((softmax_pi(z) - prior_emp) ** 2))

        z0 = np.log(prior_emp + 1e-12)
        z0 -= z0.mean()
        t1 = time.time()
        log(t0, f"init loss={objective(z0):.6e}; one-eval={time.time() - t1:.3f}s")
        n_eval[0] = 0
        opt_kw = dict(maxiter=args.maxiter, disp=True)
        if args.method == "Powell":
            opt_kw.update(maxfev=args.maxfev, xtol=1e-4, ftol=1e-6)
        elif args.method == "Nelder-Mead":
            opt_kw.update(maxfev=args.maxfev, xatol=1e-4, fatol=1e-6)
        else:
            opt_kw.update(maxfun=args.maxfev, ftol=1e-12)
        res = minimize(objective, z0, method=args.method, options=opt_kw)
        pi_opt = softmax_pi(res.x)
        log(
            t0,
            f"opt done success={res.success} msg={res.message} "
            f"nfev={res.nfev} fun={res.fun:.6e} tracked={n_eval[0]}",
        )

        # save prior tables
        txt = outdir / f"qcd_prior_opt_{short}.txt"
        lines = [
            f"{'idx':>4} {'name':16} {'count':>10} {'emp':>10} {'opt':>10} {'opt/emp':>10}"
        ]
        print(lines[0], flush=True)
        for i, n, c, pe, po in zip(QCD_IDX, names, counts.astype(int), prior_emp, pi_opt):
            line = f"{i:4d} {n:16} {c:10d} {pe:10.6f} {po:10.6f} {po / max(pe, 1e-12):10.3f}"
            print(line, flush=True)
            lines.append(line)

        stats = overall_with_pi(
            pi_opt,
            "optimized",
            outdir / f"roc_{short}_vs_qcd_prior_opt.png",
            "scipy-optimized class weights",
        )
        lines += [
            "",
            f"AUC cont={stats['auc_cont']:.6f} soph={stats['auc_soph']:.6f} "
            f"|dAUC|={abs(stats['auc_cont'] - stats['auc_soph']):.6f}",
            f"mean|dlog10FPR|={stats['dlog']:.6f}",
            f"method={args.method} nfev={res.nfev} fun={res.fun:.6e}",
            f"signal={tag} cls={sig_cls}",
        ]
        txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        np.savez(
            outdir / f"qcd_prior_opt_{short}.npz",
            idx=np.array(QCD_IDX),
            names=np.array(names),
            counts=counts,
            prior_emp=prior_emp,
            prior_opt=pi_opt,
            nfev=res.nfev,
            fun=res.fun,
            auc_cont=stats["auc_cont"],
            auc_soph=stats["auc_soph"],
            mean_abs_dlog10fpr=stats["dlog"],
            signal=short,
            signal_cls=sig_cls,
        )

        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(27)
        w = 0.4
        ax.bar(x - w / 2, prior_emp, w, label="empirical", color="#7f8c8d")
        ax.bar(x + w / 2, pi_opt, w, label="optimized", color="#8e44ad")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{i}\n{n.replace('QCD_', '')}" for i, n in zip(QCD_IDX, names)],
            fontsize=7,
        )
        ax.set_ylabel("weight")
        ax.set_yscale("log")
        ax.set_title(f"QCD class weights for {tag} vs QCD: empirical vs optimized")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(outdir / f"qcd_prior_emp_vs_opt_{short}.png", dpi=160)
        plt.close(fig)
    elif pi_opt is not None:
        overall_with_pi(
            pi_opt,
            "optimized",
            outdir / f"roc_{short}_vs_qcd_prior_opt.png",
            "scipy-optimized class weights",
        )

    # top-level index for convenience
    index = outdir / "index.html"
    links = [
        f"<h1>{tag} vs QCD suite</h1>",
        "<ul>",
        f"<li><a href='roc_{short}_vs_qcd_perclass/index.html'>Per-class ROC grid (27)</a></li>",
        f"<li><a href='roc_{short}_vs_qcd.png'>Overall ROC (no prior)</a></li>",
        f"<li><a href='roc_{short}_vs_qcd_prior_emp.png'>Overall ROC (empirical prior)</a></li>",
        f"<li><a href='roc_{short}_vs_qcd_prior_opt.png'>Overall ROC (optimized prior)</a></li>",
        f"<li><a href='qcd_prior_emp_vs_opt_{short}.png'>Prior emp vs opt</a></li>",
        f"<li><a href='qcd_prior_opt_{short}.txt'>Prior table</a></li>",
        "</ul>",
    ]
    index.write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{tag} vs QCD</title></head><body>\n"
        + "\n".join(links)
        + "\n</body></html>\n",
        encoding="utf-8",
    )
    log(t0, f"suite index -> {index}")
    log(t0, "ALL DONE")


if __name__ == "__main__":
    main()
