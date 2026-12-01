"""
E1 - Nested (cross-validated) layer selection for the paired-difference probe.

Why
---
The headline number in the manuscript (AUROC 0.9278 at L18) takes the layer that
maximises the cross-validated AUROC *on the same 344 pairs that are then scored*.
Choosing a hyper-parameter on the data that is later scored is optimistic. This
script removes that optimism: in every outer fold the layer is chosen by an inner
CV on the outer-training pairs only, and the outer test fold is then scored at
that layer.

Protocol (identical to delta_probe.py wherever the two overlap)
---------------------------------------------------------------
- delta_i = u(q_i, h_i) - u(q_i, c_i); augmentation X = [D; -D], y = [1; 0];
  delta and -delta always fall in the same fold (group = pair id).
- Outer folds: assign_folds(n, 5, seed) copied from delta_probe.py, so the outer
  split of seed s is exactly the split behind the published per-seed numbers.
- Inner selection: inner K-fold on the outer-training pairs. Selection score =
  pooled AUROC of the inner out-of-fold scores. Optionally repeated over R inner
  fold assignments and averaged (R = 1, 3, 5 are all reported).
- Outer scoring: direction = normalised mean of outer-training true deltas at the
  selected layer. Reported as (a) the mean of outer-fold AUROCs, which is the
  aggregation used in the manuscript, and (b) the pooled AUROC of outer
  out-of-fold scores.

Outputs (default /data/wyy/results_E1_nested_layer.json)
- nested AUROC per seed and mean +/- std, selected layer per outer fold,
- optimism gap = oracle-layer AUROC (layer fixed from the full-data curve) minus
  nested AUROC, computed on the same seed and the same outer folds,
- outer test curve per layer (descriptive only: its maximum is still selected on
  the test data, so it is NOT selection-free),
- pair-level bootstrap CI of the nested AUROC at seed 42. As in delta_probe.py the
  resampled pairs are assigned to folds after resampling, which is the usual
  bootstrap-of-CV approximation.

Usage
  python e1_nested_layer.py [--models qwen,llama] [--repeats 1,3,5]
                            [--boot 500] [--boot-repeats 3]
Env overrides: DATA, CACHE, OUT.
"""
from __future__ import annotations
import os, json, time, argparse
import numpy as np
from sklearn.metrics import roc_auc_score

SEEDS = [42, 0, 1, 7, 123]
N_OUTER, N_INNER = 5, 5
TYPES = ["numeric", "terminology", "regulation", "entity", "causal"]
MODELS = {
    "qwen": "Qwen2.5-7B",
    "llama": "Llama-3.1-8B",
    "mistral": "Mistral-7B-v0.1",
    "internlm2": "InternLM2-7B",
    "deepseek": "DeepSeek-LLM-7B",
}
DATA = os.environ.get("DATA", "/data/wyy/data/powerhallu/powerhallu_full344.jsonl")
CACHE = os.environ.get("CACHE", "/data/wyy/cross_hidden_states_v2.npz")
OUT = os.environ.get("OUT", "/data/wyy/results_E1_nested_layer.json")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-10)


def assign_folds(n_pairs, splits, seed):
    """Deterministic pair->fold map (verbatim from delta_probe.py)."""
    groups = np.arange(n_pairs)
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)
    fold_of_pair = np.empty(n_pairs, dtype=int)
    for i, g in enumerate(groups):
        fold_of_pair[g] = i % splits
    return fold_of_pair


def subset_folds(idx, splits, seed):
    """Fold map over a subset of pairs (positions 0..len(idx)-1)."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(idx))
    fold = np.empty(len(idx), dtype=int)
    for k, p in enumerate(perm):
        fold[p] = k % splits
    return fold


def oof_scores(D, fold_of_pair):
    """Out-of-fold scores of the true deltas; direction never sees its own fold.

    Returns (per-fold AUROC list, oof array of shape (n,))."""
    n = D.shape[0]
    aucs, oof = [], np.zeros(n)
    for f in np.unique(fold_of_pair):
        te = fold_of_pair == f
        w = unit(D[~te].mean(axis=0))
        oof[te] = D[te] @ w
        m = int(te.sum())
        aucs.append(float(roc_auc_score(np.r_[np.ones(m), np.zeros(m)], np.r_[oof[te], -oof[te]])))
    return aucs, oof


def nested_one(Ds, seed, inner_repeats=1, want_curve=False):
    """One full nested run for one seed. Ds: dict layer -> (n_pairs, hidden)."""
    layers = sorted(Ds)
    n = Ds[layers[0]].shape[0]
    outer = assign_folds(n, N_OUTER, seed)
    sel, fold_aucs, pooled_sel = [], [], np.zeros(n)
    curve_fold = {L: [] for L in layers}
    curve_oof = {L: np.zeros(n) for L in layers}
    for f in range(N_OUTER):
        tr, te = np.where(outer != f)[0], np.where(outer == f)[0]
        ifolds = [subset_folds(tr, N_INNER, 7919 * (seed + 1) + 101 * f + r)
                  for r in range(inner_repeats)]
        score = np.zeros(len(layers))
        for li, L in enumerate(layers):
            Dtr = Ds[L][tr]
            for fold in ifolds:
                inner_oof = np.zeros(len(tr))
                for g in np.unique(fold):
                    m = fold == g
                    inner_oof[m] = Dtr[m] @ unit(Dtr[~m].mean(axis=0))
                m = len(tr)
                score[li] += roc_auc_score(np.r_[np.ones(m), np.zeros(m)],
                                            np.r_[inner_oof, -inner_oof]) / inner_repeats
        Lstar = layers[int(np.argmax(score))]
        sel.append(Lstar)
        if want_curve:
            for L in layers:
                w = unit(Ds[L][tr].mean(axis=0))
                s = Ds[L][te] @ w
                curve_oof[L][te] = s
                m = len(te)
                curve_fold[L].append(roc_auc_score(np.r_[np.ones(m), np.zeros(m)], np.r_[s, -s]))
                if L == Lstar:
                    fold_aucs.append(curve_fold[L][-1])
                    pooled_sel[te] = s
        else:
            w = unit(Ds[Lstar][tr].mean(axis=0))
            s = Ds[Lstar][te] @ w
            pooled_sel[te] = s
            m = len(te)
            fold_aucs.append(roc_auc_score(np.r_[np.ones(m), np.zeros(m)], np.r_[s, -s]))
    out = {
        "nested_auroc_meanfold": float(np.mean(fold_aucs)),
        "nested_fold_aurocs": [round(a, 4) for a in fold_aucs],
        "nested_auroc_pooled": float(roc_auc_score(np.r_[np.ones(n), np.zeros(n)],
                                                   np.r_[pooled_sel, -pooled_sel])),
        "selected_layers": [int(x) for x in sel],
    }
    if want_curve:
        out["oof_scores"] = pooled_sel   # nested out-of-fold scores (true deltas), for OOF bootstrap
        out["outer_curve_meanfold"] = {str(L): float(np.mean(curve_fold[L])) for L in layers}
        out["outer_curve_pooled"] = {str(L): float(roc_auc_score(
            np.r_[np.ones(n), np.zeros(n)], np.r_[curve_oof[L], -curve_oof[L]])) for L in layers}
    return out


def oracle_curve(Ds):
    """Published protocol: per-layer AUROC per seed (mean of fold AUROCs)."""
    n = Ds[next(iter(Ds))].shape[0]
    per_seed = {L: [float(np.mean(oof_scores(Ds[L], assign_folds(n, N_OUTER, s))[0])) for s in SEEDS]
                for L in sorted(Ds)}
    means = {L: float(np.mean(v)) for L, v in per_seed.items()}
    Lo = max(means, key=means.get)
    return {"oracle_layer": int(Lo), "oracle_auroc_mean": round(means[Lo], 4),
            "oracle_auroc_std": round(float(np.std(per_seed[Lo])), 4),
            "oracle_auroc_per_seed": [round(v, 4) for v in per_seed[Lo]],
            "layer_mean": {str(L): round(means[L], 4) for L in sorted(means)}}


def bootstrap_nested(Ds, B, inner_repeats, seed=42, ci=95):
    n = Ds[next(iter(Ds))].shape[0]
    rng = np.random.RandomState(seed + 90001)
    vals = np.empty(B)
    for b in range(B):
        idx = rng.randint(0, n, size=n)
        vals[b] = nested_one({L: D[idx] for L, D in Ds.items()}, seed, inner_repeats)["nested_auroc_meanfold"]
    lo, hi = np.percentile(vals, [(100 - ci) / 2, (100 + ci) / 2])
    return {"mean": round(float(vals.mean()), 4), "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4), "B": B, "inner_repeats": inner_repeats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--repeats", default="1,3,5")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--boot-repeats", type=int, default=3)
    args = ap.parse_args()
    repeats = [int(x) for x in args.repeats.split(",")]
    tags = [t.strip() for t in args.models.split(",") if t.strip()]

    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    n_pair = len(rows)
    types = np.array([r["type"] for r in rows])
    log("DATA", DATA, "pairs", n_pair, "types", {t: int((types == t).sum()) for t in TYPES})
    d = np.load(CACHE)
    log("CACHE", CACHE, "keys", len(d.files))

    res = {
        "experiment": "E1 nested layer selection for the paired-difference probe",
        "data": os.path.basename(DATA), "cache": os.path.basename(CACHE), "n_pairs": n_pair,
        "seeds": SEEDS, "n_outer": N_OUTER, "n_inner": N_INNER,
        "protocol": "outer folds = assign_folds(n,5,seed) of delta_probe.py; layer chosen per outer "
                    "fold by inner 5-fold pooled AUROC on outer-train pairs only; score = mean of outer-fold AUROC",
        "models": {},
    }
    for tag in tags:
        t0 = time.time()
        layers = sorted(int(k.split("__")[1]) for k in d.files if k.startswith(tag + "__"))
        Ds = {}
        for L in layers:
            X = d[f"{tag}__{L}"]
            assert X.shape[0] == 2 * n_pair, (tag, L, X.shape, n_pair)
            Ds[L] = np.array([X[2 * i + 1] - X[2 * i] for i in range(n_pair)], dtype=np.float32)
        orc = oracle_curve(Ds)
        m = {"full_name": MODELS.get(tag, tag), "hidden_size": int(Ds[layers[0]].shape[1]),
             "n_layers": len(layers), "oracle": orc}

        for R in repeats:
            runs = [nested_one(Ds, s, inner_repeats=R, want_curve=(R == max(repeats)))
                    for s in SEEDS]
            aucs = [r["nested_auroc_meanfold"] for r in runs]
            hist = {}
            for r in runs:
                for L in r["selected_layers"]:
                    hist[str(L)] = hist.get(str(L), 0) + 1
            gaps = [round(o - a, 4) for o, a in zip(orc["oracle_auroc_per_seed"], aucs)]
            m[f"nested_R{R}"] = {
                "auroc_per_seed": [round(a, 4) for a in aucs],
                "auroc_mean": round(float(np.mean(aucs)), 4),
                "auroc_std": round(float(np.std(aucs)), 4),
                "auroc_pooled_per_seed": [round(r["nested_auroc_pooled"], 4) for r in runs],
                "selected_layers_per_fold": [r["selected_layers"] for r in runs],
                "selection_counts": {k: hist[k] for k in sorted(hist, key=int)},
                "n_distinct_layers_selected": len(hist),
                "top1_layer": int(max(hist, key=hist.get)),
                "top1_share": round(max(hist.values()) / sum(hist.values()), 3),
                "gap_vs_oracle_per_seed": gaps,
                "gap_vs_oracle_mean": round(float(np.mean(gaps)), 4),
            }
            if R == max(repeats):
                cm = np.mean([[r["outer_curve_meanfold"][str(L)] for L in layers] for r in runs], axis=0)
                cp = np.mean([[r["outer_curve_pooled"][str(L)] for L in layers] for r in runs], axis=0)
                m["outer_test_curve"] = {
                    "note": "descriptive: direction is fold-safe but the max of this curve is still "
                            "selected on the scored data",
                    "meanfold": {str(L): round(float(cm[i]), 4) for i, L in enumerate(layers)},
                    "pooled": {str(L): round(float(cp[i]), 4) for i, L in enumerate(layers)},
                    "argmax_layer": int(layers[int(np.argmax(cm))]),
                    "argmax_meanfold": round(float(cm.max()), 4),
                }
            log(f"{tag} R={R}: nested {np.mean(aucs):.4f}±{np.std(aucs):.4f} | oracle L{orc['oracle_layer']} "
                f"{orc['oracle_auroc_mean']} | gap {np.mean(gaps):+.4f} | sel {m[f'nested_R{R}']['selection_counts']}")
        if args.boot > 0:
            log(f"{tag} bootstrap B={args.boot} (R={args.boot_repeats}) ...")
            m["bootstrap_ci_nested"] = bootstrap_nested(Ds, args.boot, args.boot_repeats)
            m["bootstrap_ci_nested"]["seed"] = 42
            log(f"{tag} bootstrap {m['bootstrap_ci_nested']}")
        m["runtime_s"] = round(time.time() - t0, 1)
        res["models"][tag] = m
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        log(f"SAVED (partial) {OUT}")

    log("SAVED", OUT)
    print(json.dumps({t: {"oracle_layer": v["oracle"]["oracle_layer"],
                          "oracle_auroc": v["oracle"]["oracle_auroc_mean"],
                          **{f"nested_R{R}": v[f"nested_R{R}"]["auroc_mean"] for R in repeats},
                          **{f"gap_R{R}": v[f"nested_R{R}"]["gap_vs_oracle_mean"] for R in repeats},
                          "boot_ci": [v.get("bootstrap_ci_nested", {}).get("ci_low"),
                                      v.get("bootstrap_ci_nested", {}).get("ci_high")]}
                  for t, v in res["models"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
