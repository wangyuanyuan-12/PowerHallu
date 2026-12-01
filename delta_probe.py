"""
Δ-Probe (Delta-Probe): publication-grade paired-difference hidden-state probe
for hallucination detection on homogeneous domain paired examples.

Method definition
-----------------
For each question q_i with a correct answer c_i and a hallucinated answer h_i,
let u(q, a) be the last-token hidden-state vector at layer L. Define the
paired difference

    delta_i = u(q_i, h_i) - u(q_i, c_i)    in R^d

which cancels the question-specific semantic component shared by the two
answers. Δ-Probe estimates ONE detection direction from TRAIN deltas only,

    mu   = mean_{i in train} delta_i
    w    = mu / (||mu|| + eps)

and scores any candidate delta by its projection s = delta . w. To turn this
into a balanced two-class detection task we augment each delta with its
sign-flip:

    X = [delta_1 ... delta_n, -delta_1 ... -delta_n]
    y = [1]*n + [0]*n

Detection = AUROC of s under this augmentation. The sign-flip is a symmetry
device: it asks "is this vector aligned with the hallucination direction
learned from training pairs". It is NOT a held-out-question classifier; it
measures directional consistency of the hallucination signal.

Fold safety: delta_i and -delta_i are assigned to the SAME fold (group = pair
id), and w is estimated ONLY from train-fold TRUE deltas (y==1). The held-out
fold never influences the direction it is scored against.

Reported statistics
-------------------
1. Layer-wise AUROC: mean +/- std across SEEDS independent 5-fold CV splits.
2. Oracle layer: argmax of the mean CV curve.
3. Three-way decomposition at oracle layer (multi-seed mean +/- std):
   delta_full vs delta_ms_removed (project out the centroid direction).
   Collapse of the latter is the signature of a one-dimensional mean shift.
4. 95% CI of oracle AUROC: pair-level bootstrap (B draws) of the full CV.
5. Permutation p-value: random per-pair sign flips destroy the direction;
   p = (1 + #{null >= observed}) / (B + 1).
6. Per-type AUROC and effect size at oracle layer.

Data / cache: Qwen2.5-7B hidden states on the full 344-pair PowerHallu set
(688 texts), reused from /data/wyy/cross_hidden_states_v2.npz (key qwen__L).
"""
from __future__ import annotations
import os, json, time, sys
import numpy as np
from sklearn.metrics import roc_auc_score

SEEDS = [42, 0, 1, 7, 123]
N_SPLITS = 5
B_BOOT = 1000
B_PERM = 1000
TYPES = ["numeric", "terminology", "regulation", "entity", "causal"]

DATA = "/data/wyy/data/powerhallu/powerhallu_full344.jsonl"
CACHE = "/data/wyy/cross_hidden_states_v2.npz"
OUT = "/data/wyy/results_delta_probe.json"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def project_out(features: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return features - np.outer(features @ direction, direction)


def assign_folds(n_pairs: int, splits: int, seed: int) -> np.ndarray:
    """Deterministic pair->fold map, randomized by seed (GroupKFold equivalent)."""
    groups = np.arange(n_pairs)
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)
    fold_of_pair = np.empty(n_pairs, dtype=int)
    for i, g in enumerate(groups):
        fold_of_pair[g] = i % splits
    return fold_of_pair


def _augment(D):
    n = D.shape[0]
    A = np.concatenate([D, -D], axis=0)
    y = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
    pair_id = np.concatenate([np.arange(n), np.arange(n)])
    return A, y, pair_id


def cv_detect(D, seed=42, splits=N_SPLITS, return_folds=False):
    """5-fold group-safe centroid-direction AUROC for deltas."""
    A, y, pair_id = _augment(D)
    fold_of_a = assign_folds(D.shape[0], splits, seed)[pair_id]
    aucs = []
    for f in range(splits):
        te = fold_of_a == f
        tr = ~te
        dtr = A[tr & (y == 1)]
        mu = dtr.mean(axis=0)
        w = mu / (np.linalg.norm(mu) + 1e-10)
        aucs.append(float(roc_auc_score(y[te], A[te] @ w)))
    if return_folds:
        return float(np.mean(aucs)), [round(a, 4) for a in aucs]
    return float(np.mean(aucs))


def cv_threeway(D, seed=42, splits=N_SPLITS):
    A, y, pair_id = _augment(D)
    fold_of_a = assign_folds(D.shape[0], splits, seed)[pair_id]
    out = {"delta_full": [], "delta_ms_removed": []}
    for f in range(splits):
        te = fold_of_a == f
        tr = ~te
        dtr = A[tr & (y == 1)]
        mu = dtr.mean(axis=0)
        w = mu / (np.linalg.norm(mu) + 1e-10)
        out["delta_full"].append(roc_auc_score(y[te], A[te] @ w))
        Xr = project_out(A, w)
        dr = project_out(dtr, w)
        d2 = dr.mean(axis=0)
        d2 = d2 / (np.linalg.norm(d2) + 1e-10)
        out["delta_ms_removed"].append(roc_auc_score(y[te], Xr[te] @ d2))
    return {k: float(np.mean(v)) for k, v in out.items()}


def bootstrap_ci(D, B=B_BOOT, seed=42, splits=N_SPLITS, ci=95):
    n = D.shape[0]
    rng = np.random.RandomState(seed + 90001)
    vals = []
    for _ in range(B):
        idx = rng.randint(0, n, size=n)
        vals.append(cv_detect(D[idx], seed=seed, splits=splits))
    vals = np.asarray(vals)
    lo, hi = np.percentile(vals, [(100 - ci) / 2, (100 + ci) / 2])
    return {"mean": round(float(vals.mean()), 4),
            "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "B": B}


def permutation_test(D, B=B_PERM, seed=42, splits=N_SPLITS):
    n = D.shape[0]
    obs = cv_detect(D, seed=seed, splits=splits)
    rng = np.random.RandomState(seed + 70007)
    null = np.empty(B)
    for b in range(B):
        s = rng.choice([-1, 1], size=n)
        null[b] = cv_detect(D * s[:, None], seed=seed, splits=splits)
    p = (1.0 + int(np.sum(null >= obs))) / (B + 1)
    return {"observed": round(obs, 4), "null_mean": round(float(null.mean()), 4),
            "null_std": round(float(null.std()), 4), "p_value": round(float(p), 5),
            "B": B}


def main():
    log("DATA", DATA, "CACHE", CACHE)
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    n_pair = len(rows)
    types = np.array([r["type"] for r in rows])
    log("pairs", n_pair, "types", {t: int((types == t).sum()) for t in TYPES})

    d = np.load(CACHE)
    layers = sorted(int(k.split("__")[1]) for k in d.files if k.startswith("qwen__"))
    log("cached qwen layers", layers[0], "..", layers[-1], "n", len(layers))
    # Build delta matrices: one per layer, shape (n_pair, hidden)
    deltas = {}
    for L in layers:
        X = d[f"qwen__{L}"]
        assert X.shape[0] == 2 * n_pair, (L, X.shape, n_pair)
        deltas[L] = np.array([X[2*i+1] - X[2*i] for i in range(n_pair)])

    # (1) layer-wise AUROC across seeds
    log("layer-wise Δ-Probe AUROC across", len(SEEDS), "seeds ...")
    layer_stats = {}
    for L in layers:
        vals = [cv_detect(deltas[L], seed=s) for s in SEEDS]
        layer_stats[str(L)] = {"mean": round(float(np.mean(vals)), 4),
                               "std": round(float(np.std(vals)), 4),
                               "seeds": [round(v, 4) for v in vals]}
    oracle = max(layer_stats, key=lambda k: layer_stats[k]["mean"])
    log("oracle layer", oracle, "AUROC", layer_stats[oracle])

    # (2) three-way at oracle (multi-seed)
    log("three-way decomposition at oracle layer ...")
    tw = [cv_threeway(deltas[int(oracle)], seed=s) for s in SEEDS]
    threeway = {k: {"mean": round(float(np.mean([x[k] for x in tw])), 4),
                    "std": round(float(np.std([x[k] for x in tw])), 4)}
                for k in tw[0]}

    # (3) bootstrap CI + permutation at oracle
    log("bootstrap CI (pair-level, B=%d) ..." % B_BOOT)
    boot = bootstrap_ci(deltas[int(oracle)], seed=42)
    log("bootstrap", boot)
    log("permutation test (B=%d) ..." % B_PERM)
    perm = permutation_test(deltas[int(oracle)], seed=42)
    log("permutation", perm)

    # (4) per-type at oracle
    log("per-type detectability at oracle layer ...")
    per_type = {}
    for t in TYPES:
        idx = np.where(types == t)[0]
        Dt = deltas[int(oracle)][idx]
        vals = [cv_detect(Dt, seed=s) for s in SEEDS]
        dvec = Dt.mean(axis=0)
        eff = float(np.linalg.norm(dvec)) / (np.sqrt(np.var(Dt, axis=0).mean()) + 1e-10)
        per_type[t] = {"n_pairs": int(len(idx)),
                       "auroc_mean": round(float(np.mean(vals)), 4),
                       "auroc_std": round(float(np.std(vals)), 4),
                       "effect_size": round(float(eff), 4)}
        log(f"  {t}: {per_type[t]}")

    results = {
        "method": "Delta-Probe",
        "method_full": "Paired-difference centroid-direction probe (Δ-Probe)",
        "definition": "delta_i = h(hallu_i) - h(correct_i); X=[D,-D], y=[1]*n+[0]*n; "
                      "w = mean(train true deltas) normalized; score = delta . w; AUROC",
        "paper_basis": "The Hallucination Signal Is a Mean Shift (EMNLP 2026)",
        "model": "Qwen2.5-7B", "data": os.path.basename(DATA), "n_pairs": n_pair,
        "hidden_size": int(deltas[layers[0]].shape[1]),
        "oracle_layer": int(oracle),
        "oracle_auroc_mean": layer_stats[oracle]["mean"],
        "oracle_auroc_std": layer_stats[oracle]["std"],
        "seeds": SEEDS, "n_splits": N_SPLITS,
        "split": "group-safe by pair id (delta and -delta same fold)",
        "direction_estimation": "train-fold true deltas only (fold-safe)",
        "layer_auroc": layer_stats,
        "threeway_oracle": threeway,
        "bootstrap_ci_oracle": boot,
        "permutation_oracle": perm,
        "per_type_oracle": per_type,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log("SAVED", OUT)
    print(json.dumps({
        "oracle_layer": results["oracle_layer"],
        "oracle_auroc_mean": results["oracle_auroc_mean"],
        "oracle_auroc_std": results["oracle_auroc_std"],
        "threeway": threeway,
        "bootstrap": boot,
        "permutation": perm,
        "layer_curve_l15_l21": {k: layer_stats[k]["mean"] for k in
                                [str(x) for x in range(15, 22) if str(x) in layer_stats]},
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
