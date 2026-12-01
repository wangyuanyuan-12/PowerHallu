# -*- coding: utf-8 -*-
"""
Group-safe ABSOLUTE-state control probe on PowerHallu-344, five models.
Fills the missing apples-to-apples baseline: same group-safe folds, same seeds,
same protocol as Delta-Probe, but probing absolute states instead of deltas.
Uses cached hidden states (cross_hidden_states_v2.npz). CPU only.
Output: /data/wyy/results_abs_groupsafe.json
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

NPZ = "/data/wyy/cross_hidden_states_v2.npz"
OUT = "/data/wyy/results_abs_groupsafe.json"

MODELS = ["qwen", "llama", "mistral", "internlm2", "deepseek"]
FULL = {
    "qwen": "Qwen2.5-7B",
    "llama": "Llama-3.1-8B",
    "mistral": "Mistral-7B-v0.1",
    "internlm2": "InternLM2-7B",
    "deepseek": "DeepSeek-LLM-7B",
}
SEEDS = [42, 0, 1, 7, 123]
N_SPLITS = 5
N_PAIRS = 344


def assign_folds(n_pairs, splits, seed):
    """Identical to delta_probe*.py: shuffle pair ids, round-robin over folds."""
    groups = np.arange(n_pairs)
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)
    fold_of_pair = np.empty(n_pairs, dtype=int)
    for i, g in enumerate(groups):
        fold_of_pair[g] = i % splits
    return fold_of_pair


def abs_cv_groupsafe(X, seed, splits=N_SPLITS):
    """Group-safe CV for the absolute-state probe.
    X: (2n, d) absolute states, order [corr, hallu] interleaved per pair.
    Direction: normalized class-mean difference from TRAIN fold only.
    Both members of a pair share the same fold (group-safe)."""
    n = X.shape[0] // 2
    y = np.array([0, 1] * n)  # 2i -> correct(0), 2i+1 -> hallu(1)
    fold_of_pair = assign_folds(n, splits, seed)
    fold_of_sample = np.repeat(fold_of_pair, 2)
    aucs = []
    for f in range(splits):
        te = fold_of_sample == f
        tr = ~te
        mu_h = X[tr & (y == 1)].mean(axis=0)
        mu_c = X[tr & (y == 0)].mean(axis=0)
        w = mu_h - mu_c
        w = w / (np.linalg.norm(w) + 1e-10)
        aucs.append(float(roc_auc_score(y[te], X[te] @ w)))
    return float(np.mean(aucs)), aucs


def main():
    d = np.load(NPZ)
    results = {"method": "absolute-state control probe, group-safe CV (fold-safe direction)",
               "purpose": "apples-to-apples baseline for Table 1 / Section 6.1 / 7.4",
               "n_pairs": N_PAIRS, "seeds": SEEDS, "n_splits": N_SPLITS, "models": {}}
    for mk in MODELS:
        layer_keys = sorted(
            [k for k in d.files if k.startswith(mk + "__")],
            key=lambda s: int(s.split("__")[1]),
        )
        layer_res = {}
        for lk in layer_keys:
            X = np.asarray(d[lk], dtype=np.float64)
            means = []
            for s in SEEDS:
                m, _ = abs_cv_groupsafe(X, s)
                means.append(m)
            L = int(lk.split("__")[1])
            layer_res[str(L)] = {
                "mean": round(float(np.mean(means)), 4),
                "std": round(float(np.std(means)), 4),
            }
        layers = sorted(int(k) for k in layer_res)
        best = max(layers, key=lambda L: layer_res[str(L)]["mean"])
        results["models"][mk] = {
            "full_name": FULL[mk],
            "oracle_layer": best,
            "oracle_auroc_mean": layer_res[str(best)]["mean"],
            "oracle_auroc_std": layer_res[str(best)]["std"],
            "layer_auroc": layer_res,
        }
        print(mk, "oracle L%d abs_groupsafe=%.4f +-%.4f" % (
            best, layer_res[str(best)]["mean"], layer_res[str(best)]["std"]), flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("SAVED", OUT, flush=True)


if __name__ == "__main__":
    main()
