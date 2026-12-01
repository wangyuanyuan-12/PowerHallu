"""
Five-model Δ-Probe: publication-grade paired-difference probe across architectures.

Reuses the fold-safe detection logic from delta_probe.py on cached hidden states
of 5 models in cross_hidden_states_v2.npz (Qwen2.5-7B / Llama-3.1-8B /
Mistral-7B / InternLM2-7B / DeepSeek-LLM-7B).

For each model:
  - layer-wise 5-seed 5-fold GroupKFold(by pair) delta AUROC (mean +/- std)
  - oracle layer = argmax mean AUROC
  - three-way decomposition at oracle (full vs mean-shift-removed), multi-seed
  - bootstrap 95% CI (pair-level, B=1000) at oracle
  - permutation test (random per-pair sign flips, B=1000) at oracle
  - per-type AUROC at oracle

Note: dimensions differ (Qwen 3584, others 4096); we do NOT compute cross-model
direction cosine here — that was done in cross_model_probe_v2.py. This script
gives every model its OWN statistically rigorous Δ-Probe statistics.
"""
from __future__ import annotations
import os, json, time
import numpy as np
from sklearn.metrics import roc_auc_score

SEEDS = [42, 0, 1, 7, 123]
N_SPLITS = 5
B_BOOT = 1000
B_PERM = 1000
TYPES = ["numeric", "terminology", "regulation", "entity", "causal"]

MODELS = {
    "qwen": "Qwen2.5-7B",
    "llama": "Llama-3.1-8B",
    "mistral": "Mistral-7B-v0.1",
    "internlm2": "InternLM2-7B",
    "deepseek": "DeepSeek-LLM-7B",
}

DATA = "/data/wyy/data/powerhallu/powerhallu_full344.jsonl"
CACHE = "/data/wyy/cross_hidden_states_v2.npz"
OUT = "/data/wyy/results_delta_probe_multimodel.json"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def project_out(features, direction):
    return features - np.outer(features @ direction, direction)


def assign_folds(n_pairs, splits, seed):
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
            "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), "B": B}


def permutation_test(D, B=B_PERM, seed=42, splits=N_SPLITS):
    n = D.shape[0]
    obs = cv_detect(D, seed=seed, splits=splits)
    rng = np.random.RandomState(seed + 70007)
    null = np.empty(B)
    for b in range(B):
        s = rng.choice([-1, 1], size=n)
        null[b] = cv_detect(D * s[:, None], seed=seed, splits=splits)
    p = (1.0 + int(np.sum(null >= obs))) / (B + 1)
    return {"observed": round(float(obs), 4), "null_mean": round(float(null.mean()), 4),
            "null_std": round(float(null.std()), 4), "p_value": round(float(p), 5), "B": B}


def main():
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    n_pair = len(rows)
    types = np.array([r["type"] for r in rows])
    log("pairs", n_pair)

    d = np.load(CACHE)
    all_results = {
        "method": "Delta-Probe (multi-model, publication-grade)",
        "definition": "delta_i = h(hallu_i)-h(correct_i); fold-safe centroid direction; "
                      "5-seed 5-fold GroupKFold(by pair); bootstrap CI + permutation test",
        "paper_basis": "The Hallucination Signal Is a Mean Shift (EMNLP 2026)",
        "data": os.path.basename(DATA), "n_pairs": n_pair,
        "seeds": SEEDS, "n_splits": N_SPLITS,
        "B_boot": B_BOOT, "B_perm": B_PERM,
        "models": {},
    }

    for tag, full_name in MODELS.items():
        t0 = time.time()
        layers = sorted(int(k.split("__")[1]) for k in d.files if k.startswith(tag + "__"))
        deltas = {}
        for L in layers:
            X = d[f"{tag}__{L}"]
            assert X.shape[0] == 2 * n_pair, (tag, L, X.shape)
            deltas[L] = np.array([X[2 * i + 1] - X[2 * i] for i in range(n_pair)])

        # layer-wise across seeds
        layer_stats = {}
        for L in layers:
            vals = [cv_detect(deltas[L], seed=s) for s in SEEDS]
            layer_stats[str(L)] = {"mean": round(float(np.mean(vals)), 4),
                                   "std": round(float(np.std(vals)), 4)}
        oracle = max(layer_stats, key=lambda k: layer_stats[k]["mean"])

        # three-way at oracle
        tw = [cv_threeway(deltas[int(oracle)], seed=s) for s in SEEDS]
        threeway = {k: {"mean": round(float(np.mean([x[k] for x in tw])), 4),
                        "std": round(float(np.std([x[k] for x in tw])), 4)} for k in tw[0]}

        # bootstrap CI + permutation at oracle
        boot = bootstrap_ci(deltas[int(oracle)], seed=42)
        perm = permutation_test(deltas[int(oracle)], seed=42)

        # per-type at oracle
        per_type = {}
        for t in TYPES:
            idx = np.where(types == t)[0]
            Dt = deltas[int(oracle)][idx]
            vals = [cv_detect(Dt, seed=s) for s in SEEDS]
            dvec = Dt.mean(axis=0)
            eff = float(np.linalg.norm(dvec)) / (np.sqrt(np.var(Dt, axis=0).mean()) + 1e-10)
            per_type[t] = {"n_pairs": int(len(idx)),
                           "auroc_mean": round(float(np.mean(vals)), 4),
                           "effect_size": round(float(eff), 4)}

        all_results["models"][tag] = {
            "full_name": full_name,
            "hidden_size": int(deltas[layers[0]].shape[1]),
            "n_layers": len(layers),
            "oracle_layer": int(oracle),
            "oracle_auroc_mean": layer_stats[oracle]["mean"],
            "oracle_auroc_std": layer_stats[oracle]["std"],
            "layer_auroc": layer_stats,
            "threeway_oracle": threeway,
            "bootstrap_ci_oracle": boot,
            "permutation_oracle": perm,
            "per_type_oracle": per_type,
            "runtime_s": round(time.time() - t0, 1),
        }
        log(f"DONE {tag:10s} oracle L{oracle} AUROC={layer_stats[oracle]['mean']:.4f}"
            f"±{layer_stats[oracle]['std']:.4f} CI=[{boot['ci_low']:.4f},{boot['ci_high']:.4f}]"
            f" p={perm['p_value']} runtime={time.time()-t0:.0f}s")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    log("SAVED", OUT)
    print(json.dumps({tag: {"oracle": v["oracle_layer"],
                            "auroc": v["oracle_auroc_mean"],
                            "std": v["oracle_auroc_std"],
                            "ci": [v["bootstrap_ci_oracle"]["ci_low"], v["bootstrap_ci_oracle"]["ci_high"]],
                            "p": v["permutation_oracle"]["p_value"],
                            "ms_removed": v["threeway_oracle"]["delta_ms_removed"]["mean"]}
                      for tag, v in all_results["models"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
