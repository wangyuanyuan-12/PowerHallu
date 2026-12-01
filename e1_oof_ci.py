"""
E1 add-on: percentile bootstrap over PAIRS of the out-of-fold scores.

Why a second interval
--------------------
bootstrap_nested() in e1_nested_layer.py (and bootstrap_ci() in delta_probe.py, which produced the
[0.9137, 0.9583] interval in the manuscript) resamples the pairs and then re-runs the whole CV on
the resampled set. A pair drawn several times lands in BOTH the training and the test fold, so the
direction is partly fitted to the rows it is scored on. That is the well-known optimistic bias of
bootstrapping a cross-validated estimator; it grows as the signal gets weaker (Llama-3.1-8B: point
estimate 0.643, re-training bootstrap mean 0.729).

The interval computed here keeps the predictor fixed: it takes the nested out-of-fold scores of seed 42
(every score comes from a direction that never saw its pair) and resamples the pairs only. It therefore
reflects test-sample variability and has no location bias. It ignores training variability, which is
reported separately as the std over the 5 seeds.

Per model, for the oracle layer (fixed layer, plain folds) and for the nested procedure (R = 3):
point AUROC (pooled over the augmented OOF scores), OOF-bootstrap 95% CI (B = 2000), and for
comparison the mean of the re-training bootstrap already stored by e1_nested_layer.py if present.
Output: /data/wyy/results_E1_oof_ci.json
"""
from __future__ import annotations
import os, json, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/data/wyy")
import e1_nested_layer as e1  # noqa: E402

B = 2000
OUT = "/data/wyy/results_E1_oof_ci.json"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def pooled_auc(s):
    n = len(s)
    return float(roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[s, -s]))


def oof_ci(s, seed=42, b=B):
    n = len(s)
    rng = np.random.RandomState(seed + 90001)
    vals = np.empty(b)
    for k in range(b):
        idx = rng.randint(0, n, size=n)
        vals[k] = pooled_auc(s[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": round(pooled_auc(s), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "boot_mean": round(float(vals.mean()), 4), "boot_std": round(float(vals.std()), 4), "B": b}


def oracle_layer(Ds, n_pair):
    """Layer with the highest 5-seed mean AUROC (same rule as delta_probe.py)."""
    curve = {L: float(np.mean([np.mean(e1.oof_scores(Ds[L], e1.assign_folds(n_pair, e1.N_OUTER, s))[0])
                              for s in e1.SEEDS])) for L in sorted(Ds)}
    return max(curve, key=curve.get)


def main():
    rows = [json.loads(l) for l in open(e1.DATA, encoding="utf-8") if l.strip()]
    n_pair = len(rows)
    d = np.load(e1.CACHE)
    res = {"experiment": "E1 add-on: OOF-score bootstrap over pairs (no re-training)",
           "n_pairs": n_pair, "B": B, "seed": 42, "inner_repeats": 3, "models": {}}
    for tag in e1.MODELS:
        t0 = time.time()
        layers = sorted(int(k.split("__")[1]) for k in d.files if k.startswith(tag + "__"))
        Ds = {}
        for L in layers:
            X = d[f"{tag}__{L}"]
            assert X.shape[0] == 2 * n_pair, (tag, L, X.shape)
            Ds[L] = np.array([X[2 * i + 1] - X[2 * i] for i in range(n_pair)], dtype=np.float32)
        Lo = oracle_layer(Ds, n_pair)
        _, oof_fixed = e1.oof_scores(Ds[Lo], e1.assign_folds(n_pair, e1.N_OUTER, 42))
        run = e1.nested_one(Ds, 42, inner_repeats=3, want_curve=True)
        res["models"][tag] = {
            "full_name": e1.MODELS[tag], "oracle_layer": int(Lo),
            "fixed_oracle_layer_oof": oof_ci(oof_fixed),
            "nested_R3_oof": oof_ci(np.asarray(run["oof_scores"])),
            "nested_R3_meanfold_auroc_seed42": round(run["nested_auroc_meanfold"], 4),
            "nested_R3_selected_layers_seed42": run["selected_layers"],
            "runtime_s": round(time.time() - t0, 1),
        }
        a, b = res["models"][tag]["fixed_oracle_layer_oof"], res["models"][tag]["nested_R3_oof"]
        log(f"{tag}: fixed L{Lo} {a['point']} CI [{a['ci_low']}, {a['ci_high']}] (boot mean {a['boot_mean']}) | "
            f"nested R3 {b['point']} CI [{b['ci_low']}, {b['ci_high']}] (boot mean {b['boot_mean']}) | "
            f"meanfold {run['nested_auroc_meanfold']:.4f} | {time.time() - t0:.0f}s")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    log("SAVED", OUT)


if __name__ == "__main__":
    main()
