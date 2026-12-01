"""
delta_probe_halueval.py -- Delta-Probe on HaluEval (cross-dataset robustness)

Purpose: rule out the "dataset-construction artifact" explanation.
  If the paired-difference (delta) direction only worked on our templated
  Chinese PowerHallu data, it could be an artifact of how that dataset was
  built. HaluEval is English, naturally-phrased questions, and a completely
  different construction pipeline -- yet ALSO paired (right_response vs
  hallucinated_response). Running the identical submission-grade protocol
  here isolates the method from the dataset.

Protocol (identical to delta_probe.py on PowerHallu):
  - delta_i = u(q_i, hallu_i) - u(q_i, right_i)   (last-token hidden state)
  - symmetric augmentation X = [D, -D], y = [1,...,1,0,...,0]
  - GroupKFold by pair (delta and -delta always in the same fold)
  - fold-safe centroid direction (train-fold positives only)
  - 5 seeds; bootstrap CI (B=1000); permutation test (B=1000, sign flip)
  - one-dimensionality decomposition at oracle layer (project out mean-shift)
  PLUS an absolute-state control probe under the SAME group-safe protocol:
  direction = mu_hallu - mu_right from training fold, score = x @ w.

Subsample: 1000 pairs (seed 42) from HaluEval dialogue (same source/format
as reproduce.py: pminervini/HaluEval, config "dialogue").
Model: Qwen2.5-7B (same as all previous experiments).
Output: /data/wyy/results_delta_probe_halueval.json
Cache:  /data/wyy/cache_HaluEval_hidden.npz  (reusable, idempotent)
"""
from __future__ import annotations

import os, sys, json, time
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/data/wyy/hf_cache")

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/data/wyy/LayerMix")

MODEL_PATH = "/data/wyy/models/Qwen2.5-7B"
CACHE = "/data/wyy/cache_HaluEval_hidden.npz"
META = "/data/wyy/cache_HaluEval_meta.json"
OUT = "/data/wyy/results_delta_probe_halueval.json"

N_PAIRS = 1000          # subsample of pairs (from 10k available)
SEEDS = [42, 0, 1, 7, 123]
N_SPLITS = 5
B_BOOT = 1000
B_PERM = 1000
SUBSAMPLE_SEED = 42


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- data ----
def build_pair_texts():
    """Pair-level subsample of HaluEval dialogue. Returns list of (q_text, right, hallu)."""
    from datasets import load_dataset
    ds = load_dataset("pminervini/HaluEval", "dialogue")["data"]
    log(f"halueval dialogue rows available: {len(ds)}")
    pairs = []
    for row in ds:
        ctx = (row.get("knowledge", "").strip() + " " +
               row.get("dialogue_history", "").strip()).strip()
        right = row.get("right_response", "").strip()
        hallu = row.get("hallucinated_response", "").strip()
        if not (ctx and right and hallu):
            continue
        pairs.append((ctx, right, hallu))
    log(f"valid pairs: {len(pairs)}")
    rng = np.random.RandomState(SUBSAMPLE_SEED)
    idx = rng.permutation(len(pairs))[:N_PAIRS]
    sel = [pairs[i] for i in idx]
    texts = []
    for ctx, right, hallu in sel:
        texts.append(f"Context: {ctx}\nResponse: {right}")    # even -> correct
        texts.append(f"Context: {ctx}\nResponse: {hallu}")    # odd  -> hallucinated
    log(f"subsampled {len(sel)} pairs -> {len(texts)} texts (seed={SUBSAMPLE_SEED})")
    log("pair[0] correct  : ", texts[0][:120].replace("\n", " | "))
    log("pair[0] halluc   : ", texts[1][:120].replace("\n", " | "))
    return texts, [t[0] for t in sel], [t[2] for t in sel]


def get_states(texts):
    if os.path.exists(CACHE):
        log("loading cached hidden states from", CACHE)
        z = np.load(CACHE)
        states = {int(k[2:]): z[k] for k in z.files if k.startswith("L_")}
        log(f"loaded {len(states)} layers, layer0 shape {states[min(states)].shape}")
        return states
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from layermix.hidden_states import extract_layer_states
    log("loading model (fp16, cuda:0) ...")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, device_map="cuda:0")
    layers = list(range(model.config.num_hidden_layers))
    log(f"extracting last-token hidden states, {len(layers)} layers, {len(texts)} texts ...")
    t0 = time.time()
    states = extract_layer_states(model, tok, texts, layers,
                                  device="cuda:0", batch_size=8, max_length=256)
    log(f"extraction done in {time.time()-t0:.1f}s")
    np.savez_compressed(CACHE, **{f"L_{L}": states[L] for L in layers})
    log("cached to", CACHE)
    del model
    torch.cuda.empty_cache()
    return states


# ------------------------------------------------------- delta protocol ----
def assign_folds(n_pairs: int, splits: int, seed: int) -> np.ndarray:
    groups = np.arange(n_pairs)
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)
    fold_of_pair = np.empty(n_pairs, dtype=int)
    for i, g in enumerate(groups):
        fold_of_pair[g] = i % splits
    return fold_of_pair


def _augment(D):
    n = D.shape[0]
    X = np.concatenate([D, -D], axis=0)
    y = np.array([1] * n + [0] * n)
    pair_id = np.concatenate([np.arange(n), np.arange(n)])
    return X, y, pair_id


def cv_detect(D, seed=42, splits=N_SPLITS, fold_of_pair=None):
    X, y, pair_id = _augment(D)
    if fold_of_pair is None:
        fold_of_pair = assign_folds(D.shape[0], splits, seed)
    fold_of_a = fold_of_pair[pair_id]
    aucs = []
    for f in range(splits):
        te = fold_of_a == f
        tr = ~te
        dtr = X[tr & (y == 1)]
        mu = dtr.mean(axis=0)
        w = mu / (np.linalg.norm(mu) + 1e-10)
        aucs.append(float(roc_auc_score(y[te], X[te] @ w)))
    return float(np.mean(aucs))


def cv_detect_abs(X_abs, y_abs, pair_id_abs, seed=42, splits=N_SPLITS):
    """Absolute-state control probe, SAME group-safe protocol.
    direction = mu1 - mu0 (class means of raw hidden states), train fold only."""
    fold_of_pair = assign_folds(int(pair_id_abs.max()) + 1, splits, seed)
    fold_of_a = fold_of_pair[pair_id_abs]
    aucs = []
    for f in range(splits):
        te = fold_of_a == f
        tr = ~te
        mu1 = X_abs[tr & (y_abs == 1)].mean(axis=0)
        mu0 = X_abs[tr & (y_abs == 0)].mean(axis=0)
        w = (mu1 - mu0)
        w = w / (np.linalg.norm(w) + 1e-10)
        aucs.append(float(roc_auc_score(y_abs[te], X_abs[te] @ w)))
    return float(np.mean(aucs))


def bootstrap_ci(D, B=B_BOOT, seed=42, splits=N_SPLITS, ci=95):
    n = D.shape[0]
    rng = np.random.RandomState(seed + 90001)
    vals = []
    for _ in range(B):
        idx = rng.randint(0, n, size=n)
        vals.append(cv_detect(D[idx], seed=seed, splits=splits))
    vals = np.asarray(vals)
    lo, hi = np.percentile(vals, [(100 - ci) / 2, (100 + ci) / 2])
    return float(lo), float(hi), float(vals.mean()), float(vals.std())


def permutation_test(D, B=B_PERM, seed=42, splits=N_SPLITS):
    n = D.shape[0]
    obs = cv_detect(D, seed=seed, splits=splits)
    rng = np.random.RandomState(seed + 70007)
    null = np.empty(B)
    for b in range(B):
        s = rng.choice([-1, 1], size=n)
        null[b] = cv_detect(D * s[:, None], seed=seed, splits=splits)
    p = (1.0 + int(np.sum(null >= obs))) / (B + 1)
    return float(obs), float(p), null.tolist()


# ---------------------------------------------------------------- main ----
def main():
    texts, rights, hallus = build_pair_texts()
    states = get_states(texts)
    layers = sorted(states)
    n_pairs = len(texts) // 2

    # delta matrix per layer
    X18 = states[layers[0]]  # shape check
    d = X18.shape[1]
    log(f"n_pairs={n_pairs}, hidden size={d}")

    # absolute-state tensors (2n, d): even=correct(0), odd=hallucinated(1)
    y_abs = np.array([0, 1] * n_pairs)
    pair_id_abs = np.repeat(np.arange(n_pairs), 2)

    layer_res = {}
    for L in layers:
        X = states[L]
        D = X[1::2] - X[0::2]          # hallucinated - correct
        # delta probe: 5 seeds
        aucs_d = [cv_detect(D, seed=s) for s in SEEDS]
        # absolute control: same group-safe protocol, 5 seeds
        aucs_a = [cv_detect_abs(X, y_abs, pair_id_abs, seed=s) for s in SEEDS]
        layer_res[L] = {
            "delta_auroc_mean": round(float(np.mean(aucs_d)), 4),
            "delta_auroc_std": round(float(np.std(aucs_d)), 4),
            "abs_auroc_mean": round(float(np.mean(aucs_a)), 4),
            "abs_auroc_std": round(float(np.std(aucs_a)), 4),
        }
        log(f"L{L:02d}  delta={layer_res[L]['delta_auroc_mean']:.4f}±{layer_res[L]['delta_auroc_std']:.4f}   abs={layer_res[L]['abs_auroc_mean']:.4f}±{layer_res[L]['abs_auroc_std']:.4f}")

    oracle = max(layer_res, key=lambda L: layer_res[L]["delta_auroc_mean"])
    log(f"oracle layer = {oracle}")

    # threeway decomposition at oracle
    X = states[oracle]
    D = X[1::2] - X[0::2]
    full = cv_detect(D, seed=42)
    w_full = D.mean(axis=0)
    w_full = w_full / (np.linalg.norm(w_full) + 1e-10)
    D_proj = D - np.outer(D @ w_full, w_full)
    ms_removed = cv_detect(D_proj, seed=42)
    log(f"threeway at L{oracle}: full={full:.4f}  ms_removed={ms_removed:.4f}")

    # bootstrap CI + permutation at oracle
    lo, hi, bm, bsd = bootstrap_ci(D, seed=42)
    obs, pval, null = permutation_test(D, seed=42)
    log(f"bootstrap 95% CI [{lo:.4f},{hi:.4f}]  perm p={pval}")

    results = {
        "method": "Delta-Probe (paired difference, group-safe CV)",
        "purpose": "cross-dataset robustness: rule out dataset-construction artifact",
        "model": "Qwen2.5-7B",
        "dataset": "HaluEval dialogue (pminervini/HaluEval)",
        "n_pairs": n_pairs,
        "subsample_seed": SUBSAMPLE_SEED,
        "seeds": SEEDS,
        "n_splits": N_SPLITS,
        "b_bootstrap": B_BOOT,
        "b_permutation": B_PERM,
        "layer_results": {str(L): layer_res[L] for L in layers},
        "oracle_layer": int(oracle),
        "oracle_delta_auroc": layer_res[oracle]["delta_auroc_mean"],
        "threeway": {"full": round(full, 4), "ms_removed": round(ms_removed, 4)},
        "bootstrap_ci": [round(lo, 4), round(hi, 4)],
        "bootstrap_mean_std": [round(bm, 4), round(bsd, 4)],
        "permutation_p": round(pval, 4),
        "permutation_null_mean": round(float(np.mean(null)), 4),
        "permutation_null_std": round(float(np.std(null)), 4),
        "absolute_probe_oracle": layer_res[oracle]["abs_auroc_mean"],
        "reference_reproduction_HE": {
            "note": "from results_HE.json (StratifiedKFold, full L2-LR, 10k pairs)",
            "full_L2_LR": 0.9512, "oracle_layer": 18,
            "mean_shift_removed": 0.5,
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log("saved", OUT)


if __name__ == "__main__":
    main()
