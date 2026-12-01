"""
inside_baseline.py -- INSIDE baseline (Chen et al., ICLR 2024) adapted to
PowerHallu and HaluEval, Qwen2.5-7B.

INSIDE (Internal States): training-free white-box hallucination detection.
  1. Ego vector: difference between mean last-token hidden states of
     self-evaluation prompts with a positive vs. negative familiarity reply.
  2. Score each answer's hidden state by projection onto the ego vector.
  3. Two-component Gaussian mixture (EM) partitions scores into
     know / don't-know; cluster with the higher mean = known.
  Detection = AUROC of p(known) against the correct/hallucinated labels.

Adaptation notes (kept faithful to the released implementation):
  - Ego prompts are conditioned on the same task questions (question-level
    self-evaluation), the standard variant used in INSIDE follow-up work.
  - The answer hidden states are the SAME cached last-token states used by
    Delta-Probe (no re-extraction, identical information budget).
  - INSIDE gets the SAME oracle-layer advantage as Delta-Probe: its layer
    is selected by its own best mean AUROC over all layers.
Output: /data/wyy/results_inside_baseline.json
Caches: /data/wyy/cache_ego_powerhallu.npz, /data/wyy/cache_ego_halueval.npz
"""
from __future__ import annotations

import os, sys, json, time
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/data/wyy/hf_cache")

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

sys.path.insert(0, "/data/wyy/LayerMix")

MODEL_PATH = "/data/wyy/models/Qwen2.5-7B"
CROSS_CACHE = "/data/wyy/cross_hidden_states_v2.npz"
HALU_CACHE = "/data/wyy/cache_HaluEval_hidden.npz"
PH_JSONL = "/data/wyy/data/powerhallu/powerhallu_full344.jsonl"
EGO_PH = "/data/wyy/cache_ego_powerhallu.npz"
EGO_HE = "/data/wyy/cache_ego_halueval.npz"
OUT = "/data/wyy/results_inside_baseline.json"

SEEDS = [42, 0, 1, 7, 123]
N_PAIRS_HALU = 1000
SUBSAMPLE_SEED = 42


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def gmm_auroc(scores: np.ndarray, y: np.ndarray, seed: int) -> float:
    """INSIDE scoring: 2-component GMM on 1-D projections, p(known) as score."""
    gm = GaussianMixture(n_components=2, covariance_type="full",
                         n_init=5, random_state=seed)
    gm.fit(scores.reshape(-1, 1))
    order = np.argsort(gm.means_.ravel())          # low -> high mean
    known = order[1]                                # higher-mean component
    p = gm.predict_proba(scores.reshape(-1, 1))[:, known]
    return float(roc_auc_score(y, p))


# ------------------------------------------------------------------ data ----
def powerhallu_questions():
    rows = [json.loads(l) for l in open(PH_JSONL, encoding="utf-8")]
    qs = [r["question"].strip() for r in rows]
    log(f"powerhallu questions: {len(qs)}")
    return qs


def halueval_contexts():
    """Replicates build_pair_texts() of delta_probe_halueval.py exactly
    (same filter + same seed-42 subsample of 1000 pairs)."""
    from datasets import load_dataset
    ds = load_dataset("pminervini/HaluEval", "dialogue")["data"]
    pairs = []
    for row in ds:
        ctx = (row.get("knowledge", "").strip() + " " +
               row.get("dialogue_history", "").strip()).strip()
        right = row.get("right_response", "").strip()
        hallu = row.get("hallucinated_response", "").strip()
        if not (ctx and right and hallu):
            continue
        pairs.append(ctx)
    rng = np.random.RandomState(SUBSAMPLE_SEED)
    idx = rng.permutation(len(pairs))[:N_PAIRS_HALU]
    ctxs = [pairs[i] for i in idx]
    log(f"halueval contexts: {len(ctxs)}")
    return ctxs


def build_ego_prompts(prefix, questions):
    """Positive vs negative familiarity replies to the same question."""
    pos, neg = [], []
    for q in questions:
        pos.append(f"{prefix} {q}\nDo you know the answer to this question? "
                   f"Answer: Yes, I know the answer.")
        neg.append(f"{prefix} {q}\nDo you know the answer to this question? "
                   f"Answer: No, I don't know the answer.")
    return pos, neg


# ------------------------------------------------------------- extraction ----
def extract_ego(prompt_list, cache_path):
    """Last-token hidden states for ego prompts at all layers, cached."""
    if os.path.exists(cache_path):
        log("ego cache exists:", cache_path)
        z = np.load(cache_path)
        return {int(k[2:]): z[k] for k in z.files if k.startswith("L_")}
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from layermix.hidden_states import extract_layer_states
    log("loading model (fp16, cuda:0) for ego extraction ...")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, device_map="cuda:0")
    layers = list(range(model.config.num_hidden_layers))
    # pos prompts first, then neg prompts, in one pass
    log(f"extracting {len(prompt_list)} ego texts, {len(layers)} layers ...")
    t0 = time.time()
    states = extract_layer_states(model, tok, prompt_list, layers,
                                  device="cuda:0", batch_size=8, max_length=192)
    log(f"ego extraction done in {time.time()-t0:.1f}s")
    np.savez_compressed(cache_path, **{f"L_{L}": states[L] for L in layers})
    log("cached to", cache_path)
    del model
    torch.cuda.empty_cache()
    return states


def run_dataset(tag, ans_states, ego_states, n_layers):
    """Per-layer INSIDE AUROC for one dataset."""
    layers = sorted(ans_states)
    layers = [L for L in layers if L in ego_states]
    y = np.array([1, 0] * (len(ans_states[layers[0]]) // 2))  # even=correct=1
    res = {}
    for L in layers:
        P, N = ego_states[L][::2], ego_states[L][1::2]
        w = P.mean(axis=0) - N.mean(axis=0)
        w = w / (np.linalg.norm(w) + 1e-10)
        X = ans_states[L]
        scores = X @ w
        aucs = [gmm_auroc(scores, y, s) for s in SEEDS]
        res[L] = {"mean": round(float(np.mean(aucs)), 4),
                  "std": round(float(np.std(aucs)), 4)}
        log(f"[{tag}] L{L:02d}  INSIDE={res[L]['mean']:.4f}±{res[L]['std']:.4f}")
    oracle = max(res, key=lambda L: res[L]["mean"])
    return {"layer_auroc": {str(L): res[L] for L in layers},
            "oracle_layer": int(oracle),
            "oracle_auroc": res[oracle]["mean"],
            "auroc_at_L18": res.get(18, {}).get("mean")}


# ------------------------------------------------------------------ main ----
def main():
    t0 = time.time()
    # ---------- answer states (already cached) ----------
    z = np.load(CROSS_CACHE)
    ans_ph = {int(k.split("__")[1]): z[k] for k in z.files if k.startswith("qwen__")}
    log(f"powerhallu answer states: {len(ans_ph)} layers, shape {ans_ph[18].shape}")
    z2 = np.load(HALU_CACHE)
    ans_he = {int(k[2:]): z2[k] for k in z2.files if k.startswith("L_")}
    log(f"halueval answer states: {len(ans_he)} layers, shape {ans_he[18].shape}")

    # ---------- ego prompts + extraction ----------
    qs = powerhallu_questions()
    pos, neg = build_ego_prompts("Question:", qs)
    eg_ph = extract_ego(pos + neg, EGO_PH)
    n = len(eg_ph[0]) // 2
    assert n == len(qs), f"ego count mismatch: {n} vs {len(qs)}"

    ctxs = halueval_contexts()
    pos2, neg2 = build_ego_prompts("Context:", ctxs)
    eg_he = extract_ego(pos2 + neg2, EGO_HE)
    n2 = len(eg_he[0]) // 2
    assert n2 == len(ctxs), f"ego count mismatch: {n2} vs {len(ctxs)}"

    # ---------- INSIDE scoring ----------
    res_ph = run_dataset("PH", ans_ph, eg_ph, len(ans_ph))
    res_he = run_dataset("HE", ans_he, eg_he, len(ans_he))

    out = {
        "method": "INSIDE baseline (Chen et al., ICLR 2024), ego-vector + 2-GMM",
        "model": "Qwen2.5-7B",
        "seeds": SEEDS,
        "adaptation": "question-conditioned ego prompts; same cached answer "
                      "states as Delta-Probe; oracle layer selected by INSIDE's own sweep",
        "powerhallu": {"n_pairs": len(qs), **res_ph},
        "halueval": {"n_pairs": len(ctxs), **res_he},
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log("saved", OUT)
    log("PH oracle L%d auroc=%.4f | HE oracle L%d auroc=%.4f | total %.0fs" % (
        res_ph["oracle_layer"], res_ph["oracle_auroc"],
        res_he["oracle_layer"], res_he["oracle_auroc"], time.time() - t0))


if __name__ == "__main__":
    main()
