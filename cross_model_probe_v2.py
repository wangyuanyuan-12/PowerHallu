"""
Cross-model universality v2: add 2 Chinese models (InternLM2-7B, DeepSeek-LLM-7B).
Reuses cached hidden states for qwen/llama/mistral, extracts only the 2 new Chinese
models, then runs the FULL 5-model analysis with a unified hidden-dimension rule:

  - 4096-dim group: llama, mistral, internlm2, deepseek  -> cosine + transfer all defined
  - qwen (3584-dim): per-model analysis defined; cross-model cosine/transfer = null

Same data / template / 5-fold seed=42 across all models.
Config (env): CACHE_OLD, CACHE, OUT, MODELS, FORCE_EXTRACT
"""
from __future__ import annotations
import os, json, time, sys
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/data/wyy/hf_cache")
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/data/wyy/LayerMix")
from layermix.geometry import mean_shift_direction, project_out

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATHS = {
    "qwen":      "/data/wyy/models/Qwen2.5-7B",
    "llama":     "/data/wyy/models/Llama-3.1-8B",
    "mistral":   "/data/wyy/models/Mistral-7B-v0.1",
    "internlm2": "/data/wyy/models/InternLM2-7B",
    "deepseek":  "/data/wyy/models/DeepSeek-LLM-7B",
}
DATA = "/data/wyy/data/powerhallu/powerhallu_full344.jsonl"
CACHE_OLD = "/data/wyy/cross_hidden_states.npz"          # has qwen/llama/mistral
CACHE = "/data/wyy/cross_hidden_states_v2.npz"            # merged 5-model cache
OUT = os.environ.get("OUT", "/data/wyy/results_cross_model_v2.json")
FORCE_EXTRACT = os.environ.get("FORCE_EXTRACT", "0") == "1"
NEW_MODELS = ["internlm2", "deepseek"]
ALL_MODELS = list(MODEL_PATHS.keys())
N_SPLITS, SEED = 5, 42
TYPES = ["numeric", "terminology", "regulation", "entity", "causal"]
REF_DEPTH = 18


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def build_pairs():
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    texts = []
    for r in rows:
        q = r["question"].strip()
        texts.append(f"问题：{q}\n回答：{r['correct_answer'].strip()}")
        texts.append(f"问题：{q}\n回答：{r['hallucinated_answer'].strip()}")
    return rows, texts, np.asarray([r["type"] for r in rows])


def get_nlayers(model):
    try:
        return int(model.config.num_hidden_layers)
    except Exception:
        return int(getattr(model.config, "n_layer", 32))


def extract_new(texts):
    """Extract hidden states only for the 2 new Chinese models (serialized on GPU)."""
    new_store, new_meta = {}, {}
    for tag in NEW_MODELS:
        path = MODEL_PATHS[tag]
        # InternLM2 requires the repo's custom code (transformers 5.x dropped native
        # support); its config.json rope_scaling was fixed {} -> None. DeepSeek-LLM
        # is native llama and needs no custom code.
        need_trc = (tag == "internlm2")
        log(f"loading {tag} from {path} (trust_remote_code={need_trc}) ...")
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=need_trc)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float16, device_map="cuda:0",
            trust_remote_code=need_trc)
        model.eval()
        nlayers = get_nlayers(model)
        layers = list(range(nlayers))
        t0 = time.time()
        from layermix.hidden_states import extract_layer_states
        sd = extract_layer_states(model, tok, texts, layers, device="cuda:0",
                                  batch_size=8, max_length=256)
        new_store[tag] = sd
        new_meta[tag] = {"nlayers": nlayers, "hidden": int(sd[layers[0]].shape[1])}
        log(f"{tag} extraction done in {time.time()-t0:.1f}s, layers={nlayers}, hidden={new_meta[tag]['hidden']}")
        del model
        torch.cuda.empty_cache()
    return new_store, new_meta


def load_or_build_store(texts):
    if os.path.exists(CACHE) and not FORCE_EXTRACT:
        log("loading merged cache", CACHE)
        z = np.load(CACHE)
        meta = json.load(open(CACHE + ".meta.json"))
        store = {}
        for tag in ALL_MODELS:
            nl = meta[tag]["nlayers"]
            store[tag] = {L: z[f"{tag}__{L}"] for L in range(nl)}
        return store, meta

    # load old 3-model cache
    log("loading old cache", CACHE_OLD)
    zo = np.load(CACHE_OLD)
    meta_old = json.load(open(CACHE_OLD + ".meta.json"))
    store = {}
    for tag in ["qwen", "llama", "mistral"]:
        nl = meta_old[tag]["nlayers"]
        store[tag] = {L: zo[f"{tag}__{L}"] for L in range(nl)}
    meta = dict(meta_old)

    if not all(t in meta for t in NEW_MODELS):
        new_store, new_meta = extract_new(texts)
        for t, sd in new_store.items():
            store[t] = sd
            meta[t] = new_meta[t]

    # save merged cache
    flat = {}
    for tag, sd in store.items():
        for L, arr in sd.items():
            flat[f"{tag}__{L}"] = arr
    np.savez_compressed(CACHE, **flat)
    with open(CACHE + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    log("MERGED CACHE saved", CACHE, "keys", len(flat))
    return store, meta


# ---------- probe implementations (fold-safe) ----------
def full_probe(tr_x, tr_y, te_x, C=1e-3, seed=SEED):
    sc = StandardScaler()
    a, b = sc.fit_transform(tr_x), sc.transform(te_x)
    clf = LogisticRegression(C=C, solver="liblinear", max_iter=1000, random_state=seed)
    clf.fit(a, tr_y)
    return clf.predict_proba(b)[:, 1]


def abs_probe_cv(X, y, splits=N_SPLITS, seed=SEED):
    sp = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    folds = [roc_auc_score(y[te], full_probe(X[tr], y[tr], X[te])) for tr, te in sp.split(X, y)]
    return float(np.mean(folds))


def abs_threeway(X, y, splits=N_SPLITS, seed=SEED):
    sp = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    out = {"full": [], "mean_shift_only": [], "mean_shift_removed": []}
    for tr, te in sp.split(X, y):
        x_tr, y_tr, x_te, y_te = X[tr], y[tr], X[te], y[te]
        direction = mean_shift_direction(x_tr, y_tr)
        d = unit(direction)
        out["full"].append(roc_auc_score(y_te, full_probe(x_tr, y_tr, x_te)))
        out["mean_shift_only"].append(roc_auc_score(
            y_te, full_probe((x_tr @ d).reshape(-1, 1), y_tr, (x_te @ d).reshape(-1, 1))))
        out["mean_shift_removed"].append(roc_auc_score(
            y_te, full_probe(project_out(x_tr, d), y_tr, project_out(x_te, d))))
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}


def deltas_from(states_L, n_pair):
    D = np.zeros((n_pair, states_L.shape[1]))
    for i in range(n_pair):
        D[i] = states_L[2 * i + 1] - states_L[2 * i]
    return D


def delta_detect_cv(D, splits=N_SPLITS, seed=SEED, direction=None):
    n = D.shape[0]
    X = np.concatenate([D, -D], axis=0)
    y = np.array([1] * n + [0] * n)
    sp = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    folds = []
    for tr, te in sp.split(X, y):
        if direction is None:
            d = X[tr][y[tr] == 1].mean(axis=0)
        else:
            d = direction
        d = d / (np.linalg.norm(d) + 1e-10)
        folds.append(roc_auc_score(y[te], X[te] @ d))
    return float(np.mean(folds))


def delta_threeway(D, splits=N_SPLITS, seed=SEED):
    n = D.shape[0]
    X = np.concatenate([D, -D], axis=0)
    y = np.array([1] * n + [0] * n)
    sp = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    out = {"delta_full": [], "delta_ms_removed": []}
    for tr, te in sp.split(X, y):
        dtr = X[tr][y[tr] == 1]
        d = dtr.mean(axis=0); d = d / (np.linalg.norm(d) + 1e-10)
        out["delta_full"].append(roc_auc_score(y[te], X[te] @ d))
        Xr = project_out(X, d)
        dr = project_out(dtr, d)
        d2 = dr.mean(axis=0); d2 = d2 / (np.linalg.norm(d2) + 1e-10)
        out["delta_ms_removed"].append(roc_auc_score(y[te], Xr[te] @ d2))
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-10)


def main():
    rows, texts, types = build_pairs()
    n_pair = len(rows)
    y_abs = np.array([0, 1] * n_pair)

    store, meta = load_or_build_store(texts)

    results = {
        "experiment": "Cross-model universality v2 (+2 Chinese models)",
        "paper_basis": "The Hallucination Signal Is a Mean Shift (EMNLP 2026)",
        "models": {tag: MODEL_PATHS[tag] for tag in ALL_MODELS},
        "model_meta": meta,
        "data": os.path.basename(DATA), "n_pairs": n_pair, "n_texts": len(texts),
        "n_splits": N_SPLITS, "seed": SEED, "ref_depth": REF_DEPTH,
        "type_counts": {t: int((types == t).sum()) for t in TYPES},
        "note": "same data/template/folds across 5 models. Cross-model delta cosine/transfer defined only between models with EQUAL hidden size (4096 group: llama/mistral/internlm2/deepseek); qwen(3584) cells are null by design.",
    }

    per_model = {}
    for tag in ALL_MODELS:
        log(f"=== analyzing {tag} ===")
        sd = store[tag]
        layers = sorted(sd.keys())
        abs_au = {str(L): round(abs_probe_cv(sd[L], y_abs), 4) for L in layers}
        oracle_abs = max(abs_au, key=abs_au.get)

        deltas = {L: deltas_from(sd[L], n_pair) for L in layers}
        d_au = {str(L): round(delta_detect_cv(deltas[L]), 4) for L in layers}
        oracle_d = max(d_au, key=d_au.get)

        abs_tw = abs_threeway(sd[int(oracle_abs)], y_abs)
        d_tw = delta_threeway(deltas[int(oracle_d)])

        per_type = {}
        for t in TYPES:
            idx = np.where(types == t)[0]
            au = delta_detect_cv(deltas[int(oracle_d)][idx])
            per_type[t] = {"n": int(len(idx)), "delta_auroc": round(au, 4)}

        per_model[tag] = {
            "nlayers": meta[tag]["nlayers"], "hidden": meta[tag]["hidden"],
            "absolute_paper_method": {
                "layer_auroc": abs_au, "oracle_layer": int(oracle_abs),
                "oracle_auroc": abs_au[oracle_abs], "threeway": abs_tw},
            "paired_difference": {
                "layer_auroc": d_au, "oracle_layer": int(oracle_d),
                "oracle_auroc": d_au[oracle_d], "threeway": d_tw,
                "per_type": per_type},
        }
        log(f"{tag}: paper(abs) L{oracle_abs}={abs_au[oracle_abs]} | delta L{oracle_d}={d_au[oracle_d]} | d3way={d_tw}")
    results["per_model"] = per_model

    # ---- Cross-model delta direction + transfer (same hidden size only) ----
    log("=== cross-model delta direction / transfer ===")
    cos_m, transfer_m = {}, {}
    for a in ALL_MODELS:
        cos_m[a], transfer_m[a] = {}, {}
        La = min(REF_DEPTH, meta[a]["nlayers"] - 1)
        Da = deltas_from(store[a][La], n_pair)
        dir_a = unit(Da.mean(0))
        for b in ALL_MODELS:
            Lb = min(REF_DEPTH, meta[b]["nlayers"] - 1)
            Db = deltas_from(store[b][Lb], n_pair)
            if dir_a.shape[0] != Db.shape[1]:
                cos_m[a][b] = None
                transfer_m[a][b] = None
                continue
            dir_b = unit(Db.mean(0))
            cos_m[a][b] = round(float(np.dot(dir_a, dir_b)), 4)
            transfer_m[a][b] = round(delta_detect_cv(Db, direction=dir_a), 4)
    results["cross_model"] = {
        "ref_layer_used": {t: min(REF_DEPTH, meta[t]["nlayers"] - 1) for t in ALL_MODELS},
        "delta_cosine_matrix": cos_m,
        "transfer_auroc_matrix": transfer_m,
        "matrix_order": ALL_MODELS,
    }
    log("delta cosine matrix:", cos_m)
    log("transfer AUROC matrix:", transfer_m)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log("SAVED", OUT)

    print(json.dumps({
        tag: {
            "absolute_oracle": per_model[tag]["absolute_paper_method"]["oracle_auroc"],
            "delta_oracle": per_model[tag]["paired_difference"]["oracle_auroc"],
            "delta_layer": per_model[tag]["paired_difference"]["oracle_layer"],
            "delta_3way": per_model[tag]["paired_difference"]["threeway"],
        } for tag in ALL_MODELS
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
