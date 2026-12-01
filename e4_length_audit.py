"""
E4 - Length and surface-feature audit for the paired-difference probe.

Why
---
In the paired protocol the two texts of a pair differ only in the answer. If the
hallucinated answer is systematically longer / has more digits than the correct
one, a "paired difference" could be reading a surface shortcut instead of an
internal error signal. This script measures (1) how visible such shortcuts are,
(2) how far surface features alone get under the SAME protocol, and (3) whether
the hidden-state probe survives once length is controlled.

Text template and cache are those of cross_model_probe_v2.py:
    "问题：{q}\\n回答：{a}"   (q and a are .strip()-ed; extraction used max_length=256)
The cached row order is [c_0, h_0, c_1, h_1, ...].

Parts (all per model, oracle layer = argmax of the 5-seed layer curve)
---------------------------------------------------------------------
A. Length description: token and character lengths of correct vs hallucinated
   answers, per type; share of pairs with equal token length; texts cut by the
   256-token extraction limit.
B. Surface baselines under the paired protocol, on per-pair differences
   x_i = f(h_i) - f(c_i):
     - single features: pairwise accuracy P(x>0) + 0.5 P(x=0), reported both
       signed ("larger value = hallucinated", fixed a priori) and informed
       (max(acc, 1-acc)); plus the AUROC from the delta_probe.py centroid
       protocol applied to the 1-D difference;
     - all surface features jointly: centroid direction and L2 logistic
       regression in surface-feature space (fold-safe, mean of fold AUROCs).
C. Strata at the oracle layer. Scores are outer out-of-fold projections
   (direction never trained on the scored pair); the AUROC is then computed on
   the pairs of each stratum: |dToken| = 0 / 1 / >= 2, and terciles of the mean
   answer length. Also Spearman rho between |score| and |dToken|.
D. Length-adjusted centroid. For a centroid probe the entire signal is the
   mean of delta, so the question is how much of that mean is owed to the
   average length difference between hallucinated and correct answers. With
   gamma = within-sample slopes of delta on
   z = [dToken, |dToken|, log(1 + nToken_correct)] (fitted on the training
   pairs), the adjusted direction is
        w_adj = unit( mean_train(delta) - mean_train(z) . gamma ),
   the direction the probe would estimate if the two answers did not differ
   in average length. It is scored on held-out pairs, on the raw delta and on
   the delta with its per-pair linear length part removed. Also reported: the
   fraction of the centroid that the average length difference accounts for,
   the cosine between the centroid and each slope, and the AUROC when the
   probe is trained AND tested only on equal-token pairs.
E. Length transfer: direction trained on the short half of the pairs (median of
   mean answer length) and scored on the long half, and vice versa.

Usage
  python e4_length_audit.py [--models qwen,llama]
Env overrides: DATA, CACHE, OUT, TOKENIZER_STUB=1 (whitespace tokens, for tests),
MODEL_PATHS_JSON (dict tag -> path).
"""
from __future__ import annotations
import os, json, time, argparse
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

SEEDS = [42, 0, 1, 7, 123]
N_SPLITS = 5
TYPES = ["numeric", "terminology", "regulation", "entity", "causal"]
MODELS = {
    "qwen": "Qwen2.5-7B",
    "llama": "Llama-3.1-8B",
    "mistral": "Mistral-7B-v0.1",
    "internlm2": "InternLM2-7B",
    "deepseek": "DeepSeek-LLM-7B",
}
MODEL_PATHS = {
    "qwen": "/data/wyy/models/Qwen2.5-7B",
    "llama": "/data/wyy/models/Llama-3.1-8B",
    "mistral": "/data/wyy/models/Mistral-7B-v0.1",
    "internlm2": "/data/wyy/models/InternLM2-7B",
    "deepseek": "/data/wyy/models/DeepSeek-LLM-7B",
}
DATA = os.environ.get("DATA", "/data/wyy/data/powerhallu/powerhallu_full344.jsonl")
CACHE = os.environ.get("CACHE", "/data/wyy/cross_hidden_states_v2.npz")
OUT = os.environ.get("OUT", "/data/wyy/results_E4_length_audit.json")
TEMPLATE = "问题：{q}\n回答：{a}"
MAX_LENGTH = 256
SURFACE = ["tok_len", "char_len", "n_digits", "digit_ratio", "n_latin", "cjk_ratio"]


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


def _aug(D):
    n = D.shape[0]
    return (np.concatenate([D, -D], axis=0),
            np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)]),
            np.concatenate([np.arange(n), np.arange(n)]))


def _fold_auc(D, fold_of_pair, fitter):
    """Mean of fold AUROCs; fitter(train_true_deltas) -> scoring function."""
    aucs = []
    for f in np.unique(fold_of_pair):
        te = fold_of_pair == f
        score = fitter(D[~te])
        m = int(te.sum())
        s = score(D[te])
        aucs.append(float(roc_auc_score(np.r_[np.ones(m), np.zeros(m)], np.r_[s, -s])))
    return float(np.mean(aucs))


def cv_centroid(D, seed):
    """Identical in value to delta_probe.cv_detect (works for any width)."""
    return _fold_auc(D, assign_folds(D.shape[0], N_SPLITS, seed), lambda tr: (lambda x: x @ unit(tr.mean(axis=0))))


def cv_lr(D, seed, C=1.0):
    """L2 logistic regression in the same augmented space (fold-safe)."""
    def fit(tr):
        mu, sd = tr.mean(axis=0), tr.std(axis=0) + 1e-8
        A, y, _ = _aug(tr)
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=2000).fit((A - mu) / sd, y)
        return lambda x: clf.decision_function((x - mu) / sd)
    return _fold_auc(D, assign_folds(D.shape[0], N_SPLITS, seed), fit)


def _len_slope(D, Z, tr_idx):
    """Slopes of delta on Z, fitted on the training pairs only.

    Returns (mu, sd, beta) with beta the slopes in standardised units, i.e.
    delta ~ constant + sum_j ((Z_j - mu_j) / sd_j) * beta[j]. The constant is
    left out on purpose, see cv_len_adjusted_centroid."""
    mu, sd = Z[tr_idx].mean(axis=0), Z[tr_idx].std(axis=0) + 1e-8
    Zs = (Z - mu) / sd
    beta, *_ = np.linalg.lstsq(Zs[tr_idx], D[tr_idx].astype(np.float64), rcond=None)
    return mu, sd, beta


def _centroid_len_explained(D, Z, idx):
    """Part of the centroid that is explained by the AVERAGE signed length difference.

    Only the signed dToken column (Z[:, 0]) has a meaningful intervention ("the two answers
    do not differ in average length"); the other regressors are controls. With the
    partial slope of delta on dToken in raw units, gamma = beta[0] / sd[0], the average
    length difference contributes  mean(dToken) * gamma  to the centroid."""
    mu, sd, beta = _len_slope(D, Z, idx)
    c = D[idx].astype(np.float64).mean(axis=0)
    c_len = mu[0] * (beta[0] / sd[0])
    return c, c_len, beta, mu, sd


def cv_len_adjusted_centroid(D, Z, seed):
    """Part D: probe with the length-explained part of the centroid removed.

    For a centroid probe the whole signal is the mean of delta, so residualising delta
    against an intercept removes everything, and residualising delta against centred
    regressors leaves a length shortcut inside the mean (both were checked on synthetic
    data and rejected). The well-posed control is the ADJUSTED CENTROID:

        w_adj = unit( mean_train(delta) - mean_train(dToken) * gamma_dToken )

    i.e. the direction the probe would estimate if hallucinated and correct answers
    did not differ in average length (gamma_dToken = partial within-sample slope of
    delta on dToken, fitted on the training pairs). Scores on the held-out pairs:
      (i)  raw test delta projected on w_adj
      (ii) test delta with its per-pair linear length part removed, projected on w_adj
    Flipped copies negate the score, exactly as in delta_probe.py."""
    fold = assign_folds(D.shape[0], N_SPLITS, seed)
    a1, a2 = [], []
    for f in np.unique(fold):
        tr_idx, te_idx = np.where(fold != f)[0], np.where(fold == f)[0]
        c, c_len, beta, mu, sd = _centroid_len_explained(D, Z, tr_idx)
        w_adj = unit(c - c_len)
        D64 = D.astype(np.float64)
        s1 = D64[te_idx] @ w_adj
        s2 = (D64[te_idx] - ((Z[te_idx] - mu) / sd) @ beta) @ w_adj
        m = len(te_idx)
        y = np.r_[np.ones(m), np.zeros(m)]
        a1.append(float(roc_auc_score(y, np.r_[s1, -s1])))
        a2.append(float(roc_auc_score(y, np.r_[s2, -s2])))
    return float(np.mean(a1)), float(np.mean(a2))


def length_geometry(D, Z):
    """Descriptive (full data): how much of the centroid is the average length difference.

    fraction  = projection of mean(dToken) * gamma_dToken onto the centroid direction,
               divided by the centroid norm (1 = the centroid is entirely the average
               length difference, 0 = orthogonal to it);
    cosines   = |cos| between the centroid and the partial slope of each regressor
               (in delta space);
    variance  = share of the total variance of delta that is linear in Z."""
    n = D.shape[0]
    c, c_len, beta, mu, sd = _centroid_len_explained(D, Z, np.arange(n))
    resid = D.astype(np.float64) - ((Z - mu) / sd) @ beta
    gamma = [beta[j] / sd[j] for j in range(Z.shape[1])]
    cos = [float(abs(np.dot(unit(c), unit(g)))) for g in gamma]
    r2 = 1.0 - float(((resid - resid.mean(axis=0)) ** 2).sum()) / float(((D.astype(np.float64) - c) ** 2).sum())
    return {"mean_dToken": round(float(mu[0]), 4),
            "centroid_fraction_from_mean_length_difference": round(float(np.dot(c_len, c) / (np.dot(c, c) + 1e-24)), 4),
            "cos_centroid_vs_slope": [round(x, 4) for x in cos],
            "cos_centroid_vs_mean_length_contribution": round(float(abs(np.dot(unit(c), unit(c_len)))), 4),
            "delta_variance_explained_by_length": round(r2, 4)}


def spearman_rho(a, b):
    """Spearman rho, or None when one input is constant (undefined correlation)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.min() == a.max() or b.min() == b.max():
        return None
    return float(spearmanr(a, b)[0])


def oof_scores(D, seed):
    fold = assign_folds(D.shape[0], N_SPLITS, seed)
    oof = np.zeros(D.shape[0])
    for f in np.unique(fold):
        te = fold == f
        oof[te] = D[te] @ unit(D[~te].mean(axis=0))
    return oof


def stratum_auc(oof, idx):
    if len(idx) == 0:
        return None
    m = len(idx)
    return float(roc_auc_score(np.r_[np.ones(m), np.zeros(m)], np.r_[oof[idx], -oof[idx]]))


def surface_features(ans, n_tok):
    c = max(len(ans), 1)
    nd = sum(ch.isdigit() for ch in ans)
    latin = sum(ch.isascii() and ch.isalpha() for ch in ans)
    cjk = sum("\u4e00" <= ch <= "\u9fff" for ch in ans)
    return {"tok_len": float(n_tok), "char_len": float(len(ans)), "n_digits": float(nd),
            "digit_ratio": nd / c, "n_latin": float(latin), "cjk_ratio": cjk / c}


def token_lengths(tag, texts):
    """Token count per text. TOKENIZER_STUB=1 -> whitespace tokens (tests only)."""
    if os.environ.get("TOKENIZER_STUB") == "1":
        return np.array([len(t.split()) + 2 for t in texts]), {"tokenizer": "stub", "truncated": 0}
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HOME", "/data/wyy/hf_cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer
    path = MODEL_PATHS[tag]
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=(tag == "internlm2"))
    n = [len(tok(t)["input_ids"]) for t in texts]
    return np.array(n), {"tokenizer": os.path.basename(path), "vocab": len(tok),
                         "truncated": int(sum(x > MAX_LENGTH for x in n))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()
    tags = [t.strip() for t in args.models.split(",") if t.strip()]
    if os.environ.get("MODEL_PATHS_JSON"):
        MODEL_PATHS.update(json.loads(os.environ["MODEL_PATHS_JSON"]))

    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    n_pair = len(rows)
    types = np.array([r["type"] for r in rows])
    qs = [r["question"].strip() for r in rows]
    corr = [r["correct_answer"].strip() for r in rows]
    hall = [r["hallucinated_answer"].strip() for r in rows]
    texts = []
    for i in range(n_pair):
        texts.append(TEMPLATE.format(q=qs[i], a=corr[i]))
        texts.append(TEMPLATE.format(q=qs[i], a=hall[i]))
    log("DATA", DATA, "pairs", n_pair, "types", {t: int((types == t).sum()) for t in TYPES})
    d = np.load(CACHE)

    res = {"experiment": "E4 length and surface-feature audit for the paired-difference probe",
           "data": os.path.basename(DATA), "cache": os.path.basename(CACHE), "n_pairs": n_pair,
           "template": TEMPLATE.replace("\n", "\\n"), "max_length_at_extraction": MAX_LENGTH,
           "seeds": SEEDS, "n_splits": N_SPLITS, "surface_features": SURFACE,
           "surface_feature_space": "per-pair differences f(h) - f(c), probed with the delta_probe.py protocol",
           "models": {}}
    for tag in tags:
        t0 = time.time()
        layers = sorted(int(k.split("__")[1]) for k in d.files if k.startswith(tag + "__"))
        Ds = {}
        for L in layers:
            X = d[f"{tag}__{L}"]
            assert X.shape[0] == 2 * n_pair, (tag, L, X.shape, n_pair)
            Ds[L] = np.array([X[2 * i + 1] - X[2 * i] for i in range(n_pair)], dtype=np.float32)
        curve = {L: np.mean([cv_centroid(Ds[L], s) for s in SEEDS]) for L in layers}
        Lo = max(curve, key=curve.get)
        D = Ds[Lo]
        m = {"full_name": MODELS.get(tag, tag), "oracle_layer": int(Lo),
             "oracle_auroc": round(float(curve[Lo]), 4), "n_layers": len(layers)}

        # ---- A. lengths
        try:
            ntok, tokinfo = token_lengths(tag, texts)
        except Exception as ex:  # tokenizer unavailable -> keep character-based parts
            log(f"{tag} tokenizer failed: {type(ex).__name__}: {ex}; falling back to characters")
            ntok, tokinfo = np.array([len(t) for t in texts], dtype=float), {"tokenizer": "CHARS(fallback)", "truncated": None}
        tc, th = ntok[0::2], ntok[1::2]
        dlen = th - tc
        fc = [surface_features(a, int(b)) for a, b in zip(corr, tc)]
        fh = [surface_features(a, int(b)) for a, b in zip(hall, th)]
        per_type_len = {}
        for t in TYPES:
            idx = np.where(types == t)[0]
            per_type_len[t] = {"n": int(len(idx)),
                               "mean_tok_correct": round(float(tc[idx].mean()), 2),
                               "mean_tok_hallu": round(float(th[idx].mean()), 2),
                               "share_equal_tokens": round(float((dlen[idx] == 0).mean()), 3),
                               "share_hallu_longer": round(float((dlen[idx] > 0).mean()), 3)}
        m["A_lengths"] = {
            "tokenizer": tokinfo, "total_tokens_mean": float(np.mean(ntok)),
            "tokens_correct": {"mean": round(float(tc.mean()), 2), "median": float(np.median(tc)),
                               "p90": float(np.percentile(tc, 90))},
            "tokens_hallu": {"mean": round(float(th.mean()), 2), "median": float(np.median(th)),
                             "p90": float(np.percentile(th, 90))},
            "chars_correct_mean": round(float(np.mean([len(a) for a in corr])), 2),
            "chars_hallu_mean": round(float(np.mean([len(a) for a in hall])), 2),
            "share_equal_tokens": round(float((dlen == 0).mean()), 3),
            "share_abs_dtoken_eq1": round(float((np.abs(dlen) == 1).mean()), 3),
            "share_abs_dtoken_ge2": round(float((np.abs(dlen) >= 2).mean()), 3),
            "share_hallu_longer": round(float((dlen > 0).mean()), 3),
            "share_correct_longer": round(float((dlen < 0).mean()), 3),
            "per_type": per_type_len,
        }

        # ---- B. surface baselines
        Fc = np.array([[f[k] for k in SURFACE] for f in fc])
        Fh = np.array([[f[k] for k in SURFACE] for f in fh])
        Xs = Fh - Fc                                      # per-pair surface differences
        single = {}
        for j, k in enumerate(SURFACE):
            x = Xs[:, j]
            acc_signed = float((x > 0).mean() + 0.5 * (x == 0).mean())
            single[k] = {"pairwise_acc_signed": round(acc_signed, 4),
                         "pairwise_acc_informed": round(max(acc_signed, 1 - acc_signed), 4),
                         "centroid_auroc_5seed": round(float(np.mean([cv_centroid(x[:, None], s) for s in SEEDS])), 4)}
        m["B_surface_baselines"] = {
            "single_features": single,
            "all_features_centroid_5seed": round(float(np.mean([cv_centroid(Xs, s) for s in SEEDS])), 4),
            "all_features_logreg_5seed": round(float(np.mean([cv_lr(Xs, s) for s in SEEDS])), 4),
            "reading": "signed = 'larger value means hallucinated' fixed before looking; informed = better of the two orientations",
        }

        # ---- C. strata from out-of-fold scores at the oracle layer
        mlen = (tc + th) / 2.0
        t1, t2 = np.percentile(mlen, [100 / 3, 200 / 3])
        strata = {"dtoken_eq0": np.where(dlen == 0)[0], "dtoken_abs1": np.where(np.abs(dlen) == 1)[0],
                  "dtoken_abs_ge2": np.where(np.abs(dlen) >= 2)[0],
                  "len_tertile_1_short": np.where(mlen <= t1)[0],
                  "len_tertile_2": np.where((mlen > t1) & (mlen <= t2))[0],
                  "len_tertile_3_long": np.where(mlen > t2)[0]}
        strata.update({f"type_{t}": np.where(types == t)[0] for t in TYPES})
        # type x equal-length cells: is the equal-token subset just a different type mix?
        strata.update({f"type_{t}__dtoken_eq0": np.where((types == t) & (dlen == 0))[0] for t in TYPES})
        strata.update({f"type_{t}__dtoken_ne0": np.where((types == t) & (dlen != 0))[0] for t in TYPES})
        strata["all"] = np.arange(n_pair)
        C = {}
        oofs = [oof_scores(D, s) for s in SEEDS]
        for name, idx in strata.items():
            vals = [stratum_auc(o, idx) for o in oofs]
            C[name] = {"n_pairs": int(len(idx)),
                       "auroc_mean": round(float(np.mean(vals)), 4),
                       "auroc_std": round(float(np.std(vals)), 4)}
        rhos = [spearman_rho(np.abs(o), np.abs(dlen)) for o in oofs]
        rhos_ok = [r for r in rhos if r is not None]
        m["C_strata_at_oracle_layer"] = {
            "note": "scores are outer out-of-fold projections of the full-data CV; AUROC computed within each stratum",
            "tercile_cutpoints_mean_tokens": [round(float(t1), 2), round(float(t2), 2)],
            **C,
            "spearman_abs_score_vs_abs_dtoken": {
                "defined": bool(rhos_ok),
                "mean_rho": round(float(np.mean(rhos_ok)), 4) if rhos_ok else None,
                "per_seed": [None if r is None else round(r, 4) for r in rhos]},
        }

        # ---- D. length-adjusted centroid
        Z = np.c_[dlen, np.abs(dlen), np.log1p(tc)]
        eq = np.where(dlen == 0)[0]
        part_d = [cv_len_adjusted_centroid(D, Z, s) for s in SEEDS]
        within_eq = [cv_centroid(D[eq], s) for s in SEEDS] if len(eq) >= 10 else []
        m["D_length_adjusted_centroid"] = {
            "note": "direction = training centroid minus the part explained by the AVERAGE length "
                    "difference through within-sample slopes (all fitted on training pairs). This is the "
                    "direction the probe would estimate if hallucinated and correct answers did not differ "
                    "in average length.",
            "regressors": ["dToken = nTok(h) - nTok(c)", "|dToken|", "log(1 + nTok(correct))"],
            "raw_auroc_mean": round(float(curve[Lo]), 4),
            "adjusted_dir_raw_delta_auroc_mean": round(float(np.mean([a for a, _ in part_d])), 4),
            "adjusted_dir_raw_delta_auroc_std": round(float(np.std([a for a, _ in part_d])), 4),
            "adjusted_dir_partialled_delta_auroc_mean": round(float(np.mean([b for _, b in part_d])), 4),
            "adjusted_dir_partialled_delta_auroc_std": round(float(np.std([b for _, b in part_d])), 4),
            "length_geometry_full_data": length_geometry(D, Z),
            "trained_and_tested_on_equal_token_pairs": {
                "n_pairs": int(len(eq)),
                "auroc_mean": round(float(np.mean(within_eq)), 4) if within_eq else None,
                "auroc_std": round(float(np.std(within_eq)), 4) if within_eq else None,
            },
        }

        # ---- E. length transfer
        med = float(np.median(mlen))
        short, long_ = np.where(mlen <= med)[0], np.where(mlen > med)[0]

        def transfer(a_idx, b_idx):
            w = unit(D[a_idx].mean(axis=0))
            s = D[b_idx] @ w
            k = len(b_idx)
            return float(roc_auc_score(np.r_[np.ones(k), np.zeros(k)], np.r_[s, -s]))
        m["E_length_transfer"] = {
            "median_cut_mean_tokens": round(med, 2), "n_short": int(len(short)), "n_long": int(len(long_)),
            "train_short_test_long": round(transfer(short, long_), 4),
            "train_long_test_short": round(transfer(long_, short), 4),
            "within_short_5seed": round(float(np.mean([cv_centroid(D[short], s) for s in SEEDS])), 4),
            "within_long_5seed": round(float(np.mean([cv_centroid(D[long_], s) for s in SEEDS])), 4),
        }
        m["runtime_s"] = round(time.time() - t0, 1)
        res["models"][tag] = m
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        A, B, Cc, Dd, E = (m["A_lengths"], m["B_surface_baselines"], m["C_strata_at_oracle_layer"],
                           m["D_length_adjusted_centroid"], m["E_length_transfer"])
        g = Dd["length_geometry_full_data"]
        log(f"{tag} L{Lo} raw={m['oracle_auroc']} | equal-tok share={A['share_equal_tokens']} "
            f"| surface best={max(v['pairwise_acc_informed'] for v in B['single_features'].values())} "
            f"LR={B['all_features_logreg_5seed']} | AUROC eq0={Cc['dtoken_eq0']['auroc_mean']}(n={Cc['dtoken_eq0']['n_pairs']}) "
            f"| adjusted-centroid={Dd['adjusted_dir_raw_delta_auroc_mean']}/"
            f"{Dd['adjusted_dir_partialled_delta_auroc_mean']} "
            f"| centroid fraction from mean length={g['centroid_fraction_from_mean_length_difference']} "
            f"| cos(centroid,dToken slope)={g['cos_centroid_vs_slope'][0]} "
            f"| within-eq={Dd['trained_and_tested_on_equal_token_pairs']['auroc_mean']} "
            f"| rho={Cc['spearman_abs_score_vs_abs_dtoken']['mean_rho']} "
            f"| transfer={E['train_short_test_long']}/{E['train_long_test_short']} | {m['runtime_s']}s")
    log("SAVED", OUT)


if __name__ == "__main__":
    main()
