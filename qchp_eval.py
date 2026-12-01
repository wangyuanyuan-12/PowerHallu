"""
QCHP evaluation (single-answer, question-conditioned).

Answers:  /data/wyy/cross_hidden_states_v2.npz   key {tag}__{L}      (688, d)
Questions:/data/wyy/qchp_question_states.npz     key {tag}__{style}__{L} (344, d)

Answer rows are [c0,h0,c1,h1,...]; y = [0,1]*344. Question states are repeated
twice so np.repeat(zq,2) aligns them to answer rows.

Methods (all group-safe 5-fold by pair, correct+hallucinated in same fold):
  abs       : LR(z_a)                          -> S2 baseline (paper 0.741)
  simple    : LR(z_a - z_q)                    -> alpha=1 subtraction
  qchp_sup  : LR(z_a - alpha*z_q), alpha chosen by INNER grouped 3-fold on
              outer-training pairs (fully supervised, leak-free)
  qchp_cent : w = centroid of paired deltas (train pairs only); score =
              w^T (z_a - alpha*z_q), alpha chosen by inner grouped 3-fold

Key theory note: for the two answers of the SAME question, score_c - score_h
= w^T(z_c - z_h), independent of alpha. Alpha only recalibrates ACROSS
questions, which is exactly what single-answer detection needs.

Env: QCHP_EVAL_MODELS=comma,list (default qwen); QCHP_B=bootstrap reps;
     QCHP_PERM=permutation reps
"""
from __future__ import annotations
import os, json, time, sys

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ANS = "/data/wyy/cross_hidden_states_v2.npz"
QUE = "/data/wyy/qchp_question_states.npz"
OUT = os.environ.get("QCHP_OUT", "/data/wyy/results_qchp.json")
MODELS = [m for m in os.environ.get("QCHP_EVAL_MODELS", "qwen").split(",") if m]
STYLES = ["prefix", "bare"]
ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
N_SPLITS = 5
SEED = 42
SEEDS = [42, 0, 1, 2, 3]
B_BOOT = int(os.environ.get("QCHP_B", "2000"))
B_PERM = int(os.environ.get("QCHP_PERM", "1000"))
C_REG = 1e-3


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def assign_folds(n_pairs: int, splits: int, seed: int) -> np.ndarray:
    """Deterministic pair -> fold map (GroupKFold equivalent)."""
    groups = np.arange(n_pairs)
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)
    fold = np.empty(n_pairs, dtype=int)
    for i, g in enumerate(groups):
        fold[g] = i % splits
    return fold


def lr_score(Ztr, ytr, Zte, C=C_REG, seed=SEED):
    sc = StandardScaler().fit(Ztr)
    clf = LogisticRegression(C=C, solver="liblinear", max_iter=1000,
                             random_state=seed)
    clf.fit(sc.transform(Ztr), ytr)
    return clf.predict_proba(sc.transform(Zte))[:, 1]


def abs_cv(Z, y, fold_ans, return_oof=False):
    oof = np.zeros(len(y))
    for f in range(N_SPLITS):
        tr, te = fold_ans != f, fold_ans == f
        oof[te] = lr_score(Z[tr], y[tr], Z[te])
    auc = float(roc_auc_score(y, oof))
    return (auc, oof) if return_oof else auc


def _inner_select_alpha(Za_tr, Zq_tr, y_tr, fold_pair_tr,
                        alpha_grid=ALPHA_GRID, inner=3, centroid_dir=None,
                        C=C_REG):
    """Pick alpha on outer-training answers via inner grouped CV. Returns alpha."""
    n_tr_pairs = len(y_tr) // 2
    inner_ans = np.repeat(assign_folds(n_tr_pairs, inner, seed=SEED + 7), 2)
    best_auc, best_alpha = -1.0, 0.0
    for a in alpha_grid:
        R = Za_tr - a * Zq_tr
        iaucs = []
        for j in range(inner):
            itr, ite = inner_ans != j, inner_ans == j
            if centroid_dir is None:
                s = lr_score(R[itr], y_tr[itr], R[ite], C=C)
            else:
                s = R[ite] @ centroid_dir
            iaucs.append(roc_auc_score(y_tr[ite], s))
        m = float(np.mean(iaucs))
        if m > best_auc:
            best_auc, best_alpha = m, a
    return best_alpha


def qchp_sup_cv(Za, Zq, y, fold_ans, fold_pair, return_oof=False,
                alpha_grid=ALPHA_GRID, C=C_REG):
    oof = np.zeros(len(y))
    chosen = []
    for f in range(N_SPLITS):
        tr, te = fold_ans != f, fold_ans == f
        fold_pair_tr = fold_pair[fold_pair != f]
        a = _inner_select_alpha(Za[tr], Zq[tr], y[tr], fold_pair_tr,
                                alpha_grid=alpha_grid, C=C)
        chosen.append(a)
        Rtr, Rte = Za[tr] - a * Zq[tr], Za[te] - a * Zq[te]
        oof[te] = lr_score(Rtr, y[tr], Rte, C=C)
    auc = float(roc_auc_score(y, oof))
    if return_oof:
        return auc, oof, chosen
    return auc


def qchp_cent_cv(Za, Zq, y, fold_ans, fold_pair, return_oof=False,
                 alpha_grid=ALPHA_GRID, C=C_REG):
    oof = np.zeros(len(y))
    chosen = []
    for f in range(N_SPLITS):
        tr, te = fold_ans != f, fold_ans == f
        tr_pairs = fold_pair != f
        D = Za[1::2][tr_pairs] - Za[0::2][tr_pairs]      # halluc - correct
        w = D.mean(axis=0)
        w = w / (np.linalg.norm(w) + 1e-10)
        a = _inner_select_alpha(Za[tr], Zq[tr], y[tr], None,
                                alpha_grid=alpha_grid, centroid_dir=w, C=C)
        chosen.append(a)
        oof[te] = (Za[te] - a * Zq[te]) @ w
    auc = float(roc_auc_score(y, oof))
    if return_oof:
        return auc, oof, chosen
    return auc


def oof_score_bootstrap(y, oof, B=B_BOOT, seed=SEED):
    """OOF score bootstrap: resample fixed OOF pair scores, no retraining."""
    rng = np.random.RandomState(seed)
    n_pairs = len(y) // 2
    aucs = []
    for _ in range(B):
        sel = rng.randint(0, n_pairs, n_pairs)
        idx = np.concatenate([2 * sel, 2 * sel + 1])
        yy, ss = y[idx], oof[idx]
        if len(np.unique(yy)) < 2:
            continue
        aucs.append(roc_auc_score(yy, ss))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def permutation_test(Za, Zq, y, B=B_PERM, seed=SEED):
    """Sign-flip null with a FIXED direction (closed-form, no LR refit).

    Direction w = centroid of paired deltas estimated once from the real labels;
    alpha fixed to its inner-CV value on the real data. Each replicate only
    flips each pair's label and recomputes AUROC by projection, so B=1000 takes
    seconds instead of hours. This matches the sign-flip test of the main paper
    and tests whether the fixed direction carries above-chance signal.
    """
    rng = np.random.RandomState(seed)
    n_pairs = len(y) // 2
    D = Za[1::2] - Za[0::2]                    # halluc - correct
    w = D.mean(axis=0)
    w = w / (np.linalg.norm(w) + 1e-10)
    a = _inner_select_alpha(Za, Zq, y, None, centroid_dir=w)
    scores = (Za - a * Zq) @ w
    null = []
    for _ in range(B):
        flip = rng.randint(0, 2, n_pairs)
        y_null = np.empty(len(y), dtype=int)
        for i in range(n_pairs):
            if flip[i] == 0:
                y_null[2 * i], y_null[2 * i + 1] = 0, 1
            else:
                y_null[2 * i], y_null[2 * i + 1] = 1, 0
        null.append(roc_auc_score(y_null, scores))
    null = np.asarray(null)
    observed = float(roc_auc_score(y, scores))
    return {
        "n": B,
        "observed_fixed_dir": round(observed, 4),
        "alpha_used": a,
        "mean": float(null.mean()),
        "std": float(null.std()),
        "q95": float(np.percentile(null, 95)),
        "p_empirical": float((null >= observed).mean()),
    }


def main():
    za_store = np.load(ANS)
    zq_store = np.load(QUE)
    n_pairs = int(zq_store[list(zq_store.keys())[0]].shape[0])
    y = np.asarray([0, 1] * n_pairs)
    fold_pair = assign_folds(n_pairs, N_SPLITS, SEED)
    fold_ans = np.repeat(fold_pair, 2)

    results = {
        "experiment": "QCHP single-answer question-conditioned probe",
        "answer_cache": ANS, "question_cache": QUE,
        "n_pairs": n_pairs, "n_answers": len(y),
        "alpha_grid": ALPHA_GRID, "outer_splits": N_SPLITS, "seed": SEED,
        "seeds_repeated": SEEDS, "C_reg": C_REG,
        "note": "abs=S2 baseline; qchp_sup=fully supervised alpha via inner grouped 3-fold; "
                "qchp_cent=paired-delta centroid direction + inner alpha. "
                "Alpha affects only cross-question calibration, not within-question ranking.",
        "models": {},
    }

    for tag in MODELS:
        log(f"=== model {tag} ===")
        qmeta = json.load(open(QUE + ".meta.json", encoding="utf-8"))["models"][tag]
        nlayers = qmeta["nlayers"]
        results["models"][tag] = {"nlayers": nlayers, "hidden": qmeta["hidden"], "styles": {}}

        for style in STYLES:
            log(f"--- {tag}/{style}: layer sweep ---")
            sweep = {}
            for L in range(nlayers):
                Za = za_store[f"{tag}__{L}"]
                Zq = np.repeat(zq_store[f"{tag}__{style}__{L}"], 2, axis=0)
                a_abs = abs_cv(Za, y, fold_ans)
                a_simple = abs_cv(Za - Zq, y, fold_ans)
                a_sup = qchp_sup_cv(Za, Zq, y, fold_ans, fold_pair)
                a_cent = qchp_cent_cv(Za, Zq, y, fold_ans, fold_pair)
                sweep[str(L)] = {
                    "abs": round(a_abs, 4), "simple": round(a_simple, 4),
                    "qchp_sup": round(a_sup, 4), "qchp_cent": round(a_cent, 4),
                }
            best_key = max(sweep, key=lambda k: sweep[k]["qchp_sup"])
            Lbest = int(best_key)
            log(f"{tag}/{style}: best qchp_sup L{Lbest}={sweep[best_key]['qchp_sup']} "
                f"| abs@L{Lbest}={sweep[best_key]['abs']} simple={sweep[best_key]['simple']}")

            style_res = {
                "sweep": sweep,
                "oracle_qchp_layer": Lbest,
                "oracle_qchp_sup": sweep[best_key]["qchp_sup"],
                "oracle_abs_at_that_layer": sweep[best_key]["abs"],
                "oracle_simple_at_that_layer": sweep[best_key]["simple"],
            }

            if style == "prefix":
                # Phase B: 5 seeds + bootstrap + permutation at oracle layer
                Za = za_store[f"{tag}__{Lbest}"]
                Zq = np.repeat(zq_store[f"{tag}__{style}__{Lbest}"], 2, axis=0)
                seed_runs = {}
                for sd in SEEDS:
                    fp = assign_folds(n_pairs, N_SPLITS, sd)
                    fa = np.repeat(fp, 2)
                    seed_runs[str(sd)] = {
                        "abs": round(abs_cv(Za, y, fa), 4),
                        "simple": round(abs_cv(Za - Zq, y, fa), 4),
                        "qchp_sup": round(qchp_sup_cv(Za, Zq, y, fa, fp), 4),
                        "qchp_cent": round(qchp_cent_cv(Za, Zq, y, fa, fp), 4),
                    }
                style_res["five_seeds"] = seed_runs
                style_res["five_seed_mean"] = {
                    m: round(float(np.mean([seed_runs[str(s)][m] for s in SEEDS])), 4)
                    for m in ["abs", "simple", "qchp_sup", "qchp_cent"]
                }

                # OOF bootstrap CI for the main method (seed 42, oracle layer)
                auc_oof, oof, alphas = qchp_sup_cv(
                    Za, Zq, y, fold_ans, fold_pair, return_oof=True)
                style_res["qchp_sup_oof"] = {
                    "auroc": round(auc_oof, 4),
                    "ci95": oof_score_bootstrap(y, oof),
                    "alphas_per_fold": alphas,
                }
                auc_abs, oof_abs = abs_cv(Za, y, fold_ans, return_oof=True)
                style_res["abs_oof"] = {
                    "auroc": round(auc_abs, 4),
                    "ci95": oof_score_bootstrap(y, oof_abs),
                }
                log(f"bootstrap qchp_sup {auc_oof:.4f} CI={style_res['qchp_sup_oof']['ci95']} "
                    f"abs {auc_abs:.4f} CI={style_res['abs_oof']['ci95']}")

                log(f"permutation test B={B_PERM} ...")
                style_res["permutation"] = permutation_test(
                    Za, Zq, y, B=B_PERM)
                log(f"null mean={style_res['permutation']['mean']:.4f} "
                    f"q95={style_res['permutation']['q95']:.4f}")

            results["models"][tag]["styles"][style] = style_res
            with open(OUT, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            log("checkpoint saved", OUT)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log("DONE", OUT)

    print(json.dumps({
        tag: {
            s: {
                "best_layer": results["models"][tag]["styles"][s]["oracle_qchp_layer"],
                "qchp_sup": results["models"][tag]["styles"][s]["oracle_qchp_sup"],
                "abs": results["models"][tag]["styles"][s]["oracle_abs_at_that_layer"],
                "simple": results["models"][tag]["styles"][s]["oracle_simple_at_that_layer"],
            } for s in STYLES
        } for tag in MODELS
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
