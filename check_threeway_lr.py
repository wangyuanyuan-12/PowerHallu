"""Check: is 'AUROC collapses to 0.5 after projecting out the mean-shift direction' a finding or an identity?

For a centroid probe, w = unit(mean_train(delta)). Projecting w out of the training deltas makes their
mean exactly zero (up to float rounding), so the second centroid direction is rounding noise and its
AUROC is ~0.5 for ANY data. We test (1) the existing delta_probe.cv_threeway on pure noise, (2) the size
of the residual mean relative to the centroid on the real Qwen L18 deltas, and (3) the non-degenerate
version: a supervised L2 logistic regression on the residualised augmented deltas (and on the raw
augmented deltas as the capacity reference).
"""
import sys, json, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/data/wyy")
import delta_probe as dp

log = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)
rng = np.random.RandomState(0)
Dn = rng.randn(344, 3584).astype(np.float32)
for s in (42, 0):
    log(f"pure-noise cv_threeway seed {s}: {dp.cv_threeway(Dn, seed=s)}")
log(f"pure-noise cv_detect seed 42: {dp.cv_detect(Dn, seed=42)}")

d = np.load("/data/wyy/cross_hidden_states_v2.npz")
X = d["qwen__18"]
D = np.array([X[2 * i + 1] - X[2 * i] for i in range(344)], dtype=np.float32)
fold = dp.assign_folds(344, 5, 42)
for f in range(2):
    te = fold == f
    mu = D[~te].mean(axis=0)
    w = mu / (np.linalg.norm(mu) + 1e-10)
    resid_mean = dp.project_out(D[~te], w).mean(axis=0)
    log(f"fold {f}: ||residual mean|| / ||centroid|| = {np.linalg.norm(resid_mean) / np.linalg.norm(mu):.3e}")


def cv_lr_delta(Dm, seed, remove_centroid, C=1.0):
    """L2 logistic regression on augmented [delta; -delta], fold-safe by pair."""
    fl = dp.assign_folds(Dm.shape[0], 5, seed)
    aucs = []
    for f in range(5):
        te = fl == f
        tr_d, te_d = Dm[~te], Dm[te]
        if remove_centroid:
            m = tr_d.mean(axis=0)
            w = m / (np.linalg.norm(m) + 1e-10)
            tr_d, te_d = dp.project_out(tr_d, w), dp.project_out(te_d, w)
        # Scale only, NEVER centre: the augmented set [delta; -delta] is symmetric about the origin,
        # and centreing the true deltas would subtract the very centroid that separates the classes.
        sd = tr_d.std(axis=0) + 1e-8
        A = np.concatenate([tr_d / sd, -tr_d / sd])
        y = np.r_[np.ones(len(tr_d)), np.zeros(len(tr_d))]
        clf = LogisticRegression(C=C, solver="liblinear", max_iter=2000).fit(A, y)
        B = np.concatenate([te_d / sd, -te_d / sd])
        yt = np.r_[np.ones(len(te_d)), np.zeros(len(te_d))]
        aucs.append(float(roc_auc_score(yt, clf.decision_function(B))))
    return float(np.mean(aucs))


ORACLE = {"qwen": 18, "llama": 11, "mistral": 14, "internlm2": 11, "deepseek": 15}
only = sys.argv[1].split(",") if len(sys.argv) > 1 else list(ORACLE)
out = {}
for tag in only:
    X = d[f"{tag}__{ORACLE[tag]}"]
    Dm = np.array([X[2 * i + 1] - X[2 * i] for i in range(344)], dtype=np.float32)
    out[tag] = {"layer": ORACLE[tag], "centroid_5seed": round(float(np.mean([dp.cv_detect(Dm, seed=s) for s in (42, 0, 1)])), 4)}
    log(f"{tag} L{ORACLE[tag]} centroid AUROC (3 seeds) = {out[tag]['centroid_5seed']}")
    for name, rem in [("LR_raw_delta", False), ("LR_after_removing_centroid", True)]:
        for C in (1.0, 0.01):
            vals = []
            for s in (42, 0, 1):
                v = cv_lr_delta(Dm, s, rem, C)
                vals.append(v)
            key = f"{name}_C{C}"
            out[tag][key] = {"per_seed": [round(v, 4) for v in vals], "mean": round(float(np.mean(vals)), 4),
                             "std": round(float(np.std(vals)), 4)}
            log(f"{tag} {key}: AUROC {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    json.dump(out, open("/data/wyy/results_check_threeway_LR.json", "w"), indent=2)
log("SAVED /data/wyy/results_check_threeway_LR.json")
