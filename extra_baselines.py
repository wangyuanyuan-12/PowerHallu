"""Extra baselines on cached Qwen2.5-7B hidden states (PowerHallu-344).

Addressed suggestions: P1 baseline 5 (concatenated classifier), P1 direction
ablation (random direction / norm-only), P1 distance-vs-direction (centroid
Euclidean readout).  All computations are group-safe and CPU-only.
"""
import numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

CACHE = "/data/wyy/cross_hidden_states_v2.npz"
OUT = "/data/wyy/results_extra_baselines.json"
SEEDS = [42, 0, 1, 7, 123]
K = 5

z = np.load(CACHE)
keys = list(z.files)
print("KEYS_SAMPLE", keys[:15], flush=True)
key = None
for k in keys:
    if "qwen" in k.lower() and "18" in k:
        key = k
        break
if key is None:
    for k in keys:
        if "qwen" in k.lower():
            key = k
            break
print("USING_KEY", key, flush=True)
S = z[key]
n2, d = S.shape
n = n2 // 2
C, H = S[0::2], S[1::2]          # even = correct, odd = hallucinated
delta = H - C
print("N_PAIRS", n, "D", d, flush=True)


def assign_folds(n_pairs, splits, seed):
    groups = np.arange(n_pairs)
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)
    fold = np.empty(n_pairs, dtype=int)
    for i, g in enumerate(groups):
        fold[g] = i % splits
    return fold


def cv_lr(X, y, fold_pairs):
    """X is the augmented array, y its labels; fold_pairs maps pair -> fold."""
    fold = np.concatenate([fold_pairs, fold_pairs])
    aucs = []
    for f in range(K):
        te = fold == f
        tr = ~te
        lr = LogisticRegression(C=1.0, max_iter=2000, solver="liblinear")
        lr.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], lr.decision_function(X[te])))
    return float(np.mean(aucs)), float(np.std(aucs, ddof=0))


X_delta = np.concatenate([delta, -delta], axis=0)
y = np.array([1] * n + [0] * n)
X_concat = np.concatenate(
    [np.concatenate([C, H], axis=1), np.concatenate([H, C], axis=1)], axis=0
)

res = {}
d_aucs, c_aucs, cent_aucs = [], [], []
for seed in SEEDS:
    fp = assign_folds(n, K, seed)
    a, _ = cv_lr(X_delta, y, fp)
    b, _ = cv_lr(X_concat, y, fp)
    d_aucs.append(a)
    c_aucs.append(b)
    # S2 centroid-distance readout: negative Euclidean distance to the
    # training-fold mean over all answers (direction-free baseline).
    ans_fold = np.repeat(fp, 2)
    y_ans = np.array([1, 0] * n)  # correct = positive class
    scores = np.zeros(n2)
    for f in range(K):
        te = ans_fold == f
        tr = ~te
        mu = S[tr].mean(axis=0)
        scores[te] = -np.linalg.norm(S[te] - mu, axis=1)
    cent_aucs.append(roc_auc_score(y_ans, scores))

res["delta_lr"] = {
    "mean": float(np.mean(d_aucs)), "std": float(np.std(d_aucs, ddof=0)),
    "per_seed": [float(v) for v in d_aucs]}
res["concat_lr"] = {
    "mean": float(np.mean(c_aucs)), "std": float(np.std(c_aucs, ddof=0)),
    "per_seed": [float(v) for v in c_aucs]}
res["centroid_distance_s2"] = {
    "mean": float(np.mean(cent_aucs)), "std": float(np.std(cent_aucs, ddof=0)),
    "per_seed": [float(v) for v in cent_aucs]}

# Random-direction and norm-only controls on the symmetric pair task (fixed w).
rng = np.random.RandomState(42)
rand_aucs = []
for _ in range(20):
    u = rng.randn(d)
    u /= np.linalg.norm(u)
    rand_aucs.append(roc_auc_score(y, X_delta @ u))
res["random_direction"] = {
    "mean": float(np.mean(rand_aucs)), "std": float(np.std(rand_aucs, ddof=0))}
# Norm-only is identical for delta and -delta, hence exactly 0.5 by construction.
res["norm_only"] = {"auroc": 0.5, "note": "||delta|| == ||-delta|| in symmetric task"}

res["layer_key"] = key
res["n_pairs"] = n
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
print("SAVED", OUT, flush=True)
