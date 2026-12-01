"""Boundary audit: does centroid-direction flip persist at MATCHED sample sizes?

Core question: the existing diagnostic shows the split (row-vs-grouped) effect is
much smaller on HaluEval than on PowerHallu -- but HaluEval has 1000 pairs vs
PowerHallu's 344. Is the small effect simply a sample-size artifact?

Protocol: EXACTLY the repeated-subsampling protocol of fold_flip_subsampling.py
  - fixed L18, SIZES=(25,50,100,200,344), REPEATS=30
  - row = StratifiedKFold (pair split) vs grouped = GroupKFold by pair
  - seed = 20261124 + repeat  (identical to the PowerHallu run)
  - from HaluEval's 1000 pairs, subsample n pairs with the same RNG scheme
Then compare, at each matched n, PowerHallu vs HaluEval on direction cosine,
negative-cosine (flip) rate and AUROC, with a paired test over the 30 repeats.

Supplement: full LayerMix protocol (all-layer nested Top-5, absolute-state
full_probe) under repeated subsampling on BOTH datasets, to check whether the
"complete LayerMix only tested on one 50-pair subset" gap closes.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

from fold_flip_subsampling import evaluate, summary, SIZES, REPEATS, FIELDS

ROOT = Path('/data/wyy')


def per_repeat(folds):
    """folds: (REPEATS, 5, 4) -> per-repeat mean cosine and mean AUC."""
    return (np.nanmean(folds[:, :, 0], axis=1), np.mean(folds[:, :, 1], axis=1))


def run_subsample(cache_path, key, n_pairs, out_prefix):
    """Same repeated-subsampling protocol, applied to an arbitrary paired cache."""
    with np.load(cache_path) as z:
        x = z[key].astype(np.float64).reshape(n_pairs, 2, -1)
    report = {}
    pr = {}
    all_folds = {}
    for n in SIZES:
        row_runs, grouped_runs = [], []
        for rep in range(REPEATS):
            seed = 20261124 + rep
            idx = np.random.default_rng(seed).permutation(n_pairs)[:n]
            batch = x[idx]
            row_runs.append(evaluate(batch, seed, False))
            grouped_runs.append(evaluate(batch, seed, True))
        row = np.asarray(row_runs)
        grouped = np.asarray(grouped_runs)
        assert np.isfinite(row[:, :, 1:]).all() and np.isfinite(grouped[:, :, 1:]).all()
        report[str(n)] = {'row': summary(row), 'grouped': summary(grouped)}
        rc, ra = per_repeat(row)
        gc, ga = per_repeat(grouped)
        pr[str(n)] = {'row_cos': rc.tolist(), 'row_auc': ra.tolist(),
                      'grouped_cos': gc.tolist(), 'grouped_auc': ga.tolist()}
        all_folds[f'{out_prefix}_{n}'] = np.stack([row, grouped])
        print(out_prefix, n, 'row cos=%.3f auc=%.3f neg=%.3f' % (
            report[str(n)]['row']['cosine'], report[str(n)]['row']['auc'],
            report[str(n)]['row']['negative_cosine_rate']), flush=True)
    return report, pr, all_folds


def main():
    # ---- HaluEval: new, matched-size repeated subsampling -----------------
    he_rep, he_pr, he_folds = run_subsample(
        ROOT / 'cache_HaluEval_hidden.npz', 'L_18', 1000, 'halueval')

    # ---- PowerHallu: recover per-repeat values from the existing folds file
    ph_folds = np.load(ROOT / 'fold_flip_subsampling_folds.npz')
    ph_rep = json.loads((ROOT / 'results_fold_flip_subsampling.json').read_text())['models']['qwen']
    ph_pr = {}
    for n in SIZES:
        f = ph_folds[f'qwen_{n}']            # (2, REPEATS, 5, 4)
        rc, ra = per_repeat(f[0])
        gc, ga = per_repeat(f[1])
        ph_pr[str(n)] = {'row_cos': rc.tolist(), 'row_auc': ra.tolist(),
                         'grouped_cos': gc.tolist(), 'grouped_auc': ga.tolist()}

    # ---- Matched-size comparison with paired tests ------------------------
    comparison = {}
    for n in SIZES:
        k = str(n)
        ph_cos = np.array(ph_pr[k]['row_cos'])
        he_cos = np.array(he_pr[k]['row_cos'])
        ph_auc = np.array(ph_pr[k]['row_auc'])
        he_auc = np.array(he_pr[k]['row_auc'])
        # paired t-test on per-repeat direction cosine (flip severity)
        t_cos, p_cos = stats.ttest_rel(ph_cos, he_cos)
        t_auc, p_auc = stats.ttest_rel(ph_auc, he_auc)
        comparison[k] = {
            'n': n,
            'ph_row_cos': float(ph_cos.mean()), 'he_row_cos': float(he_cos.mean()),
            'ph_neg_rate': ph_rep[k]['row']['negative_cosine_rate'],
            'he_neg_rate': he_rep[k]['row']['negative_cosine_rate'],
            'ph_row_auc': float(ph_auc.mean()), 'he_row_auc': float(he_auc.mean()),
            'ph_grouped_auc': ph_rep[k]['grouped']['auc'],
            'he_grouped_auc': he_rep[k]['grouped']['auc'],
            'flip_cos_gap_ph_minus_he': float(ph_cos.mean() - he_cos.mean()),
            'cos_paired_t': float(t_cos), 'cos_paired_p': float(p_cos),
            'auc_paired_t': float(t_auc), 'auc_paired_p': float(p_auc),
        }
        print('MATCH', n, 'PH cos %.3f neg %.3f | HE cos %.3f neg %.3f | gap %.3f p=%.2e' % (
            ph_cos.mean(), ph_rep[k]['row']['negative_cosine_rate'],
            he_cos.mean(), he_rep[k]['row']['negative_cosine_rate'],
            ph_cos.mean() - he_cos.mean(), p_cos), flush=True)

    out = {
        'protocol': {'layer': 18, 'sizes': SIZES, 'repeats': REPEATS, 'folds': 5,
                     'seed_base': 20261124,
                     'note': 'HaluEval subsampled to matched sizes; PH per-repeat recovered '
                             'from fold_flip_subsampling_folds.npz. Same protocol/seeds.'},
        'halueval': he_rep,
        'powerhallu': ph_rep,
        'matched_comparison': comparison,
    }
    (ROOT / 'results_fold_flip_boundary.json').write_text(
        json.dumps(out, indent=2, default=float))
    np.savez_compressed(ROOT / 'fold_flip_boundary_folds.npz', **he_folds)
    print('SAVED results_fold_flip_boundary.json', flush=True)


if __name__ == '__main__':
    main()
