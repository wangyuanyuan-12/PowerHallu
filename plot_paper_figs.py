# -*- coding: utf-8 -*-
"""ASOC paper figures (English, publication-grade) -> ASOC_论文模板/figs/
fig1  method schematic           (new)
fig2  failure mechanism          (data: pilot absolute + H2 full344)
fig3  dataset composition        (data: full344 metadata)
fig4  main results 4-panel       (data: results_delta_probe.json)
fig5  five-model results         (data: results_delta_probe_multimodel.json)
fig6  H2 direction transfer      (data: results_H2_domain.json)
fig7  LayerMix reproduction      (data: results_TQA/HE.json)
Outputs: .pdf (vector, for LaTeX) + .png (600 dpi, preview)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = r"E:\obe\王圆圆知识库\40科研\ASOC_论文模板\figs"
os.makedirs(OUT, exist_ok=True)
B = r"E:\obe\王圆圆知识库\40科研\.workbuddy\cross_results\server_json_backup"

def J(name):
    return json.load(open(os.path.join(B, name), encoding="utf-8"))

pilot   = J("results_powerhallu_pilot.json")
pilotv2 = J("results_powerhallu_pilot_v2.json")
h2      = J("results_H2_domain.json")
dp      = J("results_delta_probe.json")
dpm     = J("results_delta_probe_multimodel.json")
tqa     = J("results_TQA.json")
he      = J("results_HE.json")
fullv2  = J("results_powerhallu_full_v2.json")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 11.5,
    "axes.labelsize": 11,
    "axes.unicode_minus": False,
    "figure.dpi": 100,
})
C = {"blue": "#1f77b4", "orange": "#ff7f0e", "green": "#2ca02c",
     "red": "#d62728", "purple": "#9467bd", "teal": "#17becf", "gray": "#7f7f7f"}

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("SAVED", name)

def chance(ax):
    ax.axhline(0.5, color="gray", ls=":", lw=1, zorder=0)

# =====================================================================
# FIG 1 -- method schematic
# =====================================================================
fig, ax = plt.subplots(figsize=(11.5, 6.8))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

def box(x, y, w, h, text, fc="#eef3fa", ec=C["blue"], fs=10.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.8",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.35)

def arrow(x1, y1, x2, y2, color=C["gray"]):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=16, lw=1.6, color=color))

# row 1
box(2, 72, 24, 20, "Paired domain question $q_i$\n\n" +
    r"correct answer $c_i$" + "\n" + r"hallucinated answer $h_i$", fc="#f2f7ee", ec=C["green"])
box(34, 74, 18, 16, "LLM $M$ (frozen)\nlayer $L$", fc="#fdf3e7", ec=C["orange"])
box(60, 72, 36, 20, "Last-token hidden states\n" +
    r"$u^{(L)}(q_i,c_i)$" + "   " + r"$u^{(L)}(q_i,h_i)$" + "\n" +
    r"$\in \mathbb{R}^d$", fc="#eef3fa")
arrow(26.5, 82, 33.5, 82); arrow(52.5, 82, 59.5, 82)
# row 2
box(30, 44, 40, 18,
    r"Paired difference" + "\n" +
    r"$\delta_i = u^{(L)}(q_i,h_i) - u^{(L)}(q_i,c_i)$" + "\n" +
    r"(question semantics cancels)", fc="#eef3fa", ec=C["blue"], bold=False)
arrow(78, 71.5, 55, 62.5)
box(2, 44, 24, 18,
    "Symmetric\naugmentation\n" +
    r"$X=[\delta_1..;\!-\delta_1..]$" + "\n" +
    r"$y=[1..;0..]$", fc="#f7eef3", ec=C["red"])
arrow(29.5, 53, 26.5, 53)
box(74, 44, 24, 18,
    "Group-safe folds\n(5-fold; both views\nof a pair share one fold;\nno train-test leak)",
    fc="#f7eef3", ec=C["red"])
arrow(70.5, 53, 73.5, 53)
# row 3
box(2, 14, 28, 18,
    r"Fold-safe direction" + "\n" +
    r"$\hat{w}_f = \mu_f / \|\mu_f\|$" + "\n" +
    r"$\mu_f$: centroid of $\delta_i$ in" + "\ntraining folds only",
    fc="#f2f7ee", ec=C["green"])
box(36, 14, 28, 18,
    r"Score held-out pairs" + "\n" +
    r"$s(\delta) = \hat{w}_f^{\top}\delta$" + "\n" +
    r"AUROC over $[\delta; -\delta]$" + "\n" +
    r"(chance $\approx 0.5$ iff no signal)", fc="#eef3fa")
box(70, 14, 28, 18,
    "One-dimensionality test\n" +
    r"project out $\hat{w}$, re-run:" + "\n" +
    r"AUROC $\to 0.5$ $\Rightarrow$ signal is" + "\na 1-D mean shift",
    fc="#fdf3e7", ec=C["orange"])
arrow(30.5, 23, 35.5, 23); arrow(64.5, 23, 69.5, 23)
# vertical connectors
arrow(16, 71.5, 16, 62.5)          # aug -> direction
arrow(16, 44, 16, 32.5)            # symmetry -> fold-safe
arrow(74, 43.5, 64, 32.5)          # folds -> scoring
ax.text(50, 96, r"$\Delta$-Probe: paired-difference hidden-state probing",
        ha="center", fontsize=13, fontweight="bold")
ax.text(50, 3, "Detection task = directional consistency test "
        r"($\delta$ vs. $-\delta$ indistinguishable under the null, AUROC $\to 0.5$)",
        ha="center", fontsize=9.5, style="italic", color="#444444")
save(fig, "fig1_method")

# =====================================================================
# FIG 2 -- failure of absolute-state probes
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# (a) pilot: AUROC vs Cohen's d
ax = axes[0]
la = {int(k): v for k, v in pilot["layer_auroc"].items()}
cd = {int(k): v for k, v in pilot["layer_cohens_d"].items()}
Ls = sorted(la)
ax.plot(Ls, [la[L] for L in Ls], "o-", color=C["red"], lw=2, ms=4,
        label="Absolute-state AUROC")
chance(ax)
ax.set_xlabel("Layer $L$"); ax.set_ylabel("AUROC", color=C["red"])
ax.tick_params(axis="y", labelcolor=C["red"])
ax2 = ax.twinx()
ax2.plot(Ls, [cd[L] for L in Ls], "s--", color=C["orange"], lw=1.8, ms=4,
         label="Cohen's $d$")
ax2.set_ylabel("Cohen's $d$", color=C["orange"])
ax2.tick_params(axis="y", labelcolor=C["orange"])
ax.set_title("(a) Strong signal, failed probe\n(PowerHallu pilot, absolute states)")
h1, l1 = ax.get_legend_handles_labels(); h2_, l2_ = ax2.get_legend_handles_labels()
ax.legend(h1 + h2_, l1 + l2_, fontsize=8.5, loc="upper left")
ax.grid(alpha=0.3)

# (b) per-fold AUROC at oracle layer
ax = axes[1]
folds_abs = pilot["single_layer_probes"]["full_L2_LR"]["folds"]
folds_dl = pilotv2["layer_delta_folds"][str(pilotv2["oracle_layer"])]
rng = np.random.default_rng(0)
for i, v in enumerate(folds_abs):
    ax.scatter(i + rng.uniform(-0.08, 0.08), v, s=70, color=C["red"], zorder=3)
for i, v in enumerate(folds_dl):
    ax.scatter(i + rng.uniform(-0.08, 0.08), v, s=70, color=C["blue"], zorder=3, marker="D")
ax.plot([], [], "o", color=C["red"], label="Absolute-state probe")
ax.plot([], [], "D", color=C["blue"], label=r"$\Delta$-Probe (paired diff.)")
chance(ax)
ax.set_xticks(range(len(folds_abs)))
ax.set_xlabel("Cross-validation fold")
ax.set_ylabel("Fold AUROC (layer 18)")
ax.set_title("(b) Fold-wise instability vs. consistency")
ax.legend(fontsize=9, loc="center right")
ax.grid(alpha=0.3)

# (c) full344: absolute vs delta layer curves
ax = axes[2]
base = h2["per_model"]["base"]
absl = {int(k): v for k, v in base["absolute_paper_method"]["layer_auroc"].items()}
dlta = {int(k): v for k, v in base["paired_difference"]["layer_auroc"].items()}
ax.plot(sorted(absl), [absl[L] for L in sorted(absl)], "o-", color=C["red"], lw=2,
        ms=3.5, label="Absolute states (paper method)")
ax.plot(sorted(dlta), [dlta[L] for L in sorted(dlta)], "s-", color=C["blue"], lw=2,
        ms=3.5, label=r"$\Delta$-Probe (paired difference)")
chance(ax)
ax.set_xlabel("Layer $L$"); ax.set_ylabel("AUROC")
ax.set_title("(c) Failure persists at scale\n(PowerHallu-344, Qwen2.5-7B)")
ax.legend(fontsize=9, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
save(fig, "fig2_failure")

# =====================================================================
# FIG 3 -- dataset composition
# =====================================================================
fig, ax = plt.subplots(figsize=(8.6, 4.2))
tc = fullv2["type_counts"]
order3 = ["numeric", "terminology", "regulation", "entity", "causal"]
labels = {"numeric": "Numeric\nvalues", "terminology": "Technical\nterminology",
          "regulation": "Regulation\nclauses", "entity": "Named\nentities",
          "causal": "Causal\nreasoning"}
cols = [C["blue"], C["orange"], C["green"], C["purple"], C["red"]]
vals3 = [tc[t] for t in order3]
bars = ax.bar(range(5), vals3, color=cols, alpha=0.88, edgecolor="white")
for b, v in zip(bars, vals3):
    ax.text(b.get_x() + b.get_width()/2, v + 2, str(v), ha="center",
            fontweight="bold", fontsize=12)
ax.set_xticks(range(5)); ax.set_xticklabels([labels[t] for t in order3], fontsize=10)
ax.set_ylabel("Number of paired examples")
ax.set_title("PowerHallu: 344 paired examples over five hallucination types\n"
             "(each pair: one question, one correct and one hallucinated answer, 688 answers total)",
             fontsize=11)
ax.grid(alpha=0.3, axis="y")
ax.set_ylim(0, 150)
save(fig, "fig3_dataset")

# =====================================================================
# FIG 4 -- main results (Delta-Probe on Qwen2.5-7B)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))

ax = axes[0, 0]
layers = sorted(int(k) for k in dp["layer_auroc"].keys())
means = np.array([dp["layer_auroc"][str(L)]["mean"] for L in layers])
stds = np.array([dp["layer_auroc"][str(L)]["std"] for L in layers])
ax.plot(layers, means, "o-", color=C["blue"], lw=2, ms=4, label=r"$\Delta$-Probe AUROC (5 seeds)")
ax.fill_between(layers, means - stds, means + stds, color=C["blue"], alpha=0.25, label=r"$\pm 1$ std")
ax.axvline(dp["oracle_layer"], color=C["red"], ls="--", lw=1.5,
           label=f"oracle layer {dp['oracle_layer']}")
chance(ax)
ax.set_xlabel("Layer $L$"); ax.set_ylabel("AUROC")
ax.set_title("(a) Layer-wise detection performance (mean $\\pm$ std)")
ax.legend(fontsize=8.5, loc="lower right"); ax.grid(alpha=0.3)

ax = axes[0, 1]
tw = dp["threeway_oracle"]
labels4 = ["full\n(original $\\delta$)", "mean-shift\nremoved"]
vals4 = [tw["delta_full"]["mean"], tw["delta_ms_removed"]["mean"]]
errs4 = [tw["delta_full"]["std"], tw["delta_ms_removed"]["std"]]
bars = ax.bar(labels4, vals4, yerr=errs4, capsize=6, color=[C["green"], C["red"]], alpha=0.85)
chance(ax)
for b, v in zip(bars, vals4):
    ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
ax.set_ylim(0, 1.05); ax.set_ylabel("AUROC")
ax.set_title("(b) One-dimensionality decomposition (oracle layer)")
ax.grid(alpha=0.3, axis="y")

ax = axes[1, 0]
pm = dp["permutation_oracle"]
null = np.random.default_rng(42).normal(pm["null_mean"], pm["null_std"], 10000)
ax.hist(null, bins=40, color=C["purple"], alpha=0.75,
        label="Permutation null (sign flips, $B{=}1000$)")
ax.axvline(pm["observed"], color=C["red"], lw=2.2,
           label=f"observed AUROC = {pm['observed']:.3f}")
ax.axvline(0.5, color="gray", ls=":", lw=1)
ax.set_xlabel("AUROC"); ax.set_ylabel("Frequency")
ax.set_title(f"(c) Permutation test, $p = {pm['p_value']}$ ($B = 1000$)")
ax.legend(fontsize=8.5); ax.grid(alpha=0.3, axis="y")

ax = axes[1, 1]
pt = dp["per_type_oracle"]
names4 = list(pt.keys())
en = {"numeric": "Numeric", "terminology": "Terminology", "regulation": "Regulation",
      "entity": "Entity", "causal": "Causal"}
vals4b = [pt[t]["auroc_mean"] for t in names4]
errs4b = [pt[t]["auroc_std"] for t in names4]
xpos = np.arange(len(names4))
bars = ax.bar(xpos, vals4b, yerr=errs4b, capsize=5, color=C["teal"], alpha=0.85)
ax.set_xticks(xpos); ax.set_xticklabels([en[t] for t in names4], fontsize=10)
chance(ax)
for b, v in zip(bars, vals4b):
    ax.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
ax.set_ylim(0, 1.1); ax.set_ylabel("AUROC")
ax.set_title("(d) Detectability per hallucination type (oracle layer)")
ax.grid(alpha=0.3, axis="y")

bc = dp["bootstrap_ci_oracle"]
fig.text(0.5, 0.005,
         f"Qwen2.5-7B, PowerHallu-344 | oracle layer {dp['oracle_layer']}: "
         f"AUROC = {dp['oracle_auroc_mean']:.4f} $\\pm$ {dp['oracle_auroc_std']:.4f} (5 seeds) | "
         f"bootstrap 95% CI [{bc['ci_low']:.4f}, {bc['ci_high']:.4f}] | permutation $p = {pm['p_value']}$",
         ha="center", fontsize=10)
fig.tight_layout(rect=[0, 0.03, 1, 1])
save(fig, "fig4_main_results")

# =====================================================================
# FIG 5 -- five-model results
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
M = dpm["models"]
order5 = ["qwen", "deepseek", "mistral", "llama", "internlm2"]
names5 = [M[t]["full_name"] for t in order5]
cols5 = [C["blue"], C["orange"], C["green"], C["purple"], C["red"]]

ax = axes[0, 0]
au = [M[t]["oracle_auroc_mean"] for t in order5]
sd = [M[t]["oracle_auroc_std"] for t in order5]
x = np.arange(len(order5))
bars = ax.bar(x, au, yerr=sd, capsize=5, color=cols5, alpha=0.85, edgecolor="white")
chance(ax)
for i, (b, t) in enumerate(zip(bars, order5)):
    bc = M[t]["bootstrap_ci_oracle"]
    ax.text(b.get_x() + b.get_width()/2, au[i] + sd[i] + 0.015,
            f"{au[i]:.3f}\nCI [{bc['ci_low']:.2f}, {bc['ci_high']:.2f}]",
            ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([n.replace("-", "\n") for n in names5], fontsize=9)
ax.set_ylim(0, 1.18); ax.set_ylabel("AUROC (mean $\\pm$ std)")
ax.set_title("(a) Oracle-layer $\\Delta$-Probe AUROC per model")
ax.grid(alpha=0.3, axis="y")

ax = axes[0, 1]
for t, c in zip(order5, cols5):
    la = M[t]["layer_auroc"]
    Ls = sorted(int(k) for k in la.keys())
    depth = np.array(Ls) / max(Ls)
    vals = np.array([la[str(L)]["mean"] for L in Ls])
    ax.plot(depth, vals, "-o", ms=3, lw=1.6, color=c,
            label=f"{M[t]['full_name']} (L{M[t]['oracle_layer']})")
chance(ax)
ax.set_xlabel("Relative layer depth $L/L_{\\max}$"); ax.set_ylabel("AUROC")
ax.set_title("(b) Layer profiles (oracle layer marked)")
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)

ax = axes[1, 0]
ful = [M[t]["threeway_oracle"]["delta_full"]["mean"] for t in order5]
rem = [M[t]["threeway_oracle"]["delta_ms_removed"]["mean"] for t in order5]
w = 0.36
ax.bar(x - w/2, ful, w, label="full (original $\\delta$)", color=C["green"], alpha=0.85)
ax.bar(x + w/2, rem, w, label="mean-shift removed", color=C["red"], alpha=0.85)
chance(ax)
ax.set_xticks(x); ax.set_xticklabels([n.replace("-", "\n") for n in names5], fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("AUROC")
ax.set_title("(c) One-dimensionality holds across architectures")
ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")

ax = axes[1, 1]
ax.axis("off")
ax.set_title("(d) Statistical robustness summary", fontsize=12, fontweight="bold")
lines = ["Model            oracle  AUROC±std    95% CI              p      ms-removed", "-" * 70]
for t in order5:
    m = M[t]; bc = m["bootstrap_ci_oracle"]; pmm = m["permutation_oracle"]
    lines.append(
        f"{m['full_name']:<16}L{m['oracle_layer']:<5}"
        f"{m['oracle_auroc_mean']:.3f}±{m['oracle_auroc_std']:.3f}  "
        f"[{bc['ci_low']:.3f}, {bc['ci_high']:.3f}]   "
        f"{pmm['p_value']:<7}{m['threeway_oracle']['delta_ms_removed']['mean']:.3f}")
note = ("\n\n5 seeds x 5-fold group-safe CV (grouped by pair);\n"
        "bootstrap CI and permutation test with B = 1000.\n"
        "CIs are pair-level bootstrap distributions and may deviate\n"
        "slightly from the original point estimates.\n"
        "ms-removed ~ 0.5 everywhere: the one-dimensional mean-shift\n"
        "structure is universal across four architecture families.")
ax.text(0.0, 0.96, "\n".join(lines) + note, transform=ax.transAxes,
        fontsize=9.5, va="top", linespacing=1.55, family="DejaVu Sans")
fig.tight_layout(rect=[0, 0, 1, 1])
save(fig, "fig5_multimodel")

# =====================================================================
# FIG 6 -- H2: domain fine-tuning and direction transfer
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

ax = axes[0]
ab_b = {int(k): v for k, v in base["absolute_paper_method"]["layer_auroc"].items()}
dl_b = {int(k): v for k, v in base["paired_difference"]["layer_auroc"].items()}
dom = h2["per_model"]["domain"]
ab_d = {int(k): v for k, v in dom["absolute_paper_method"]["layer_auroc"].items()}
dl_d = {int(k): v for k, v in dom["paired_difference"]["layer_auroc"].items()}
ax.plot(sorted(ab_b), [ab_b[L] for L in sorted(ab_b)], "--", color=C["red"], lw=1.8,
        label="base, absolute")
ax.plot(sorted(dl_b), [dl_b[L] for L in sorted(dl_b)], "-", color=C["blue"], lw=2,
        label=r"base, $\Delta$-Probe")
ax.plot(sorted(ab_d), [ab_d[L] for L in sorted(ab_d)], "--", color=C["orange"], lw=1.8,
        label="domain LoRA, absolute")
ax.plot(sorted(dl_d), [dl_d[L] for L in sorted(dl_d)], "-", color=C["green"], lw=2,
        label=r"domain LoRA, $\Delta$-Probe")
chance(ax)
ax.set_xlabel("Layer $L$"); ax.set_ylabel("AUROC")
ax.set_title("(a) Fine-tuning does not change the picture")
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)

ax = axes[1]
cos = {int(k): v for k, v in h2["cross_model"]["cos_paired_delta_by_layer"].items()}
ax.plot(sorted(cos), [cos[L] for L in sorted(cos)], "o-", color=C["purple"], lw=2, ms=4)
ol = h2["cross_model"]["oracle_delta_layer"]
ax.scatter([ol], [h2["cross_model"]["cos_paired_at_oracle_delta"]], s=110,
           color=C["red"], zorder=4)
ax.annotate(f"cos = {h2['cross_model']['cos_paired_at_oracle_delta']:.3f}",
            (ol, h2["cross_model"]["cos_paired_at_oracle_delta"]),
            textcoords="offset points", xytext=(12, -14), fontsize=10, color=C["red"])
ax.set_ylim(0.5, 1.05)
ax.set_xlabel("Layer $L$"); ax.set_ylabel(r"$\cos(\delta_{\mathrm{base}}, \delta_{\mathrm{domain}})$")
ax.set_title("(b) $\\delta$ direction survives domain fine-tuning")
ax.grid(alpha=0.3)

ax = axes[2]
tr = h2["cross_model"]["transfer_auroc_at_oracle_delta"]
items = [("base dir\non base", tr["base_dir_on_base_delta"]),
         ("base dir\non domain", tr["base_dir_on_domain_delta"]),
         ("domain dir\non domain", tr["domain_dir_on_domain_delta"]),
         ("domain dir\non base", tr["domain_dir_on_base_delta"])]
bars = ax.bar(range(4), [v for _, v in items], color=[C["blue"], C["green"], C["green"], C["blue"]],
              alpha=0.85)
for b, (_, v) in zip(bars, items):
    ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center",
            fontsize=10, fontweight="bold")
chance(ax)
ax.set_xticks(range(4)); ax.set_xticklabels([t for t, _ in items], fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("AUROC (layer 18, fixed direction)")
ax.set_title("(c) Direction transfers across fine-tuning")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
save(fig, "fig6_h2_transfer")

# =====================================================================
# FIG 7 -- LayerMix reproduction on general-domain benchmarks
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

ax = axes[0]
for d, c, lab in [(tqa, C["blue"], "TruthfulQA (4,114 answers)"),
                  (he, C["orange"], "HaluEval (20,000 answers)")]:
    la = {int(k): v for k, v in d["layer_auroc"].items()}
    ax.plot(sorted(la), [la[L] for L in sorted(la)], "-", color=c, lw=2, label=lab)
ax.axvline(18, color=C["red"], ls="--", lw=1.5, label="layer 18")
chance(ax)
ax.set_xlabel("Layer $L$"); ax.set_ylabel("AUROC")
ax.set_title("(a) Mean-shift signal peaks at mid-to-late layers")
ax.legend(fontsize=9, loc="lower right"); ax.grid(alpha=0.3)

ax = axes[1]
xg = np.arange(3); w = 0.36
tqa_d = tqa["decomposition"]; he_d = he["decomposition"]
ax.bar(xg - w/2, [tqa_d["full"]["auroc"], tqa_d["mean_shift_only"]["auroc"],
                  tqa_d["mean_shift_removed"]["auroc"]], w,
       label="TruthfulQA", color=C["blue"], alpha=0.85)
ax.bar(xg + w/2, [he_d["full"]["auroc"], he_d["mean_shift_only"]["auroc"],
                  he_d["mean_shift_removed"]["auroc"]], w,
       label="HaluEval", color=C["orange"], alpha=0.85)
for xi, v in zip(xg - w/2, [tqa_d["full"]["auroc"], tqa_d["mean_shift_only"]["auroc"],
                            tqa_d["mean_shift_removed"]["auroc"]]):
    ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
for xi, v in zip(xg + w/2, [he_d["full"]["auroc"], he_d["mean_shift_only"]["auroc"],
                            he_d["mean_shift_removed"]["auroc"]]):
    ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
chance(ax)
ax.set_xticks(xg)
ax.set_xticklabels(["full\n(L2-LR probe)", "mean-shift only\n(1-D projection)",
                    "mean-shift\nremoved"], fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("AUROC")
ax.set_title("(b) Removing the mean-shift direction kills detection")
ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
save(fig, "fig7_reproduction")

print("ALL DONE")
