# PowerHallu

**Reliability Assessment of Large Language Models for Electric-Power Regulation Question Answering**

PowerHallu is a paired benchmark of 344 Chinese electric-power-regulation question items. Each item pairs a
correct answer with a hallucinated twin that differs in exactly one critical fact (numeric, terminology,
regulation, entity, or causal). The dataset supports the paired-difference hidden-state audit described in the
accompanying paper.

> **Repository.** https://github.com/wangyuanyuan-12/PowerHallu

## What is in this repository

| Directory | Content |
|---|---|
| `data/powerhallu_full344.jsonl` | Full benchmark, 344 paired items (688 answers) |
| `data/powerhallu_pilot50.jsonl` | 50-item pilot subset |
| `data/PowerHallu_pilot50_review.md` | Human review notes for the pilot subset |
| `code/` | Core probing, statistical-analysis, and figure scripts |
| `results/` | Result JSON files backing every number reported in the paper |

## Dataset format

Each line of `powerhallu_full344.jsonl` is one JSON object:

```json
{
  "id": "NUM-001",
  "type": "numeric",
  "type_zh": "数值/参数",
  "question": "变压器绝缘试验中，吸收比 K 的一般规定限值是多少？",
  "correct_answer": "吸收比 K=R60/R15，一般规定 K 不小于 1.3。",
  "hallucinated_answer": "吸收比 K=R60/R15，一般规定 K 不小于 1.03。",
  "source": "05",
  "source_fact": "K≮1.3",
  "mutation": "1.3→1.03",
  "label_correct": 0,
  "label_hallucinated": 1
}
```

| Field | Meaning |
|---|---|
| `id` | Unique item ID, prefixed by error category |
| `type` / `type_zh` | Error category (numeric / terminology / regulation / entity / causal) |
| `question` | The regulation question |
| `correct_answer` | Factually correct answer grounded in the source regulation |
| `hallucinated_answer` | Hallucinated twin, differing in exactly one critical fact |
| `source` | Source regulation identifier |
| `source_fact` | The critical fact being tested |
| `mutation` | The single-fact mutation applied |
| `label_correct` / `label_hallucinated` | Binary labels for the two answers |

### Category counts

| Category | Count |
|---|---|
| Numeric / parameter | 129 |
| Terminology | 59 |
| Regulation / procedure | 53 |
| Entity | 46 |
| Causal | 57 |
| **Total** | **344** |

MD5 of `powerhallu_full344.jsonl`: `c83aff5e4bada272fe608c3c9c969821`.

## Reproducing the paper

All experiments are leakage-free: a pair (correct + hallucinated answer) is always kept in the same fold via
`GroupKFold` grouped by pair id. Reported figures are seed-stable (5 seeds) with bootstrap confidence intervals.

1. Install dependencies: `pip install -r requirements.txt`.
2. Place the model checkpoints locally and update the model paths in the scripts (Qwen2.5-7B, Llama-3-8B,
   Mistral-7B, InternLM2-7B, DeepSeek-7B). Cached hidden states are not redistributed due to size; scripts
   regenerate them from the dataset.
3. Run `code/delta_probe.py` for the main paired-difference probe, `code/cross_model_probe_v2.py` for the
   five-model audit, and the `e1_*` / `e4_*` scripts for the nested-layer and length-audit analyses.
4. Result JSONs in `results/` reproduce the numbers in the paper; `code/plot_paper_figs.py` regenerates the
   figures.

### Headline results

- Absolute-state probing on PowerHallu: at most **AUROC 0.741** for any of the five models.
- Paired-difference probing (paired offline audit, Qwen2.5-7B): **AUROC 0.928**; **0.606–0.928** across models.
- Between-/within-question variance ratio: **10.98** on PowerHallu vs **2.09** on HaluEval.
- Direction reusability: cosine **0.872** after domain fine-tuning; no reliable cross-architecture transfer.

**Scope note.** The 0.928 figure is a *paired hallucination contrast* result under the offline audit setting.
It is not a single-answer hallucination detector. A single-answer variant (`code/qchp_eval.py`) gains only
0.002 over the absolute-state probe.


## License

Released under the MIT License (see `LICENSE`). The dataset is derived from publicly available Chinese
electric-power regulations; please refer to the source identifiers in each record.
