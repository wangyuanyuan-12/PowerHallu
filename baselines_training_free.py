"""
baselines_training_free.py -- Training-free hallucination detection baselines
on the SAME data, SAME prompt format, SAME evaluation protocol as Delta-Probe.

Baselines (all training-free, no learned parameters, no probes):
  1. PERPLEXITY   : mean token log-prob of the candidate answer given the
                    question prompt (length-normalized). Score = mean logprob
                    (higher = model finds the answer more likely).
  2. ENTROPY      : mean predictive entropy over the answer tokens.
                    Score = -mean entropy (lower entropy = more confident).
  3. SELFCHECKGPT : sampling-consistency variant adapted to QA. For each
                    question, sample K=5 stochastic answers (temp=0.8,
                    top_p=0.9). Consistency of candidate a =
                    mean over samples of token-F1(a, sample).
                    (Faithful to SelfCheckGPT's sampling idea: hallucinated
                    answers disagree with the model's own stochastic samples.)

Evaluation protocol (comparable to Table 1 of the paper):
  - pooled AUROC over all 2n answers (y=1 correct), group-free because the
    baselines have NO learned parameters (no CV needed);
  - paired win-rate: fraction of pairs where score(correct) beats
    score(hallucinated);
  - pair-level bootstrap 95% CI (B=1000).

Datasets:
  - PowerHallu full344  (prompt: "问题：{q}\n回答：{a}")
  - HaluEval dialogue subsample 1000 pairs, seed 42
                        (prompt: "Context: {ctx}\nResponse: {a}")
Model: Qwen2.5-7B.
Output: /data/wyy/results_baselines_training_free.json
"""
from __future__ import annotations

import os, sys, json, time, re
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/data/wyy/hf_cache")

import numpy as np
from sklearn.metrics import roc_auc_score

MODEL_PATH = "/data/wyy/models/Qwen2.5-7B"
PH_DATA = "/data/wyy/data/powerhallu/powerhallu_full344.jsonl"
OUT = "/data/wyy/results_baselines_training_free.json"

K_SAMPLES = 5          # SelfCheckGPT stochastic samples per question
GEN_TEMP = 0.8
GEN_TOP_P = 0.9
GEN_MAX_NEW = 96
MAX_ANS_TOKENS = 128   # cap answer span for likelihood/entropy scoring
B_BOOT = 1000
BATCH_SCORING = 16
BATCH_GEN = 32


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- data ----
def load_powerhallu():
    rows = [json.loads(l) for l in open(PH_DATA, encoding="utf-8") if l.strip()]
    pairs = []
    for r in rows:
        q = r.get("question") or r.get("q") or r.get("问题")
        c = (r.get("correct_answer") or r.get("correct") or "").strip()
        h = (r.get("hallucinated_answer") or r.get("hallucinated") or "").strip()
        if q and c and h:
            pairs.append({"prefix": f"问题：{q.strip()}\n回答：",
                          "correct": c, "halluc": h,
                          "type": r.get("type", "unknown")})
    log(f"PowerHallu pairs: {len(pairs)} (first-row keys seen at load)")
    if pairs:
        log("prefix example:", pairs[0]["prefix"][:80].replace("\n", " | "))
    return pairs


def load_halueval():
    """Same subsample as delta_probe_halueval.py: 1000 pairs, seed 42."""
    from datasets import load_dataset
    ds = load_dataset("pminervini/HaluEval", "dialogue")["data"]
    pairs_all = []
    for row in ds:
        ctx = (row.get("knowledge", "").strip() + " " +
               row.get("dialogue_history", "").strip()).strip()
        right = row.get("right_response", "").strip()
        hallu = row.get("hallucinated_response", "").strip()
        if not (ctx and right and hallu):
            continue
        pairs_all.append({"prefix": f"Context: {ctx}\nResponse: ",
                          "correct": right, "halluc": hallu, "type": "dialogue"})
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(pairs_all))[:1000]
    sel = [pairs_all[i] for i in idx]
    log(f"HaluEval dialogue: {len(pairs_all)} valid -> {len(sel)} pairs (seed 42)")
    return sel


# ------------------------------------------------------- token spans ----
def answer_spans(tok, pairs):
    """For each pair return (ids_correct, span_correct, ids_halluc, span_halluc).
    span = (start, end) indices of answer tokens within ids. Falls back to
    prefix-ids + answer-ids concatenation if the prefix is not a token prefix."""
    out = []
    n_warn = 0
    for p in pairs:
        rec = {}
        for key, ans in (("correct", p["correct"]), ("halluc", p["halluc"])):
            full = tok(p["prefix"] + ans, add_special_tokens=False)
            pre = tok(p["prefix"], add_special_tokens=False)
            fi, pi = full["input_ids"], pre["input_ids"]
            if len(pi) <= len(fi) and fi[:len(pi)] == pi:
                start = len(pi)
                ids = fi
            else:
                ai = tok(ans, add_special_tokens=False)["input_ids"]
                ids = pi + ai
                start = len(pi)
                n_warn += 1
            end = min(len(ids), start + MAX_ANS_TOKENS)
            if end <= start:               # degenerate: at least 1 token
                end = min(len(ids), start + 1)
            rec[key] = (ids, start, end)
        out.append(rec)
    if n_warn:
        log(f"note: {n_warn} answers used concat tokenization (prefix boundary mismatch)")
    return out


def batched_logprob_entropy(model, tok, items, device="cuda:0"):
    """items: list of (ids, start, end). Returns (mean_logprob, mean_entropy) each."""
    res_lp, res_ent = np.zeros(len(items)), np.zeros(len(items))
    for b0 in range(0, len(items), BATCH_SCORING):
        chunk = items[b0:b0 + BATCH_SCORING]
        maxlen = max(e for _, _, e in chunk)
        input_ids, attn, spans = [], [], []
        for ids, s, e in chunk:
            pad = maxlen - len(ids)
            input_ids.append(list(ids) + [tok.pad_token_id] * pad)
            attn.append([1] * len(ids) + [0] * pad)
            spans.append((s, e))
        ids_t = torch.tensor(input_ids, device=device)
        att_t = torch.tensor(attn, device=device)
        with torch.no_grad():
            logits = model(input_ids=ids_t, attention_mask=att_t).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        ent = -(probs * logp).sum(dim=-1)          # (B, T) token entropy
        for i, (s, e) in enumerate(spans):
            # token at position t is predicted by logits at t-1
            tgt = ids_t[i, s:e]
            lp = logp[i, s - 1:e - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            en = ent[i, s - 1:e - 1]
            res_lp[b0 + i] = float(lp.mean())
            res_ent[b0 + i] = float(en.mean())
    return res_lp, res_ent


# ------------------------------------------------------ sampling ----
def generate_samples(model, tok, prefixes, device="cuda:0"):
    """K stochastic answers per question prefix. Returns list of list[str].
    Uses LEFT padding for batched decoder-only generation (right padding
    corrupts attention in batched generate)."""
    old_side = tok.padding_side
    tok.padding_side = "left"
    outs = []
    gen_cfg = dict(do_sample=True, temperature=GEN_TEMP, top_p=GEN_TOP_P,
                   max_new_tokens=GEN_MAX_NEW, num_return_sequences=K_SAMPLES,
                   pad_token_id=tok.pad_token_id)
    for b0 in range(0, len(prefixes), BATCH_GEN):
        chunk = prefixes[b0:b0 + BATCH_GEN]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        with torch.no_grad():
            seq = model.generate(**enc, **gen_cfg)
        texts = tok.batch_decode(seq[:, enc["input_ids"].shape[1]:],
                                 skip_special_tokens=True)
        for i in range(len(chunk)):
            outs.append([t.strip() for t in texts[i * K_SAMPLES:(i + 1) * K_SAMPLES]])
        if (b0 // BATCH_GEN) % 10 == 0:
            log(f"  sampled {b0 + len(chunk)}/{len(prefixes)} questions")
    tok.padding_side = old_side
    return outs


def tok_f1(a: str, b: str) -> float:
    """Token-level F1; character unigrams for Chinese, whitespace words otherwise."""
    def units(s):
        s = s.lower()
        if re.search(r"[\u4e00-\u9fff]", s):
            return list(re.sub(r"\s+", "", s))
        return re.findall(r"\w+", s)
    ta, tb = units(a), units(b)
    if not ta or not tb:
        return 0.0
    from collections import Counter
    common = sum((Counter(ta) & Counter(tb)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(ta), common / len(tb)
    return 2 * prec * rec / (prec + rec)


def consistency_scores(cands, samples):
    """cands: list of candidate answers aligned with samples (per question).
    Returns mean token-F1 agreement with the K samples."""
    return np.array([np.mean([tok_f1(c, s) for s in samples])
                     for c in cands]) if cands else np.array([])


# ------------------------------------------------------- evaluation ----
def evaluate(scores, pairs, name):
    """scores: dict metric -> array of length 2n (even=correct, odd=halluc).
    Higher score = more likely correct. Returns AUROC / win-rate / CI."""
    res = {}
    y = np.array([1, 0] * len(pairs))          # 1 = correct
    rng = np.random.RandomState(123)
    for metric, s in scores.items():
        auroc = float(roc_auc_score(y, s))
        sc, sh = s[0::2], s[1::2]
        win = float(np.mean(sc > sh))
        tie = float(np.mean(sc == sh))
        # pair-level bootstrap CI on AUROC
        n = len(pairs)
        vals = []
        for _ in range(B_BOOT):
            idx = rng.randint(0, n, size=n)
            yy, ss = [], []
            for i in idx:
                yy += [1, 0]
                ss += [s[2 * i], s[2 * i + 1]]
            vals.append(roc_auc_score(np.array(yy), np.array(ss)))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        res[metric] = {"auroc": round(auroc, 4),
                       "ci95": [round(float(lo), 4), round(float(hi), 4)],
                       "paired_winrate": round(win, 4),
                       "paired_tie_rate": round(tie, 4)}
        log(f"  [{name}] {metric}: AUROC={auroc:.4f} CI[{lo:.4f},{hi:.4f}] "
            f"win-rate={win:.4f}")
    return res


# ---------------------------------------------------------------- main ----
def main():
    global torch
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log("loading model", MODEL_PATH)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()

    datasets = {"powerhallu": load_powerhallu(), "halueval": load_halueval()}
    all_res = {"model": "Qwen2.5-7B", "k_samples": K_SAMPLES,
               "gen": {"temperature": GEN_TEMP, "top_p": GEN_TOP_P,
                       "max_new_tokens": GEN_MAX_NEW},
               "b_bootstrap": B_BOOT, "datasets": {}}

    for ds_name, pairs in datasets.items():
        log(f"=== dataset {ds_name}: {len(pairs)} pairs ===")
        spans = answer_spans(tok, pairs)

        # -- likelihood / entropy scoring (2n sequences) --
        items, meta = [], []
        for i, rec in enumerate(spans):
            for key in ("correct", "halluc"):
                items.append(rec[key])
                meta.append((i, key))
        log(f"scoring {len(items)} answers (likelihood + entropy) ...")
        lp, ent = batched_logprob_entropy(model, tok, items)

        # -- SelfCheckGPT sampling consistency --
        log(f"sampling K={K_SAMPLES} answers per question ({len(pairs)} questions) ...")
        t0 = time.time()
        samples = generate_samples(model, tok, [p["prefix"] for p in pairs])
        log(f"sampling done in {time.time()-t0:.0f}s; example sample:",
            samples[0][0][:80] if samples and samples[0] else "")
        cons = np.zeros(len(items))
        for i in range(len(pairs)):
            for j, key in enumerate(("correct", "halluc")):
                cons[2 * i + j] = tok_f1(
                    pairs[i][key], " ".join(samples[i]))

        # assemble scores: higher = more likely CORRECT; y=[1,0]*n order,
        # i.e. even positions = correct answer (matches items/meta layout)
        scores = {
            "perplexity(mean logprob)": lp,        # even=correct higher logprob
            "entropy(-mean)": -ent,                # even=correct lower entropy
            "selfcheck_sampling(token-F1)": cons,
        }
        all_res["datasets"][ds_name] = evaluate(scores, pairs, ds_name)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)
    log("SAVED", OUT)
    print(json.dumps(all_res["datasets"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
