# -----------------------------------------------------------------------------
# Phase 1: survey of small BASE models. How well does each one already know
# English, Urdu and Roman Urdu? Used to pick twin bases (little Urdu) and comparison bases (Urdu).  No training, no generation: we only read text and measure.
#
# Two measurements per model per language:
#   tok/word  how many tokens the tokenizer needs per word (lower = cheaper, longer context,
#             and usually a sign the language was well represented in pretraining)
#   BPB       bits per byte on held-out text: the model's loss converted so that models with
#             different tokenizers are comparable (lower = the model knows the language better)
#
# Same content in every language, so the comparison is fair:
#   English vs Urdu    -> math500_urdu_final (each problem is given in English and in Urdu)
#   Urdu vs Roman Urdu -> Roman-Urdu-Parl test split (the same sentence in both scripts)
#
# Usage (from the project root):
#   python scripts/eval/survey_base_models.py
#   python scripts/eval/survey_base_models.py --n 100 --models gpt2 HuggingFaceTB/SmolLM2-135M
# Gemma is gated: accept its license on its Hugging Face page first (and `hf auth login`).
# -----------------------------------------------------------------------------
import argparse, gc, math, os, re, time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Candidate base models, grouped by what their makers say about Urdu.
# The survey MEASURES Urdu knowledge; the groups are only what the documentation claims.
CANDIDATES = {
    # English-centric: twin candidates if they really know little Urdu
    "gpt2": "english",
    "gpt2-medium": "english",
    "facebook/opt-125m": "english",
    "facebook/opt-350m": "english",
    "EleutherAI/pythia-160m": "english",
    "EleutherAI/pythia-410m": "english",
    "HuggingFaceTB/SmolLM2-135M": "english",
    "HuggingFaceTB/SmolLM2-360M": "english",
    # multilingual, Urdu not in the documented language list
    "ibm-granite/granite-4.0-350m-base": "multi, no Urdu listed",
    "LiquidAI/LFM2.5-350M-Base": "multi, no Urdu listed",
    # Urdu documented in pretraining
    "bigscience/bloom-560m": "Urdu listed",
    "facebook/xglm-564M": "Urdu listed",
    "google/gemma-3-270m": "Urdu listed",
    "Qwen/Qwen2.5-0.5B": "Urdu listed",
    "Qwen/Qwen3-0.6B-Base": "Urdu listed",
}
# Need trust_remote_code + extra packages (flash-linear-attention, a specific transformers range);
# run separately with --models ... --trust_remote_code in their own environment if you want them.
OPTIONAL_REMOTE_CODE = {
    "allenai/olmicro-275m-base": "english",
    "allenai/olmicro-450m-base": "english",
}
DEFAULT_MODELS = list(CANDIDATES)

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
p.add_argument("--n", type=int, default=300, help="texts per language")
p.add_argument("--max_len", type=int, default=512)
p.add_argument("--math_file", default=None, help="local copy of math500_urdu_final (csv/json/parquet), for offline use")
p.add_argument("--roman_file", default=None, help="local copy of the Roman-Urdu-Parl test csv, for offline use")
p.add_argument("--out", default="results/survey/survey_base_models.csv")
p.add_argument("--trust_remote_code", action="store_true", help="needed for some models (e.g. Olmicro)")
args = p.parse_args()

def is_text(series):
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)

ARABIC = re.compile(r"[؀-ۿ]")
def arabic_share(s):
    s = str(s)
    return len(ARABIC.findall(s)) / max(1, len(s))

def read_any(path):
    if path.endswith(".csv"): return pd.read_csv(path)
    if path.endswith(".parquet"): return pd.read_parquet(path)
    return pd.read_json(path, lines=path.endswith(".jsonl"))

# ---------------- data ----------------
def load_english_urdu():
    if args.math_file:
        df = read_any(args.math_file)
    else:
        from datasets import load_dataset
        df = load_dataset("large-traversaal/math500_urdu_final", split="test").to_pandas()
    cols = list(df.columns)
    ur = "urdu_problem" if "urdu_problem" in cols else max(cols, key=lambda c: df[c].astype(str).map(arabic_share).mean())
    en_candidates = [c for c in ["problem", "english_problem", "question"] if c in cols]
    en = en_candidates[0] if en_candidates else None
    if en is None:  # fall back to the text column with the least Arabic script that isn't a solution/answer
        text_cols = [c for c in cols if is_text(df[c]) and "solution" not in c and "answer" not in c and c != ur]
        en = min(text_cols, key=lambda c: df[c].astype(str).map(arabic_share).mean())
    df = df[[en, ur]].dropna().head(args.n)
    print(f"math500_urdu: English column '{en}', Urdu column '{ur}', {len(df)} pairs")
    return df[en].astype(str).tolist(), df[ur].astype(str).tolist()

def load_urdu_roman():
    if args.roman_file:
        df = read_any(args.roman_file)
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("Mavkif/Roman-Urdu-Parl-split", "small_test_set.csv", repo_type="dataset")
        df = pd.read_csv(path)
    text_cols = [c for c in df.columns if is_text(df[c])]
    shares = {c: df[c].astype(str).head(200).map(arabic_share).mean() for c in text_cols}
    ur = max(shares, key=shares.get)
    ro = min(shares, key=shares.get)
    df = df[[ur, ro]].dropna()
    df = df[df[ur].astype(str).str.split().str.len() >= 5]   # skip very short sentences
    df = df.sample(n=min(args.n, len(df)), random_state=0)
    print(f"Roman-Urdu-Parl: Urdu column '{ur}', Roman column '{ro}', {len(df)} pairs")
    return df[ur].astype(str).tolist(), df[ro].astype(str).tolist()

en_math, ur_math = load_english_urdu()
ur_sent, ro_sent = load_urdu_roman()
SETS = {
    "English (math)": en_math,
    "Urdu (math)": ur_math,
    "Urdu (sentences)": ur_sent,
    "Roman Urdu (sentences)": ro_sent,
}

# ---------------- measurement ----------------
dev = "cuda" if torch.cuda.is_available() else "cpu"

@torch.no_grad()
def measure(model, tok, texts):
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    n_tok = n_words = n_bytes = 0
    nll = 0.0
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"][: args.max_len]
        kept = tok.decode(ids)                       # the text actually scored, after truncation
        n_tok += len(ids); n_words += len(kept.split()); n_bytes += len(kept.encode("utf-8"))
        x = torch.tensor([[start] + ids], device=dev)  # every model predicts every text token from the same kind of start
        logits = model(x).logits[0, :-1].float()
        nll += torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum").item()
    return {"tok/word": n_tok / max(1, n_words), "BPB": nll / (math.log(2) * max(1, n_bytes))}

rows = []
for name in args.models:
    print(f"\n=== {name}")
    t0 = time.time()
    try:
        rc = {"trust_remote_code": True} if args.trust_remote_code else {}
        tok = AutoTokenizer.from_pretrained(name, **rc)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, **rc).to(dev).eval()
    except Exception as e:
        print(f"  skipped: could not load ({type(e).__name__}: {str(e)[:200]})")
        continue
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    group = CANDIDATES.get(name) or OPTIONAL_REMOTE_CODE.get(name) or "other"
    row = {"model": name, "documented": group, "params (M)": round(n_params)}
    for label, texts in SETS.items():
        try:
            m = measure(model, tok, texts)
            row[f"{label} tok/word"] = round(m["tok/word"], 2)
            row[f"{label} BPB"] = round(m["BPB"], 3)
            print(f"  {label:<24} tok/word {m['tok/word']:.2f}   BPB {m['BPB']:.3f}")
        except Exception as e:
            print(f"  {label}: failed ({type(e).__name__}: {str(e)[:200]})")
    if "English (math) BPB" in row and "Urdu (math) BPB" in row:
        # same problems in both languages: how much harder is Urdu than English for this model?
        row["Urdu/English BPB ratio"] = round(row["Urdu (math) BPB"] / row["English (math) BPB"], 2)
    print(f"  done in {time.time() - t0:.0f}s")
    rows.append(row)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)   # save after every model, so a crash loses nothing
    del model; gc.collect()
    if dev == "cuda": torch.cuda.empty_cache()

# ---------------- summary ----------------
if rows:
    df = pd.DataFrame(rows)
    if "Urdu/English BPB ratio" in df: df = df.sort_values("Urdu/English BPB ratio", ascending=False)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    bpb = df[["model", "documented", "params (M)"] + [c for c in df.columns if c.endswith("BPB") or c.endswith("ratio")]]
    tpw = df[["model"] + [c for c in df.columns if c.endswith("tok/word")]]
    print("\n\nBits per byte (lower = knows the language better). Sorted by Urdu/English ratio:")
    print("high ratio = Urdu much harder than English = little Urdu knowledge (twin candidates at the top)")
    print(bpb.to_string(index=False))
    print("\nTokens per word (lower = more efficient tokenizer):")
    print(tpw.to_string(index=False))
    print(f"\nsaved {args.out}")