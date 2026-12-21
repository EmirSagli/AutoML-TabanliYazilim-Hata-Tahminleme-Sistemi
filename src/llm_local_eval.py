"""
Acik Kaynak (Yerel) LLM ile Hata Tahmini — Kaggle / GPU Uzerinde Calisir.

`src/llm_defect_eval.py` ile ayni istemi (prompt) ve ayni degerlendirmeyi
kullanir; tek fark LLM'in API yerine GPU'da yerel calismasidir. Acik agirlikli
(open-weight) model kullanildigi icin deney birebir tekrar uretilebilir ve API
anahtari gerektirmez.

Varsayilan model: Qwen/Qwen2.5-Coder-7B-Instruct (Apache 2.0, koda ozel).

Kaggle'da (GPU T4 x2, Internet acik):
    !git clone --depth 1 https://github.com/EmirSagli/AutoML-TabanliYazilim-Hata-Tahminleme-Sistemi repo
    %cd repo
    !python src/llm_local_eval.py

Cikti: results/llm/predictions_local_<model>.jsonl (+ llm_defect_eval.py ile ayni
karsilastirma tablosu ve 15_llm_vs_automl.png grafigi).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.llm_defect_eval import OUT_DIR, PROMPT, SAMPLE, evaluate, parse_risk, plot  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for l in SAMPLE.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    short = args.model.split("/")[-1].lower()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = OUT_DIR / f"predictions_local_{short}.jsonl"
    done = set()
    if pred_path.exists():
        done = {json.loads(l)["id"] for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"[i] Model: {args.model} | {len(done)} hazir, {len(todo)} kaldi | GPU: {torch.cuda.device_count()}")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="auto")
    model.eval()

    start = time.time()
    for b in range(0, len(todo), args.batch_size):
        batch = todo[b: b + args.batch_size]
        texts = [tok.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(project=r["project"], file=r["file"], code=r["code"])}],
            tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=3072).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        with open(pred_path, "a", encoding="utf-8") as f:
            for r, text in zip(batch, gen):
                cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                risk, reason = parse_risk(cleaned)
                f.write(json.dumps({"id": r["id"], "risk": risk, "reason": reason, "raw": text[:300]},
                                   ensure_ascii=False) + "\n")
        print(f"    {min(b + args.batch_size, len(todo))}/{len(todo)}  ({time.time() - start:.0f} sn)", flush=True)

    tag = f"local/{short}"
    res = evaluate(rows, pred_path, tag)
    print("\n" + res.to_string(index=False))
    print(f"\nLLM - AutoML ROC-AUC farki %95 guven araligi: {res.attrs['auc_diff_ci']}")
    print(f"Okunamayan cevap: {res.attrs['n_unparsed']}")
    res.to_csv(OUT_DIR / f"llm_comparison_local_{short}.csv", index=False)
    with open(OUT_DIR / f"llm_summary_local_{short}.json", "w", encoding="utf-8") as f:
        json.dump({"provider": "local", "model": args.model, "results": res.to_dict(orient="records"),
                   "auc_diff_ci_llm_minus_automl": res.attrs["auc_diff_ci"],
                   "n_unparsed": res.attrs["n_unparsed"]}, f, ensure_ascii=False, indent=2)
    if len(rows) >= 100:
        plot(res, tag)


if __name__ == "__main__":
    main()
