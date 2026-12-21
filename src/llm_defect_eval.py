"""
LLM ile AutoML Karsilastirmasi: "Bu Python fonksiyonu hatali mi?"

`datasets/llm_sample.jsonl` icindeki fonksiyonlarin (Python veri setinin test
kumesinden tabakali ornek: 100 hatali + 300 hatasiz) kaynak kodunu bir LLM'e
verir, 0-100 arasi hata riski ister ve sonucu ayni fonksiyonlar uzerinde
AutoML (21 kod metrigi, FLAML) ve "sadece LOC" ile karsilastirir.

API anahtari ortam degiskeninden okunur, koda yazilmaz:
    Gemini (varsayilan, Google AI Studio'dan ucretsiz anahtar):  GEMINI_API_KEY
    Anthropic:                                                   ANTHROPIC_API_KEY
    OpenAI:                                                      OPENAI_API_KEY

Kullanim (Windows PowerShell):
    $env:GEMINI_API_KEY = "..."
    python src/llm_defect_eval.py                       # tahminleri al + degerlendir
    python src/llm_defect_eval.py --limit 20            # once 20 fonksiyonla dene
    python src/llm_defect_eval.py --evaluate-only       # sadece mevcut tahminleri degerlendir

Tahminler `results/llm/predictions_<provider>_<model>.jsonl` dosyasina her
cagridan sonra eklenir; yarida kalirsa ayni komut kaldigi yerden devam eder.

Gecerlilik uyarisi (makalede belirtilmeli): Ornek projeler populer acik kaynak
projelerdir; LLM egitim verisinde bu projelerin sonraki surumlerini ve hata
duzeltmelerini gormus olabilir (veri kirlenmesi / data contamination).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE = ROOT_DIR / "datasets" / "llm_sample.jsonl"
OUT_DIR = ROOT_DIR / "results" / "llm"
FIGURES_DIR = ROOT_DIR / "results" / "figures"

DEFAULT_MODELS = {
    "gemini": "gemini-flash-latest",
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
}

PROMPT = """You are an experienced Python code reviewer doing software defect prediction.

Below is a function from the open-source project "{project}" (file: {file}), \
as it existed at a past snapshot. Estimate the probability (0-100) that this \
function contains a bug that will later need a bug-fix commit.

Judge only from the code: logic errors, unhandled edge cases, error handling, \
complexity, fragile assumptions. Most functions (around 90%) are NOT buggy, so \
use low scores unless you see concrete risk.

Respond with JSON only: {{"risk": <integer 0-100>, "reason": "<one short sentence>"}}

```python
{code}
```"""


def http_post(url: str, headers: dict, payload: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_llm(provider: str, model: str, prompt: str) -> str:
    if provider == "gemini":
        key = os.environ["GEMINI_API_KEY"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        data = http_post(url, {"x-goog-api-key": key}, {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        })
        return data["candidates"][0]["content"]["parts"][0]["text"]
    if provider == "anthropic":
        key = os.environ["ANTHROPIC_API_KEY"]
        data = http_post("https://api.anthropic.com/v1/messages",
                         {"x-api-key": key, "anthropic-version": "2023-06-01"},
                         {"model": model, "max_tokens": 200, "temperature": 0,
                          "messages": [{"role": "user", "content": prompt}]})
        return "".join(b.get("text", "") for b in data["content"])
    if provider == "openai":
        key = os.environ["OPENAI_API_KEY"]
        data = http_post("https://api.openai.com/v1/chat/completions",
                         {"Authorization": f"Bearer {key}"},
                         {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
                          "messages": [{"role": "user", "content": prompt}]})
        return data["choices"][0]["message"]["content"]
    raise ValueError(f"Bilinmeyen saglayici: {provider}")


def parse_risk(text: str) -> tuple[float | None, str]:
    try:
        obj = json.loads(text)
        return float(obj["risk"]), str(obj.get("reason", ""))[:300]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        m = re.search(r'"?risk"?\s*[:=]\s*(\d+(?:\.\d+)?)', text)
        return (float(m.group(1)), "") if m else (None, text[:200])


def collect_predictions(rows: list[dict], provider: str, model: str, out_path: Path, sleep: float) -> None:
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"[i] {len(done)} hazir, {len(todo)} fonksiyon kaldi ({provider}/{model})")

    for n, r in enumerate(todo, start=1):
        prompt = PROMPT.format(project=r["project"], file=r["file"], code=r["code"])
        for attempt in range(6):
            try:
                text = call_llm(provider, model, prompt)
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="ignore")[:300]
                if exc.code in (429, 500, 503) and attempt < 5:
                    wait = 10 * (attempt + 1)
                    print(f"    HTTP {exc.code}, {wait} sn bekleniyor...")
                    time.sleep(wait)
                    continue
                raise SystemExit(f"[!] API hatasi HTTP {exc.code}: {body}")
            except urllib.error.URLError as exc:
                if attempt < 5:
                    time.sleep(5)
                    continue
                raise SystemExit(f"[!] Baglanti hatasi: {exc}")
        risk, reason = parse_risk(text)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], "risk": risk, "reason": reason, "raw": text[:500]},
                               ensure_ascii=False) + "\n")
        if n % 10 == 0 or n == len(todo):
            print(f"    {n}/{len(todo)} tamamlandi")
        time.sleep(sleep)


def evaluate(rows: list[dict], pred_path: Path, tag: str) -> pd.DataFrame:
    preds = {}
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            preds[p["id"]] = p["risk"]
    df = pd.DataFrame(rows)
    df["llm_risk"] = df["id"].map(preds)
    df = df.dropna(subset=["llm_risk"])
    y = df["label"].to_numpy()

    # Ensemble: iki skorun sira (rank) ortalamasi -> olcek farki onemsiz
    ens = (df["automl_prob"].rank(pct=True) + df["llm_risk"].rank(pct=True)) / 2
    scores = {
        "Sadece LOC (modelsiz)": df["loc"],
        "AutoML (FLAML, 21 kod metrigi)": df["automl_prob"],
        f"LLM ({tag})": df["llm_risk"],
        f"Ensemble (AutoML + LLM)": ens,
    }
    rows_out = []
    for name, s in scores.items():
        rows_out.append({
            "Yontem": name,
            "N": int(len(df)),
            "Hatali": int(y.sum()),
            "ROC-AUC": round(float(roc_auc_score(y, s)), 4),
            "PR-AUC": round(float(average_precision_score(y, s)), 4),
        })
    res = pd.DataFrame(rows_out)
    # Bootstrap %95 guven araligi (LLM - AutoML ROC-AUC farki)
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(df), len(df))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], df["llm_risk"].to_numpy()[i])
                     - roc_auc_score(y[i], df["automl_prob"].to_numpy()[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    res.attrs["auc_diff_ci"] = (round(float(lo), 4), round(float(hi), 4))
    res.attrs["n_unparsed"] = int(sum(v is None for v in preds.values()))
    return res


def plot(res: pd.DataFrame, tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(res))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - 0.18, res["ROC-AUC"], 0.36, label="ROC-AUC", color="#3b6fb6")
    b2 = ax.bar(x + 0.18, res["PR-AUC"], 0.36, label="PR-AUC", color="#e08a2c")
    ax.bar_label(b1, fmt="%.3f", fontsize=9)
    ax.bar_label(b2, fmt="%.3f", fontsize=9)
    ax.axhline(0.5, color="red", ls="--", lw=1)
    ax.set_xticks(x, [n.replace(" (", "\n(") for n in res["Yontem"]], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title(f"LLM vs AutoML: Ayni {int(res['N'].iloc[0])} Python Fonksiyonu ({tag})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "15_llm_vs_automl.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=list(DEFAULT_MODELS), default="gemini")
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Ilk N fonksiyonla sinirla (deneme icin)")
    parser.add_argument("--sleep", type=float, default=4.5, help="Cagrilar arasi bekleme (ucretsiz kota: ~15/dk)")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    model = args.model or DEFAULT_MODELS[args.provider]
    tag = f"{args.provider}/{model}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = OUT_DIR / f"predictions_{args.provider}_{model.replace('/', '_')}.jsonl"

    rows = [json.loads(l) for l in SAMPLE.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    if not args.evaluate_only:
        collect_predictions(rows, args.provider, model, pred_path, args.sleep)

    res = evaluate(rows, pred_path, tag)
    print("\n" + res.to_string(index=False))
    print(f"\nLLM - AutoML ROC-AUC farki %95 guven araligi: {res.attrs['auc_diff_ci']}")
    if res.attrs["n_unparsed"]:
        print(f"[!] {res.attrs['n_unparsed']} cevap okunamadi (degerlendirmeden cikarildi)")
    res.to_csv(OUT_DIR / f"llm_comparison_{args.provider}_{model.replace('/', '_')}.csv", index=False)
    with open(OUT_DIR / f"llm_summary_{args.provider}_{model.replace('/', '_')}.json", "w", encoding="utf-8") as f:
        json.dump({"provider": args.provider, "model": model, "results": res.to_dict(orient="records"),
                   "auc_diff_ci_llm_minus_automl": res.attrs["auc_diff_ci"],
                   "n_unparsed": res.attrs["n_unparsed"]}, f, ensure_ascii=False, indent=2)
    if len(rows) >= 100:
        plot(res, tag)
    print(f"[✓] Sonuclar {OUT_DIR} altina yazildi.")


if __name__ == "__main__":
    sys.exit(main())
