"""
LLM Karsilastirmasi Icin Ornek Fonksiyon Kaynak Kodlarini Disa Aktarir.

`src/train_python_defects.py` ile AYNI karma bolmenin (%80/%20, random_state=42)
test kumesinden tabakali bir ornek secer ve her fonksiyonun snapshot'taki
gercek kaynak kodunu `datasets/llm_sample.jsonl` dosyasina yazar. Boylece
LLM degerlendirmesi (`src/llm_defect_eval.py`) repolari klonlamadan, herhangi
bir bilgisayarda calistirilabilir.

Her satirda: id, proje, dosya, fonksiyon, kaynak kod, gercek etiket, ayni
fonksiyon icin Python FLAML modelinin (21 kod metrigi) olasiligi ve LOC.

Kullanim (repolar data/repos altinda klonlu olmalidir):
    python src/export_llm_sample.py --n-defective 100 --n-clean 300
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.mine_python_dataset import REPOS_DIR, collect_functions, git  # noqa: E402
from src.train_python_defects import CODE_COLS, PROCESS_COLS, RANDOM_STATE, TARGET_COL  # noqa: E402

DATASETS = ROOT_DIR / "datasets"
MODELS_DIR = ROOT_DIR / "models"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-defective", type=int, default=100)
    parser.add_argument("--n-clean", type=int, default=300)
    parser.add_argument("--max-lines", type=int, default=150, help="Bundan uzun fonksiyonlar kirpilir")
    args = parser.parse_args()

    df = pd.read_csv(DATASETS / "python_defects.csv")
    with open(DATASETS / "python_defects_summary.json", encoding="utf-8") as f:
        snap = {p["project"]: p["snapshot_commit"] for p in json.load(f)["projects"]}

    # train_python_defects.py ile birebir ayni bolme -> ornekler modelin hic gormedigi test kumesinden
    X, y = df[CODE_COLS + PROCESS_COLS], df[TARGET_COL]
    _, X_te, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    test = df.loc[X_te.index]
    sample = pd.concat([
        test[test[TARGET_COL] == 1].sample(args.n_defective, random_state=RANDOM_STATE),
        test[test[TARGET_COL] == 0].sample(args.n_clean, random_state=RANDOM_STATE),
    ]).sample(frac=1, random_state=RANDOM_STATE)  # karistir: LLM sira etkisi olmasin

    model = joblib.load(MODELS_DIR / "python_flaml_model.joblib")
    sample = sample.assign(automl_prob=model.predict_proba(sample[CODE_COLS])[:, 1])

    out_path = DATASETS / "llm_sample.jsonl"
    cache: dict[tuple[str, str], str] = {}
    written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for idx, row in sample.iterrows():
            repo = REPOS_DIR / row["project"].replace("/", "__")
            key = (row["project"], row["file"])
            if key not in cache:
                cache[key] = git(repo, "show", f"{snap[row['project']]}:{row['file']}")
            src = cache[key]
            fn = next((f for f in collect_functions(src) if f["qualname"] == row["function"]), None)
            if fn is None:
                continue
            lines = src.splitlines()[fn["start"] - 1: fn["end"]]
            truncated = len(lines) > args.max_lines
            code = textwrap.dedent("\n".join(lines[: args.max_lines]))
            out.write(json.dumps({
                "id": int(idx),
                "project": row["project"],
                "file": row["file"],
                "function": row["function"],
                "code": code + ("\n    # ... (kirpildi)" if truncated else ""),
                "label": int(row[TARGET_COL]),
                "automl_prob": round(float(row["automl_prob"]), 6),
                "loc": float(row["loc"]),
            }, ensure_ascii=False) + "\n")
            written += 1
    print(f"[✓] {written} fonksiyon yazildi -> {out_path}")


if __name__ == "__main__":
    main()
