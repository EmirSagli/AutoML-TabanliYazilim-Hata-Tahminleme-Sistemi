"""
AutoML Quality Gate (CLI Kod Kalite Kapisi).

Verilen bir Python dosyasini veya klasorunu AST ile tarayarak her bir fonksiyonun
21 McCabe & Halstead metrigini cikarir, egitilmis AutoML modeliyle hata riskini
hesaplar ve esigi asan riskli fonksiyonlari raporlar.

Kullanim:
    python src/quality_gate.py src/ --max-risk 0.70
    python src/quality_gate.py app.py --max-risk 0.60 --fail-on-risk
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import textwrap
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.code_metrics import extract_kc1_metrics, generate_refactoring_advice


MODELS_DIR = ROOT_DIR / "models"


def extract_functions_from_file(py_path: Path) -> list[dict]:
    """Bir .py dosyasindaki tum fonksiyonlari (def / async def) kaynak koduyla cikarir."""
    source = py_path.read_text(encoding="utf-8", errors="ignore")
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    funcs = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = max(node.lineno - 1, 0)
            end = getattr(node, "end_lineno", start + 1)
            # Sinif metotlari girintili oldugu icin dedent edilmezse ast.parse hata verip atlaniyordu
            snippet = textwrap.dedent("\n".join(lines[start:end]))
            funcs.append({
                "file": str(py_path),
                "function": node.name,
                "line": node.lineno,
                "source": snippet,
            })
    return funcs


def scan_target(target_path: Path, max_risk: float | None = None) -> pd.DataFrame:
    """Python veri seti modeliyle dosya veya klasordeki fonksiyonlari tarar."""
    model_path = MODELS_DIR / "python_flaml_model.joblib"
    meta_path = MODELS_DIR / "python_model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            "Python kalite modeli bulunamadi. Once python src/train_python_defects.py calistirin."
        )
    model = joblib.load(model_path)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if max_risk is None:
        max_risk = float(meta["optimal_threshold"])
    if not 0.0 <= max_risk <= 1.0:
        raise ValueError("max_risk 0 ile 1 arasinda olmalidir.")
    feature_cols: list[str] = meta["feature_cols"]

    if target_path.is_file():
        py_files = [target_path] if target_path.suffix == ".py" else []
    else:
        py_files = [
            p for p in sorted(target_path.rglob("*.py"))
            if ".venv" not in p.parts and "__pycache__" not in p.parts
        ]

    records = []
    for py_file in py_files:
        for fn in extract_functions_from_file(py_file):
            try:
                metrics = extract_kc1_metrics(fn["source"])
            except Exception:
                continue
            row_df = pd.DataFrame([[metrics[c] for c in feature_cols]], columns=feature_cols)
            prob = float(model.predict_proba(row_df)[0, 1])
            grade, advice = generate_refactoring_advice(metrics, prob, max_risk)
            resolved_file = Path(fn["file"]).resolve()
            rel_file = str(resolved_file.relative_to(ROOT_DIR)) if ROOT_DIR in resolved_file.parents else fn["file"]
            records.append({
                "Dosya": rel_file,
                "Fonksiyon": fn["function"],
                "Satir": fn["line"],
                "LOC": int(metrics["loc"]),
                "v(g)": int(metrics["v(g)"]),
                "Hata_Riski": round(prob, 4),
                "Not": grade,
                "Durum": "UYARI" if prob >= max_risk else "OK",
                "Oneri": advice[0],
            })

    if not records:
        return pd.DataFrame(columns=["Dosya", "Fonksiyon", "Satir", "LOC", "v(g)", "Hata_Riski", "Not", "Durum", "Oneri"])
    return pd.DataFrame(records).sort_values("Hata_Riski", ascending=False).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoML Yazilim Hata Tahminleme - CLI Kalite Kapisi")
    parser.add_argument("target", nargs="?", default=str(ROOT_DIR / "src"), help="Taranacak .py dosyasi veya klasor (varsayilan: proje src/ klasoru)")
    parser.add_argument("--max-risk", type=float, default=None, help="Uyari esigi (varsayilan: Python modelinin dogrulama esigi)")
    parser.add_argument("--top", type=int, default=15, help="Gosterilecek en riskli fonksiyon sayisi")
    parser.add_argument("--fail-on-risk", action="store_true", help="Esigi asan fonksiyon varsa exit code 1 dondurur (CI icin)")
    args = parser.parse_args()

    target_path = Path(args.target)
    if not target_path.exists():
        print(f"Hata: Hedef bulunamadi: {target_path}")
        return 2

    try:
        df = scan_target(target_path, max_risk=args.max_risk)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Hata: {exc}")
        return 2
    effective_threshold = (
        args.max_risk
        if args.max_risk is not None
        else float(json.loads((MODELS_DIR / "python_model_metadata.json").read_text(encoding="utf-8"))["optimal_threshold"])
    )
    if df.empty:
        print("Taranacak Python fonksiyonu bulunamadi.")
        return 0

    risky = df[df["Durum"] == "UYARI"]
    print(f"\n=== AutoML QUALITY GATE RAPORU ({args.target}) ===")
    print(f"Toplam fonksiyon: {len(df)} | Esik: {effective_threshold:.4f} | Esigi asan: {len(risky)}\n")
    print(df[["Dosya", "Fonksiyon", "Satir", "LOC", "v(g)", "Hata_Riski", "Durum"]].head(args.top).to_string(index=False))

    if len(risky) > 0:
        print("\n[!] Esigi asan fonksiyonlar icin ilk refactoring onerileri:")
        for _, row in risky.head(5).iterrows():
            print(f"  - {row['Dosya']}:{row['Satir']} ({row['Fonksiyon']}, risk=%{row['Hata_Riski']*100:.1f}): {row['Oneri']}")
        if args.fail_on_risk:
            return 1
    else:
        print("\n[OK] Tum fonksiyonlar kalite kapisi esiginin altinda.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
