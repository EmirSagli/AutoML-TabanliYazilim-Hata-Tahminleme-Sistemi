"""
Gercek Acik Kaynak Python Projelerinden Fonksiyon Bazli Hata Veri Seti Uretici.

NASA KC1 gibi hazir (C/C++) veri setleri yerine, GitHub'daki gercek Python
projelerinin commit gecmisinden KC1 ile ayni 21 metrige sahip, etiketli bir
hata veri seti uretir. Boylece `app.py` icindeki canli AST analizi, Python
kodunda egitilmis bir modelle yapilabilir.

Yontem (surum/snapshot tabanli etiketleme, SZZ benzeri):
  1. Her repo icin bir SNAPSHOT tarihi secilir (varsayilan 2021-01-01).
     O andaki tum kaynak (test olmayan) fonksiyonlar cikarilir ve 21 metrigi
     `src/code_metrics.py` ile hesaplanir.
  2. Snapshot'tan sonraki GOZLEM PENCERESI (varsayilan 4 yil) icindeki
     hata duzeltme (bug-fix) commit'leri, commit mesajindaki anahtar
     kelimelerle bulunur.
  3. Her bug-fix commit'inin degistirdigi/sildigi satirlar, commit'in
     ebeveyn surumundeki AST ile fonksiyonlara eslenir.
  4. Snapshot ONCESI gecmis pencerede (varsayilan 2 yil) her fonksiyonun kac
     commit aldigi, kac bug-fix aldigi ve kac farkli gelistiricinin dokundugu
     hesaplanir (surec metrikleri: prior_changes, prior_fixes, prior_authors,
     file_prior_changes). Bunlar sadece gecmise bakar; etikete sizinti yoktur.
  5. Snapshot'ta var olan ve pencere icinde en az bir bug-fix ile degistirilen
     fonksiyon `defects=1` olarak etiketlenir (PROMISE/NASA'daki "surum sonrasi
     hata" mantigi). `bug_count` kac farkli fix commit'inin dokundugunu verir.

Kullanim:
    python src/mine_python_dataset.py                 # varsayilan repo listesi
    python src/mine_python_dataset.py --repos psf/requests pallets/flask
    # Zaman tabanli deney icin iki ayri snapshot (2 yillik etiket pencereleri):
    python src/mine_python_dataset.py --snapshot 2019-01-01 --window-years 2 --out-name python_defects_2019
    python src/mine_python_dataset.py --snapshot 2021-01-01 --window-years 2 --out-name python_defects_2021
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import textwrap
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.code_metrics import extract_kc1_metrics  # noqa: E402

warnings.filterwarnings("ignore", category=SyntaxWarning)  # eski kodlardaki gecersiz kacis dizileri

REPOS_DIR = ROOT_DIR / "data" / "repos"
OUT_DIR = ROOT_DIR / "datasets"

DEFAULT_REPOS = [
    "psf/requests",
    "pallets/flask",
    "pallets/click",
    "pallets/jinja",
    "pallets/werkzeug",
    "encode/httpx",
    "psf/black",
    "Textualize/rich",
    "pytest-dev/pytest",
    "pypa/pip",
    "scrapy/scrapy",
    "aio-libs/aiohttp",
    "tornadoweb/tornado",
    "marshmallow-code/marshmallow",
    "python-attrs/attrs",
    "sqlalchemy/sqlalchemy",
]

# Hata duzeltme commit'i anahtar kelimeleri (literaturdeki SZZ heuristikleri)
FIX_PATTERN = re.compile(
    r"\b(fix(e[sd]|ing)?|bug(s|fix)?|crash(es)?|regression|incorrect(ly)?|"
    r"wrong|broken|defect|fault|error handling|resolve[sd]? #\d+|close[sd]? #\d+)\b",
    re.IGNORECASE,
)
# Hata olmayan "fix" commit'lerini ele (yazim, dokuman, CI, stil vb.)
NON_FIX_PATTERN = re.compile(
    r"\b(typo|typos|docs?|documentation|readme|changelog|ci|lint|flake8|mypy|"
    r"pre-commit|format(ting)?|style|whitespace|spelling|test(s)? only|bump|release|"
    r"typing|type hints?|type annotations?|annotations?|type errors?|pyright|"
    r"deprecat\w*|warnings?|test fix|fix tests?)\b",
    re.IGNORECASE,
)

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")


def is_source_file(path: str) -> bool:
    """Test, dokuman, ornek ve yapilandirma dosyalarini disarida birakir."""
    if not path.endswith(".py"):
        return False
    parts = path.lower().split("/")
    skip_dirs = {"tests", "test", "testing", "docs", "doc", "examples", "example",
                 "scripts", "benchmarks", "bench", "tools", "ci", ".github",
                 "_vendor", "vendor", "vendored", "_vendored", "third_party", "migrations"}
    if any(p in skip_dirs for p in parts[:-1]):
        return False
    name = parts[-1]
    if name.startswith("test_") or name.endswith("_test.py") or name in {"conftest.py", "setup.py", "noxfile.py"}:
        return False
    return True


ISSUE_REF_PATTERN = re.compile(r"\b(fix(e[sd])?|close[sd]?|resolve[sd]?)\s+#\d+", re.IGNORECASE)

# Bir "fix" commit'i cok sayida fonksiyona dokunuyorsa buyuk ihtimalle toplu
# refactoring/yeniden adlandirmadir; SZZ literaturundeki gibi bu commit'ler elenir.
MAX_FUNCS_PER_FIX = 10


def is_bug_fix(message: str) -> bool:
    """Commit basligi (veya govdedeki 'Fixes #123') hata duzeltmesine isaret ediyor mu?"""
    lines = message.strip().splitlines()
    subject = lines[0] if lines else ""
    body = "\n".join(lines[1:])
    if NON_FIX_PATTERN.search(subject):
        return False
    return bool(FIX_PATTERN.search(subject) or ISSUE_REF_PATTERN.search(body))


def git(repo: Path, *args: str) -> str:
    res = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} hata: {res.stderr.strip()[:300]}")
    return res.stdout


def clone_repo(full_name: str) -> Path:
    target = REPOS_DIR / full_name.replace("/", "__")
    if target.exists():
        return target
    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[+] Klonlaniyor: {full_name}")
    subprocess.run(["git", "clone", "-q", f"https://github.com/{full_name}.git", str(target)], check=True)
    return target


def collect_functions(source: str) -> list[dict]:
    """Kaynak dosyadaki tum fonksiyonlari nitelikli adlari (Class.method) ve satir araliklariyla dondurur."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    found: list[dict] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}{child.name}"
                found.append({"qualname": qual, "start": child.lineno,
                              "end": getattr(child, "end_lineno", child.lineno)})
                visit(child, qual + ".")
            elif isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")
            else:
                visit(child, prefix)

    visit(tree, "")
    return found


def innermost_function(funcs: list[dict], line: int) -> str | None:
    best = None
    for f in funcs:
        if f["start"] <= line <= f["end"]:
            if best is None or (f["end"] - f["start"]) < (best["end"] - best["start"]):
                best = f
    return best["qualname"] if best else None


def find_snapshot_commit(repo: Path, branch: str, date: str) -> str:
    sha = git(repo, "rev-list", "-1", f"--before={date}", branch).strip()
    if not sha:
        raise RuntimeError(f"{repo.name}: {date} oncesinde commit yok")
    return sha


def default_branch(repo: Path) -> str:
    ref = git(repo, "symbolic-ref", "refs/remotes/origin/HEAD").strip()
    return ref.split("/")[-1]


def extract_snapshot_functions(repo: Path, sha: str) -> list[dict]:
    """Snapshot commit'indeki tum kaynak fonksiyonlarin 21 metrigini cikarir."""
    files = [p for p in git(repo, "ls-tree", "-r", "--name-only", sha).splitlines() if is_source_file(p)]
    rows = []
    for path in files:
        try:
            source = git(repo, "show", f"{sha}:{path}")
        except RuntimeError:
            continue
        lines = source.splitlines()
        for fn in collect_functions(source):
            snippet = textwrap.dedent("\n".join(lines[fn["start"] - 1: fn["end"]]))
            try:
                metrics = extract_kc1_metrics(snippet)
            except Exception:
                continue
            rows.append({"file": path, "function": fn["qualname"], **metrics})
    return rows


def changed_functions(repo: Path, sha: str) -> set[tuple[str, str]]:
    """Bir commit'in degistirdigi/sildigi satirlari, ebeveyn surumdeki fonksiyonlara esler."""
    diff = git(repo, "show", "-U0", "--no-color", "--format=", "-M", sha, "--", "*.py")
    changed: dict[str, set[int]] = defaultdict(set)
    old_path = None
    for line in diff.splitlines():
        if line.startswith("--- "):
            p = line[4:]
            old_path = p[2:] if p.startswith("a/") else None
        m = HUNK_RE.match(line)
        if m and old_path and is_source_file(old_path):
            start = int(m.group(1))
            count = int(m.group(2)) if m.group(2) is not None else 1
            if count == 0:  # saf ekleme: eklenen yerin cevresindeki fonksiyon
                changed[old_path].update({start, start + 1})
            else:
                changed[old_path].update(range(start, start + count))

    hits: set[tuple[str, str]] = set()
    for path, line_set in changed.items():
        try:
            parent_src = git(repo, "show", f"{sha}^:{path}")
        except RuntimeError:
            continue
        funcs = collect_functions(parent_src)
        for ln in line_set:
            q = innermost_function(funcs, ln)
            if q:
                hits.add((path, q))
    return hits


def scan_commits(repo: Path, branch: str, since: str, until: str, only_fixes: bool) -> dict:
    """Bir zaman penceresindeki commit'lerin dokundugu fonksiyonlari toplar.

    Donen sozluk:
      touched[(dosya, fonksiyon)] -> {commit sha}
      fix_touched[(dosya, fonksiyon)] -> {bug-fix commit sha}   (MAX_FUNCS_PER_FIX filtresiyle)
      authors[(dosya, fonksiyon)] -> {yazar e-posta}
      fix_commits -> eslenen bug-fix commit listesi
    """
    log = git(repo, "log", branch, "--no-merges", f"--since={since}", f"--until={until}",
              "--format=%H%x1f%ae%x1f%s%x1f%b%x1e")
    touched: dict = defaultdict(set)
    fix_touched: dict = defaultdict(set)
    authors: dict = defaultdict(set)
    fix_commits: list[dict] = []

    for entry in log.split("\x1e"):
        entry = entry.strip()
        if not entry:
            continue
        sha, author, subject, body = (entry.split("\x1f") + ["", "", ""])[:4]
        fix = is_bug_fix(f"{subject}\n{body}")
        if only_fixes and not fix:
            continue
        hits = changed_functions(repo, sha)
        if not hits:
            continue
        for key in hits:
            touched[key].add(sha)
            authors[key].add(author.lower())
        if fix and len(hits) <= MAX_FUNCS_PER_FIX:
            for key in hits:
                fix_touched[key].add(sha)
            fix_commits.append({"sha": sha, "subject": subject.strip(), "n_functions": len(hits)})
    return {"touched": touched, "fix_touched": fix_touched, "authors": authors, "fix_commits": fix_commits}


def mine_repo(full_name: str, snapshot: str, window_years: int, history_years: int) -> tuple[pd.DataFrame, dict]:
    repo = clone_repo(full_name)
    branch = "origin/" + default_branch(repo)
    snap_sha = find_snapshot_commit(repo, branch, snapshot)
    snap_dt = datetime.fromisoformat(snapshot)
    until = snap_dt.replace(year=snap_dt.year + window_years).date().isoformat()

    hist_since = snap_dt.replace(year=snap_dt.year - history_years).date().isoformat()

    funcs = extract_snapshot_functions(repo, snap_sha)
    future = scan_commits(repo, branch, snapshot, until, only_fixes=True)      # etiket (gelecek)
    past = scan_commits(repo, branch, hist_since, snapshot, only_fixes=False)  # surec metrikleri (gecmis)
    touched, fix_commits = future["fix_touched"], future["fix_commits"]

    df = pd.DataFrame(funcs)
    if df.empty:
        return df, {}
    df.insert(0, "project", full_name)
    keys = list(zip(df["file"], df["function"]))
    # Surec (process) metrikleri: yalnizca snapshot ONCESI gecmisten hesaplanir -> sizinti yok
    df["prior_changes"] = [len(past["touched"].get(k, ())) for k in keys]
    df["prior_fixes"] = [len(past["fix_touched"].get(k, ())) for k in keys]
    df["prior_authors"] = [len(past["authors"].get(k, ())) for k in keys]
    file_changes: dict[str, set] = defaultdict(set)
    for (path, _), shas in past["touched"].items():
        file_changes[path] |= shas
    df["file_prior_changes"] = [len(file_changes.get(f, ())) for f in df["file"]]
    df["bug_count"] = [len(touched.get(k, ())) for k in keys]
    df["defects"] = (df["bug_count"] > 0).astype(int)

    info = {
        "project": full_name,
        "snapshot_commit": snap_sha,
        "snapshot_date": snapshot,
        "window_until": until,
        "history_since": hist_since,
        "n_functions": int(len(df)),
        "n_defective": int(df["defects"].sum()),
        "defect_rate": round(float(df["defects"].mean()), 4),
        "n_fix_commits_matched": len(fix_commits),
        "example_fix_commits": fix_commits[:5],
    }
    print(f"[✓] {full_name}: {info['n_functions']} fonksiyon, {info['n_defective']} hatali "
          f"(%{100 * info['defect_rate']:.1f}), {len(fix_commits)} fix commit'i")
    return df, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Python projelerinden fonksiyon bazli hata veri seti uretir")
    parser.add_argument("--repos", nargs="+", default=DEFAULT_REPOS)
    parser.add_argument("--snapshot", default="2021-01-01", help="Snapshot tarihi (YYYY-MM-DD)")
    parser.add_argument("--window-years", type=int, default=4, help="Gozlem penceresi (yil)")
    parser.add_argument("--history-years", type=int, default=2, help="Surec metrikleri icin gecmis pencere (yil)")
    parser.add_argument("--out-name", default="python_defects",
                        help="Cikti dosya adi (datasets/<ad>.csv ve <ad>_summary.json)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames, infos = [], []
    for name in args.repos:
        try:
            df, info = mine_repo(name, args.snapshot, args.window_years, args.history_years)
        except Exception as exc:  # bir repo hata verirse digerleri devam etsin
            print(f"[!] {name} atlandi: {exc}")
            continue
        if not df.empty:
            frames.append(df)
            infos.append(info)

    data = pd.concat(frames, ignore_index=True)
    data.to_csv(OUT_DIR / f"{args.out_name}.csv", index=False)
    summary = {
        "snapshot": args.snapshot,
        "window_years": args.window_years,
        "history_years": args.history_years,
        "n_functions": int(len(data)),
        "n_defective": int(data["defects"].sum()),
        "defect_rate": round(float(data["defects"].mean()), 4),
        "projects": infos,
    }
    with open(OUT_DIR / f"{args.out_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nToplam: {len(data)} fonksiyon, {summary['n_defective']} hatali (%{100 * summary['defect_rate']:.1f})")


if __name__ == "__main__":
    main()
