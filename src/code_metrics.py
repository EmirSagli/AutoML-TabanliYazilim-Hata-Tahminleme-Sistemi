"""
Python Kaynak Kodundan NASA KC1 (McCabe & Halstead) Metriklerini Cikaran Modul.

Standart kutuphane (`ast`, `tokenize`, `math`) kullanarak verilen herhangi bir
Python kod parcasi icin NASA KC1 veri setindeki 21 sayisal yazilim metrigini
hesaplar. Canli Streamlit demosunda dogrudan kod yapistirarak hata riski
tahmini yapilmasini saglar.
"""

from __future__ import annotations

import ast
import io
import math
import tokenize


CONTROL_FLOW_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.ExceptHandler,
    ast.IfExp,
    ast.Assert,
)


def _count_lines(source: str) -> tuple[int, int, int, int, int]:
    lines = source.splitlines()
    loc = len(lines)
    blank = sum(1 for ln in lines if not ln.strip())

    comment_lines: set[int] = set()
    code_lines: set[int] = set()

    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                comment_lines.add(tok.start[0])
            elif tok.type not in (
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENDMARKER,
                tokenize.ENCODING,
            ):
                code_lines.add(tok.start[0])
    except tokenize.TokenError:
        for idx, ln in enumerate(lines, start=1):
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#"):
                comment_lines.add(idx)
            else:
                code_lines.add(idx)

    both = len(code_lines & comment_lines)
    only_code = len(code_lines - comment_lines)
    only_comment = len(comment_lines - code_lines)
    return loc, only_code, only_comment, blank, both


def _compute_mccabe(tree: ast.AST) -> tuple[int, int, int, int]:
    decisions = 0
    calls = 0
    branches = 1
    nested_control = 0

    for node in ast.walk(tree):
        if isinstance(node, CONTROL_FLOW_NODES):
            decisions += 1
            branches += 2
        elif isinstance(node, ast.BoolOp):
            decisions += max(len(node.values) - 1, 1)
            branches += max(len(node.values) - 1, 1)
        elif isinstance(node, ast.comprehension):
            decisions += 1 + len(node.ifs)
            branches += 1 + len(node.ifs)
        elif isinstance(node, ast.Call):
            calls += 1

        if isinstance(node, (ast.Break, ast.Continue, ast.Return)):
            nested_control += 1

    v_g = 1 + decisions
    # ev(g): yapilandirilmamis akis (erken return/break/continue) yaklasimi
    ev_g = max(1, min(v_g, 1 + max(0, nested_control - 1)))
    # iv(g): modul/fonksiyon cagri karmasikligi yaklasimi
    iv_g = max(1, min(v_g, 1 + calls))
    return v_g, ev_g, iv_g, branches


def _compute_halstead(source: str) -> tuple[int, int, int, int]:
    operators: list[str] = []
    operands: list[str] = []

    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type == tokenize.OP:
                operators.append(tok.string)
            elif tok.type == tokenize.NAME:
                if tok.string in {
                    "if", "elif", "else", "for", "while", "try", "except",
                    "finally", "with", "def", "class", "return", "yield",
                    "and", "or", "not", "in", "is", "lambda", "raise",
                    "assert", "break", "continue", "import", "from", "as",
                }:
                    operators.append(tok.string)
                else:
                    operands.append(tok.string)
            elif tok.type in (tokenize.NUMBER, tokenize.STRING):
                operands.append(tok.string)
    except tokenize.TokenError:
        pass

    uniq_op = len(set(operators))
    uniq_opnd = len(set(operands))
    total_op = len(operators)
    total_opnd = len(operands)
    return uniq_op, uniq_opnd, total_op, total_opnd


def extract_kc1_metrics(source: str) -> dict[str, float]:
    """Verilen Python kaynak kodundan 21 adet NASA KC1 metrigi cikarir."""
    if not source or not source.strip():
        raise ValueError("Analiz edilecek Python kodu bos olamaz.")

    tree = ast.parse(source)
    loc, lo_code, lo_comment, lo_blank, loc_code_comment = _count_lines(source)
    v_g, ev_g, iv_g, branch_count = _compute_mccabe(tree)
    uniq_op, uniq_opnd, total_op, total_opnd = _compute_halstead(source)

    n = total_op + total_opnd
    vocab = uniq_op + uniq_opnd
    v = n * math.log2(vocab) if vocab > 1 and n > 0 else 0.0
    d = (uniq_op / 2.0) * (total_opnd / max(uniq_opnd, 1)) if uniq_op > 0 else 0.0
    l_val = (1.0 / d) if d > 0 else 0.0
    i_val = v / d if d > 0 else v
    e = d * v
    b = v / 3000.0
    t = e / 18.0

    return {
        "loc": float(loc),
        "v(g)": float(v_g),
        "ev(g)": float(ev_g),
        "iv(g)": float(iv_g),
        "n": float(n),
        "v": round(float(v), 4),
        "l": round(float(l_val), 4),
        "d": round(float(d), 4),
        "i": round(float(i_val), 4),
        "e": round(float(e), 4),
        "b": round(float(b), 4),
        "t": round(float(t), 4),
        "lOCode": float(lo_code),
        "lOComment": float(lo_comment),
        "lOBlank": float(lo_blank),
        "locCodeAndComment": float(loc_code_comment),
        "uniq_Op": float(uniq_op),
        "uniq_Opnd": float(uniq_opnd),
        "total_Op": float(total_op),
        "total_Opnd": float(total_opnd),
        "branchCount": float(branch_count),
    }


def generate_refactoring_advice(
    metrics: dict[str, float],
    defect_prob: float,
    threshold: float,
) -> tuple[str, list[str]]:
    """Cikarilan kod metriklerine gore kalite notu (A-F) ve aksiyon odakli refactoring onerileri uretir."""
    if defect_prob < threshold * 0.5:
        grade = "A (Cok Temiz)"
    elif defect_prob < threshold:
        grade = "B (Iyi)"
    elif defect_prob < min(threshold + 0.25, 0.75):
        grade = "C (Orta Risk)"
    elif defect_prob < 0.85:
        grade = "D (Yuksek Risk)"
    else:
        grade = "F (Kritik Risk)"

    advice: list[str] = []
    if metrics["v(g)"] >= 10:
        advice.append(
            f"Cevrimsel karmasiklik yuksek (v(g)={int(metrics['v(g)'])} >= 10): "
            "Fonksiyonu tek sorumluluk ilkesine (SRP) gore daha kucuk yardimci fonksiyonlara bolun."
        )
    if metrics["branchCount"] >= 12:
        advice.append(
            f"Dallanma sayisi fazla (branchCount={int(metrics['branchCount'])}): "
            "Ic ice if/for bloklarini erken donus (guard clause) veya sozluk/strateji deseniyle sadelestirin."
        )
    if metrics["loc"] >= 40:
        advice.append(
            f"Fonksiyon uzun (loc={int(metrics['loc'])} satir): "
            "Okunabilirlik ve test edilebilirlik icin modulu 25-30 satirlik parcalara ayirin."
        )
    if metrics["b"] >= 0.3:
        advice.append(
            f"Halstead tahmini hata yogunlugu yuksek (b={metrics['b']:.2f}): "
            "Tekrarlayan hesaplamalari ve coklu degisken bagimliliklarini azaltin."
        )
    if metrics["lOCode"] >= 15 and metrics["lOComment"] == 0:
        advice.append(
            "Yorum satiri bulunmuyor (lOComment=0): "
            "Kritik is kurallarina kisa docstring ve aciklayici yorumlar ekleyin."
        )
    if not advice:
        advice.append("Kod karmasikligi dengeli gorunuyor; standart birim test kapsamiyla devam edebilirsiniz.")

    return grade, advice

