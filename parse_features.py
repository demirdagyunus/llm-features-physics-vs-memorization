"""Step 1.7: parse the LLM formulas safely and compute the features.

Input:
    features/formulas.json      formulas extracted in Step 1.6
    llm_cache/fe_*.json         raw answers (only for N4 recovery of broken JSON)
    data/modeling.csv           the 10,000 rows (no labels are used here)

Output:
    features/<model>_<cond>_g<seed>.csv   one column f<i> per valid formula, 10,000 rows
    features/parsed.json                  every formula: raw, normalized, sympy form, verdict
    results/parse_formulas.csv            the same, one row per formula
    results/parse_quality.csv             invalid rates per (model, condition)
    reports/parse_quality.md              summary and the prereg §8 check

Rules (prereg §4, §8 and amendment A4):
    * Text written by a model is never executed. It is checked by a character
      whitelist, an identifier whitelist and an AST node whitelist, and only then
      given to sympy.parse_expr with a restricted namespace (guide §11.2).
    * A4 normalization before parsing: N1 spaced powers, N2 case-insensitive
      function names (one-argument min/max rejected), N3 <= and >=, N4 regex
      recovery of broken JSON answers.
    * Evaluation uses the guide's safe versions: log(|x| + 1e-9), sqrt(|x|), and
      division that gives 0 where the denominator is 0 (same rule as the B2/B3
      baselines). A column that is NaN/inf or constant on the 10,000 rows is dropped.
    * The rate "before normalization" is computed with the guide's reference
      parser (§11.2) exactly as printed, so the effect of A4 and of this parser is
      visible.

Run:  python3 parse_features.py          (self-tests first, then all 60 samples)
      python3 parse_features.py --test   (self-tests only)
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "modeling.csv"
FORMULAS_PATH = ROOT / "features" / "formulas.json"
CACHE_DIR = ROOT / "llm_cache"
FEATURES_DIR = ROOT / "features"
PARSED_PATH = FEATURES_DIR / "parsed.json"
FORMULA_TABLE_PATH = ROOT / "results" / "parse_formulas.csv"
QUALITY_PATH = ROOT / "results" / "parse_quality.csv"
REPORT_PATH = ROOT / "reports" / "parse_quality.md"

MODELS = ("qwen3.5:9b", "gemma4:latest", "gemma3:4b")
CONDITIONS = ("L1", "L2", "L3", "L4")
GEN_SEEDS = (101, 102, 103, 104, 105)
MAX_FORMULAS = 8
INVALID_LIMIT = 0.10  # prereg §8

# Identifier shown to the model -> source column (same encoding as the baselines).
IDENTIFIERS = {
    "type_ord": "Type",
    "air_temp_K": "Air temperature [K]",
    "process_temp_K": "Process temperature [K]",
    "rpm": "Rotational speed [rpm]",
    "torque_Nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}
TYPE_ORDINAL = {"L": 1.0, "M": 2.0, "H": 3.0}

# prereg §5: generator constants and their kW forms (fingerprint rate, Step 2).
FINGERPRINT_CONSTANTS = (3500.0, 9000.0, 11000.0, 12000.0, 13000.0, 8.6, 1380.0, 3.5, 9.0)

# ------------------------------------------------------------- shared lexing

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_CHARS = re.compile(r"^[A-Za-z_0-9\s\.\+\-\*/\(\),<>=]+$")
_NUMBER = re.compile(r"(?<![A-Za-z_0-9.])(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_POWER_OK = re.compile(r"\*\*[23](?![\d.])")


# ------------------------------------------------- guide reference (strict)
# Copied from the guide §11.2 as printed; only `columns` is passed in. Used for
# the "before normalization" rate, never for the features themselves.

GUIDE_FUNCS = {"log": sp.log, "Abs": sp.Abs, "sqrt": sp.sqrt, "Min": sp.Min, "Max": sp.Max}


def guide_parse_formula(text, columns):
    if not isinstance(text, str) or len(text) > 200 or not _CHARS.match(text):
        raise ValueError("izin verilmeyen karakter")
    if "__" in text or "**" in text.replace("**2", "").replace("**3", ""):
        raise ValueError("izin verilmeyen us")
    names = set(_TOKEN.findall(text))
    bad = names - set(columns) - set(GUIDE_FUNCS)
    if bad:
        raise ValueError(f"taninmayan ad: {sorted(bad)}")
    local = {c: sp.Symbol(c) for c in columns}
    local.update(GUIDE_FUNCS)
    safe_globals = {"Float": sp.Float, "Integer": sp.Integer, "Rational": sp.Rational}
    expr = sp.parse_expr(text, local_dict=local, global_dict=safe_globals, evaluate=True)
    if not expr.free_symbols:
        raise ValueError("sabit ifade")
    return expr


def _guide_safe_log(x):
    return np.log(np.abs(x) + 1e-9)


def _guide_safe_sqrt(x):
    return np.sqrt(np.abs(x))


def guide_check(text, columns, X):
    """True if the guide's parse_formula + compute_features accept the formula."""
    try:
        expr = guide_parse_formula(text, columns)
        fn = sp.lambdify(
            [sp.Symbol(c) for c in columns],
            expr,
            modules=[{"log": _guide_safe_log, "sqrt": _guide_safe_sqrt, "Abs": np.abs,
                      "Min": np.minimum, "Max": np.maximum}, "numpy"],
        )
        with np.errstate(all="ignore"):
            v = np.asarray(fn(*[X[c].values for c in columns]), dtype=float)
        v = np.broadcast_to(v, (len(X),)).copy()
        if not np.all(np.isfinite(v)) or np.std(v) == 0:
            raise ValueError("NaN/inf ya da sabit sutun")
        return True, ""
    except Exception as exc:  # noqa: BLE001  (the guide counts every failure)
        return False, f"{type(exc).__name__}: {exc}"


# ----------------------------------------------------- A4 normalization


class Reject(ValueError):
    """A formula that is invalid; `code` is the counted reason."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


_FUNC_NAME = re.compile(r"\b(abs|log|sqrt|min|max)\s*\(", re.IGNORECASE)
_CANONICAL = {"abs": "Abs", "log": "log", "sqrt": "sqrt", "min": "Min", "max": "Max"}


def _count_args(text: str, open_index: int) -> int:
    """Top-level arguments of the call whose '(' is at open_index."""
    depth, args, saw_token = 0, 1, False
    for ch in text[open_index:]:
        if ch == "(":
            depth += 1
            if depth > 1:
                saw_token = True
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return args if saw_token else 0
        elif ch == "," and depth == 1:
            args += 1
        elif depth >= 1 and not ch.isspace():
            saw_token = True
    return args  # unbalanced; the parser rejects it later


def normalize(text: str) -> tuple[str, list[str]]:
    """Meaning-preserving rewrites of prereg amendment A4 (N1-N3)."""
    applied = []
    out = text.strip()

    # N1: whitespace inside a power.
    spaced = re.sub(r"\s*\*\*\s*", "**", out)
    if spaced != out:
        applied.append("N1")
        out = spaced

    # N2: case-insensitive function names; min/max need two or more arguments.
    changed = False
    pieces, last = [], 0
    for match in _FUNC_NAME.finditer(out):
        name = match.group(1)
        canonical = _CANONICAL[name.lower()]
        if canonical in ("Min", "Max"):
            open_index = match.end() - 1
            if _count_args(out, open_index) < 2:
                raise Reject("one_arg_minmax", f"{name}(...) with one argument is a column aggregate")
        if name != canonical:
            changed = True
        pieces.append(out[last:match.start()])
        pieces.append(canonical + "(")
        last = match.end()
    pieces.append(out[last:])
    renamed = "".join(pieces)
    if changed:
        applied.append("N2")
    out = renamed

    # N3: <= and >= are accepted as comparisons; nothing to rewrite, only recorded.
    if "<=" in out or ">=" in out:
        applied.append("N3")
    return out, applied


# --------------------------------------------------------- safe parser

FUNCS_ONE_ARG = {"log": sp.log, "Abs": sp.Abs, "sqrt": sp.sqrt}
FUNCS_MANY_ARGS = {"Min": sp.Min, "Max": sp.Max}
ALLOWED_FUNCS = {**FUNCS_ONE_ARG, **FUNCS_MANY_ARGS}


class CmpGT(sp.Function):
    """Indicator a > b. Unevaluated, so it can sit inside arithmetic."""


class CmpGE(sp.Function):
    """Indicator a >= b."""


class CmpLT(sp.Function):
    """Indicator a < b."""


class CmpLE(sp.Function):
    """Indicator a <= b."""


_CMP_FUNCS = {ast.Gt: "CmpGT", ast.GtE: "CmpGE", ast.Lt: "CmpLT", ast.LtE: "CmpLE"}
_CMP_CLASSES = {"CmpGT": CmpGT, "CmpGE": CmpGE, "CmpLT": CmpLT, "CmpLE": CmpLE}
_BIN_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)


def _python_syntax(text: str) -> bool:
    return bool(re.search(r"==|\bif\b|\belse\b|\band\b|\bor\b|\bnot\b", text, re.IGNORECASE)) \
        or any(ch in text for ch in "&|?:!")


def _check_ast(node: ast.AST, columns: set[str]) -> None:
    """Allow only arithmetic, whitelisted calls, names, numbers and single comparisons."""
    if isinstance(node, ast.Expression):
        _check_ast(node.body, columns)
    elif isinstance(node, ast.BinOp):
        if not isinstance(node.op, _BIN_OPS):
            raise Reject("bad_operator", type(node.op).__name__)
        if isinstance(node.op, ast.Pow):
            exp = node.right
            if not (isinstance(exp, ast.Constant) and type(exp.value) is int and exp.value in (2, 3)):
                raise Reject("bad_power", ast.unparse(exp))
        _check_ast(node.left, columns)
        _check_ast(node.right, columns)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.USub, ast.UAdd)):
            raise Reject("bad_operator", type(node.op).__name__)
        _check_ast(node.operand, columns)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
            raise Reject("unknown_name", ast.unparse(node.func))
        if node.keywords:
            raise Reject("bad_call", "keyword arguments")
        n_args = len(node.args)
        if node.func.id in FUNCS_ONE_ARG and n_args != 1:
            raise Reject("bad_call", f"{node.func.id} with {n_args} arguments")
        if node.func.id in FUNCS_MANY_ARGS and n_args < 2:
            raise Reject("one_arg_minmax", f"{node.func.id} with {n_args} argument")
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise Reject("bad_call", "starred argument")
            _check_ast(arg, columns)
    elif isinstance(node, ast.Name):
        if node.id not in columns:
            raise Reject("unknown_name", node.id)
    elif isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise Reject("bad_constant", repr(node.value))
    elif isinstance(node, ast.Compare):
        if len(node.ops) != 1 or type(node.ops[0]) not in _CMP_FUNCS:
            raise Reject("bad_comparison", ast.unparse(node))
        _check_ast(node.left, columns)
        _check_ast(node.comparators[0], columns)
    else:
        raise Reject("python_syntax", type(node).__name__)


class _CompareToCall(ast.NodeTransformer):
    """a > b  ->  CmpGT(a, b): sympy cannot multiply or add a Relational."""

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        name = _CMP_FUNCS[type(node.ops[0])]
        return ast.Call(func=ast.Name(id=name, ctx=ast.Load()),
                        args=[node.left, node.comparators[0]], keywords=[])


def parse_formula(text: str, columns: list[str]) -> sp.Expr:
    """Formula text (after A4 normalization) -> sympy expression, or Reject.

    Layers: length and character whitelist, power rule, identifier whitelist
    (number literals such as 1e-6 are not identifiers), AST node whitelist,
    then sympy.parse_expr with a restricted namespace. Nothing is executed.
    """
    if not isinstance(text, str) or not text.strip():
        raise Reject("empty")
    if len(text) > 200:
        raise Reject("too_long")
    if _python_syntax(text):
        raise Reject("python_syntax", text)
    if not _CHARS.match(text):
        raise Reject("bad_character")
    if "__" in text:
        raise Reject("bad_character", "__")
    if "**" in _POWER_OK.sub("", text):
        raise Reject("bad_power")
    names = set(_TOKEN.findall(_NUMBER.sub(" ", text)))
    unknown = names - set(columns) - set(ALLOWED_FUNCS)
    if unknown:
        raise Reject("unknown_name", ",".join(sorted(unknown)))
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise Reject("syntax", str(exc.msg)) from None
    _check_ast(tree, set(columns))
    tree = ast.fix_missing_locations(_CompareToCall().visit(tree))
    local = {c: sp.Symbol(c) for c in columns}
    local.update(ALLOWED_FUNCS)
    local.update(_CMP_CLASSES)
    safe_globals = {"Float": sp.Float, "Integer": sp.Integer, "Rational": sp.Rational}
    try:
        expr = sp.parse_expr(ast.unparse(tree), local_dict=local, global_dict=safe_globals,
                             evaluate=True)
    except Exception as exc:  # noqa: BLE001
        raise Reject("sympy_error", f"{type(exc).__name__}: {exc}") from None
    if not isinstance(expr, sp.Expr) or not expr.free_symbols:
        raise Reject("constant_expression", str(expr))
    return expr


# ------------------------------------------------------------- evaluator


def safe_reciprocal(x: np.ndarray) -> np.ndarray:
    """1 / x, and 0 where x == 0 (same rule as the B2/B3 baselines)."""
    out = np.zeros_like(x, dtype=float)
    np.divide(1.0, x, out=out, where=x != 0)
    return out


def evaluate(expr: sp.Basic, env: dict[str, np.ndarray]) -> np.ndarray:
    """Numpy value of a parsed expression; safe log, sqrt and division."""
    if isinstance(expr, sp.Symbol):
        return env[expr.name]
    if expr.is_Number:
        if not expr.is_finite:
            raise Reject("non_finite_constant", str(expr))
        return np.asarray(float(expr))
    args = [evaluate(a, env) for a in expr.args]
    if isinstance(expr, sp.Add):
        return reduce(np.add, args)
    if isinstance(expr, sp.Mul):
        return reduce(np.multiply, args)
    if isinstance(expr, sp.Pow):
        base, exponent = args[0], expr.args[1]
        if not exponent.is_Number:
            raise Reject("bad_power", str(exponent))
        e = float(exponent)
        if e >= 0:
            return base ** e if float(e).is_integer() else np.abs(base) ** e
        magnitude = base ** (-e) if float(e).is_integer() else np.abs(base) ** (-e)
        return safe_reciprocal(magnitude)
    if isinstance(expr, sp.log):
        return np.log(np.abs(args[0]) + 1e-9)
    if isinstance(expr, sp.Abs):
        return np.abs(args[0])
    if isinstance(expr, sp.Min):
        return reduce(np.minimum, args)
    if isinstance(expr, sp.Max):
        return reduce(np.maximum, args)
    if isinstance(expr, CmpGT):
        return (args[0] > args[1]).astype(float)
    if isinstance(expr, CmpGE):
        return (args[0] >= args[1]).astype(float)
    if isinstance(expr, CmpLT):
        return (args[0] < args[1]).astype(float)
    if isinstance(expr, CmpLE):
        return (args[0] <= args[1]).astype(float)
    raise Reject("unsupported_node", type(expr).__name__)


def compute_column(expr: sp.Expr, env: dict[str, np.ndarray], n_rows: int) -> np.ndarray:
    with np.errstate(all="ignore"):
        values = np.asarray(evaluate(expr, env), dtype=float)
    values = np.broadcast_to(values, (n_rows,)).copy()
    if not np.all(np.isfinite(values)):
        raise Reject("nan_or_inf")
    if np.std(values) == 0:
        raise Reject("constant_column")
    return values


def constants_in(text: str) -> list[float]:
    """Number literals in a formula, without the exponents 2/3 of '**'."""
    return [float(m) for m in _NUMBER.findall(_POWER_OK.sub("", text))]


# ------------------------------------------------------------------ data


def load_table() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH)
    table = pd.DataFrame(index=frame.index)
    for name, source in IDENTIFIERS.items():
        if name == "type_ord":
            values = frame[source].map(TYPE_ORDINAL)
            if values.isna().any():
                raise ValueError("unknown product type in modeling.csv")
            table[name] = values.astype(float)
        else:
            table[name] = frame[source].astype(float)
    if len(table) != 10_000:
        raise ValueError(f"expected 10,000 rows, got {len(table)}")
    return table


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-")


def recover_formulas(model: str, cond: str, seed: int) -> list[dict]:
    """N4: regex recovery of the "formula" fields of a broken JSON answer."""
    cache = json.loads((CACHE_DIR / f"fe_{slug(model)}_{cond}_g{seed}.json").read_text("utf-8"))
    text = cache["response"]
    names = re.findall(r'"name"\s*:\s*"([^"\n]*)"', text)
    formulas = re.findall(r'"formula"\s*:\s*"([^"\n]*)"', text)
    items = []
    for i, formula in enumerate(formulas[:MAX_FORMULAS]):
        items.append({"name": names[i] if i < len(names) else f"f{i}", "formula": formula,
                      "reason": ""})
    return items


# ------------------------------------------------------------------ run


def process_sample(key: str, sample: dict, table: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    model, cond, seed = sample["model"], sample["condition"], int(sample["gen_seed"])
    shown_to_identifier = {shown: ident for ident, shown in sample["column_map"].items()}
    if set(shown_to_identifier.values()) != set(IDENTIFIERS):
        raise ValueError(f"{key}: column_map does not cover the six identifiers")
    columns = list(shown_to_identifier)  # names the model saw (x1..x6 in L3)
    env = {shown: table[ident].to_numpy() for shown, ident in shown_to_identifier.items()}
    strict_frame = pd.DataFrame({shown: table[ident] for shown, ident in shown_to_identifier.items()})

    extract_status = sample["status"]
    items = sample["features"]
    recovered = False
    if extract_status not in ("ok", "extra_text"):
        items = recover_formulas(model, cond, seed)
        recovered = bool(items)
        extract_status = "repaired" if recovered else extract_status

    records, values = [], {}
    for index, item in enumerate(items[:MAX_FORMULAS]):
        raw = item.get("formula", "")
        record = {"index": index, "name": item.get("name", ""), "raw": raw,
                  "normalized": None, "rules": [], "sympy": None, "valid": False,
                  "reason": None, "detail": None, "constants": [], "fingerprint": False}
        if recovered:
            record["rules"].append("N4")
            record["strict_valid"], record["strict_reason"] = False, "no valid JSON (before N4)"
        else:
            ok, why = guide_check(raw, columns, strict_frame)
            record["strict_valid"], record["strict_reason"] = ok, why
        try:
            normalized, applied = normalize(raw)
            record["normalized"] = normalized
            record["rules"] += applied
            record["constants"] = constants_in(normalized)
            record["fingerprint"] = any(
                np.isclose(c, k, rtol=0, atol=1e-9) for c in record["constants"]
                for k in FINGERPRINT_CONSTANTS)
            expr = parse_formula(normalized, columns)
            record["sympy"] = sp.sstr(expr)
            values[f"f{index}"] = compute_column(expr, env, len(table))
            record["valid"] = True
        except Reject as exc:
            record["reason"], record["detail"] = exc.code, exc.detail
        records.append(record)

    frame = pd.DataFrame(values, index=table.index)
    result = {"model": model, "condition": cond, "gen_seed": seed,
              "extract_status": extract_status, "column_map": sample["column_map"],
              "feature_file": f"features/{slug(model)}_{cond}_g{seed}.csv",
              "n_valid": int(frame.shape[1]), "formulas": records}
    return result, frame


def summarize(results: list[dict]) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for cond in CONDITIONS:
            group = [r for r in results if r["model"] == model and r["condition"] == cond]
            formulas = [f for r in group for f in r["formulas"]]
            n = len(formulas)
            invalid = sum(not f["valid"] for f in formulas)
            strict_invalid = sum(not f["strict_valid"] for f in formulas)
            reasons = pd.Series([f["reason"] for f in formulas if not f["valid"]],
                                dtype=object).value_counts().to_dict()
            rows.append({
                "model": model, "condition": cond, "samples": len(group),
                "formulas": n, "valid": n - invalid, "invalid": invalid,
                "invalid_rate": invalid / n if n else float("nan"),
                "invalid_strict": strict_invalid,
                "invalid_rate_strict": strict_invalid / n if n else float("nan"),
                "over_limit": bool(n and invalid / n > INVALID_LIMIT),
                "samples_no_valid": sum(r["n_valid"] == 0 for r in group),
                "fingerprint_formulas": sum(f["valid"] and f["fingerprint"] for f in formulas),
                "with_comparison": sum(f["valid"] and "Cmp" in (f["sympy"] or "") for f in formulas),
                "reasons": ";".join(f"{k}={v}" for k, v in sorted(reasons.items())),
            })
    return pd.DataFrame(rows)


def _md_table(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(frame.columns) + " |"
    sep = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_report(quality: pd.DataFrame, results: list[dict]) -> None:
    show = quality[["model", "condition", "formulas", "valid", "invalid", "invalid_rate",
                    "invalid_rate_strict", "over_limit", "samples_no_valid", "reasons"]].copy()
    show["invalid_rate"] = show["invalid_rate"].map(lambda v: f"{v:.1%}")
    show["invalid_rate_strict"] = show["invalid_rate_strict"].map(lambda v: f"{v:.1%}")
    formulas = [f for r in results for f in r["formulas"]]
    n = len(formulas)
    valid = sum(f["valid"] for f in formulas)
    strict = sum(f["strict_valid"] for f in formulas)
    rules = pd.Series([rule for f in formulas for rule in f["rules"]], dtype=object).value_counts()
    over = quality[quality["over_limit"]]
    lines = [
        "# Step 1.7: Formula parsing and feature computation",
        "",
        "Produced by `parse_features.py`. Rules: prereg §4, §8 and amendment A4.",
        "",
        f"- Formulas: {n} in {len(results)} samples; valid after A4: {valid} "
        f"({valid / n:.1%}); valid under the guide's reference parser as printed: {strict} "
        f"({strict / n:.1%}).",
        "- Normalization rules applied: "
        + (", ".join(f"{k} × {v}" for k, v in rules.items()) or "none") + ".",
        f"- Valid formulas containing a generator constant (prereg §5 list): "
        f"{int(quality['fingerprint_formulas'].sum())}.",
        f"- Valid formulas with a comparison (indicator): {int(quality['with_comparison'].sum())}.",
        f"- Samples with no valid feature (evaluated as raw only, prereg §8): "
        f"{int(quality['samples_no_valid'].sum())}.",
        "",
        "## Invalid rate per (model, condition)",
        "",
        _md_table(show),
        "",
        "## Prereg §8 check (limit 10 % after normalization)",
        "",
    ]
    if over.empty:
        lines.append("No (model, condition) is above the limit. The features are used as generated.")
    else:
        cells = ", ".join(f"{r.model} {r.condition} ({r.invalid_rate:.1%})" for r in over.itertuples())
        lines += [
            f"Above the limit: {cells}.",
            "",
            "Prereg §8 allows **one** prompt revision for all models and conditions together, "
            "recorded as an amendment, followed by a full regeneration. This is a decision for "
            "the researcher; nothing was regenerated by this script.",
        ]
    lines += ["", "Per formula: `results/parse_formulas.csv`; full record: `features/parsed.json`.", ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run() -> None:
    table = load_table()
    samples = json.loads(FORMULAS_PATH.read_text("utf-8"))
    expected = {f"{m}|{c}|{s}" for m in MODELS for c in CONDITIONS for s in GEN_SEEDS}
    if set(samples) != expected:
        raise ValueError("formulas.json does not hold exactly the 60 planned samples")

    results = []
    for key in sorted(expected, key=lambda k: (MODELS.index(k.split("|")[0]), k)):
        result, frame = process_sample(key, samples[key], table)
        frame.to_csv(ROOT / result["feature_file"], index=False, float_format="%.10g")
        results.append(result)

    PARSED_PATH.write_text(json.dumps(results, indent=1), encoding="utf-8")
    flat = pd.DataFrame([
        {"model": r["model"], "condition": r["condition"], "gen_seed": r["gen_seed"],
         "extract_status": r["extract_status"], **{k: v for k, v in f.items() if k != "constants"},
         "rules": ";".join(f["rules"]), "constants": ";".join(f"{c:g}" for c in f["constants"])}
        for r in results for f in r["formulas"]
    ])
    flat.to_csv(FORMULA_TABLE_PATH, index=False)
    quality = summarize(results)
    quality.to_csv(QUALITY_PATH, index=False)
    write_report(quality, results)
    print(quality[["model", "condition", "formulas", "valid", "invalid_rate",
                   "invalid_rate_strict", "over_limit", "reasons"]].to_string(index=False))


# ------------------------------------------------------------- self-test


def self_test() -> None:
    cols = list(IDENTIFIERS)
    rng = np.random.default_rng(0)
    env = {c: rng.uniform(1, 10, 50) for c in cols}
    env["tool_wear_min"][:3] = 0.0
    n = 50

    def value(text, columns=cols, e=env):
        normalized, _ = normalize(text)
        return compute_column(parse_formula(normalized, columns), e, n)

    def rejected(text, code):
        try:
            value(text)
        except Reject as exc:
            assert exc.code == code, f"{text!r}: expected {code}, got {exc.code}"
            return
        raise AssertionError(f"{text!r} was accepted")

    t, r, w = env["torque_Nm"], env["rpm"], env["tool_wear_min"]
    assert np.allclose(value("torque_Nm * rpm"), t * r)
    assert np.allclose(value("rpm ** 2 * torque_Nm"), r ** 2 * t)          # N1
    assert np.allclose(value("abs(rpm - torque_Nm)"), np.abs(r - t))         # N2
    assert np.allclose(value("Log(rpm)"), np.log(r + 1e-9))                  # N2
    assert np.allclose(value("max(rpm, torque_Nm)"), np.maximum(r, t))      # N2
    assert np.allclose(value("rpm >= 5"), (r >= 5).astype(float))           # N3
    assert np.allclose(value("(rpm > 5) * (torque_Nm < 4)"), ((r > 5) & (t < 4)).astype(float))
    assert np.allclose(value("(rpm > 5) + (torque_Nm < 4)"), (r > 5) + 0.0 + (t < 4))
    assert np.allclose(value("torque_Nm / (rpm + 1e-6)"), t / (r + 1e-6))   # number literal
    expected = np.where(w == 0, 0.0, t / np.where(w == 0, 1, w))
    assert np.allclose(value("torque_Nm / tool_wear_min"), expected)          # safe division
    assert np.all(np.isfinite(value("log(tool_wear_min)")))                  # safe log
    assert np.allclose(value("sqrt(rpm - 20)"), np.sqrt(np.abs(r - 20)))     # safe sqrt
    assert np.allclose(value("Max(type_ord, rpm, torque_Nm)"), np.maximum.reduce([env["type_ord"], r, t]))
    assert np.allclose(value("x4 * x5", ["x1", "x2", "x3", "x4", "x5", "x6"],
                             {f"x{i + 1}": env[c] for i, c in enumerate(cols)}), r * t)

    rejected("max(rpm)", "one_arg_minmax")
    rejected("Min(torque_Nm)", "one_arg_minmax")
    rejected("Max(Abs(rpm - torque_Nm))", "one_arg_minmax")
    rejected("tool_wear_min ** 0.5", "bad_power")
    rejected("tool_wear_min**(1/2)", "bad_power")
    rejected("rpm**23", "bad_power")
    rejected("rpm ** -1", "bad_power")
    rejected("1 if type_ord == 1 else 0", "python_syntax")
    rejected("(rpm < 30) and (torque_Nm > 5)", "python_syntax")
    rejected("(rpm < 30) AND (torque_Nm > 5)", "python_syntax")
    rejected("(rpm < 30) & (torque_Nm > 5)", "python_syntax")
    rejected("rpm < 3 ? 1 : 0", "python_syntax")
    rejected("rpm == 3", "python_syntax")
    rejected("1 < rpm < 3", "bad_comparison")
    rejected("torque_nm / rpm", "unknown_name")
    rejected("Avg(rpm)", "unknown_name")
    rejected("rpm - mean(rpm)", "unknown_name")
    rejected("__import__('os').system('ls')", "bad_character")
    rejected("rpm.__class__", "bad_character")
    rejected("eval(rpm)", "unknown_name")
    rejected("lambda: rpm", "python_syntax")
    rejected("log(rpm, 10)", "bad_call")
    rejected("rpm - rpm", "constant_expression")
    rejected("3 * 4", "constant_expression")
    rejected("type_ord > 50", "constant_column")
    rejected("rpm +" * 50 + "rpm", "too_long")
    rejected("rpm ^ 2", "bad_character")
    rejected("", "empty")

    # The guide's reference parser as printed (used only for the "before" rate).
    frame = pd.DataFrame(env)
    assert guide_check("torque_Nm**2", cols, frame)[0]
    assert not guide_check("torque_Nm ** 2", cols, frame)[0]
    assert not guide_check("(rpm > 5) * (torque_Nm < 4)", cols, frame)[0]
    assert not guide_check("torque_Nm / tool_wear_min", cols, frame)[0]  # inf at wear 0
    print("self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--test", action="store_true", help="run the self-tests only")
    args = parser.parse_args()
    self_test()
    if not args.test:
        run()


if __name__ == "__main__":
    sys.exit(main())
