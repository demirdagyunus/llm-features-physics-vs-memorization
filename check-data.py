"""AI4I 2020 audit: mode inconsistencies, model matrix, and split files.

Run from ml-lab-009:

    python check-data.py

The seed count is locked at 20 (0-19). At n=64 the chance of drawing fewer
than 2 positives is high, so baseline runs start with this count.
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "data" / "ai4i2020.csv"
MODES_PATH = ROOT / "data" / "modes.csv"
MODELING_PATH = ROOT / "data" / "modeling.csv"
SPLITS_DIR = ROOT / "splits"
REPORT_PATH = ROOT / "reports" / "protocol.md"

TARGET = "Machine failure"
ID_COLUMNS = ["UDI", "Product ID"]
MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
PROCESS_MODES = ["TWF", "HDF", "PWF", "OSF"]
MODEL_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    TARGET,
]

N_SEEDS = 20
SEEDS = list(range(N_SEEDS))
FEWSHOT_SIZES = (64, 128, 256, 512)
TEST_SIZE = 0.30
TEST_SEED = 0
MIN_POSITIVES = 2
MAX_DRAWS = 10_000
AUDIT_COLUMNS = ["UDI", "Product ID", "Type", TARGET, *MODE_COLUMNS]


def load_raw() -> pd.DataFrame:
    frame = pd.read_csv(RAW_PATH)
    missing = [name for name in ID_COLUMNS + MODEL_COLUMNS + MODE_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    print(f"raw table: {frame.shape[0]} rows, {frame.shape[1]} columns")
    print(f"UDI is increasing: {bool(frame['UDI'].is_monotonic_increasing)}")
    print(f"null cells: {int(frame.isna().sum().sum())}")
    return frame


def _prob_fewer_than_two(size: int, positives: int, rows: int) -> float:
    probability = positives / rows

    def pmf(successes: int) -> float:
        return comb(size, successes) * probability**successes * (1.0 - probability) ** (size - successes)

    return pmf(0) + pmf(1)


def _print_frame(title: str, frame: pd.DataFrame) -> None:
    print(f"\n{title}")
    if frame.empty:
        print("(empty)")
        return
    print(frame.to_string(index=False))


def report_inconsistencies(frame: pd.DataFrame) -> dict[str, object]:
    mode_or = frame[MODE_COLUMNS].max(axis=1).astype(int)
    process_or = frame[PROCESS_MODES].max(axis=1).astype(int)
    target = frame[TARGET].astype(int)

    print("\n=== mode and target counts ===")
    print(frame[MODE_COLUMNS + [TARGET]].sum().to_string())

    _print_frame(
        "=== TWF|HDF|PWF|OSF|RNF vs Machine failure ===",
        pd.crosstab(mode_or, target, rownames=["mode_or"], colnames=["machine_failure"], margins=True),
    )
    _print_frame(
        "=== TWF|HDF|PWF|OSF vs Machine failure ===",
        pd.crosstab(process_or, target, rownames=["process_or"], colnames=["machine_failure"], margins=True),
    )
    _print_frame(
        "=== RNF vs Machine failure ===",
        pd.crosstab(frame["RNF"], target, rownames=["RNF"], colnames=["machine_failure"], margins=True),
    )

    mismatch = frame.loc[mode_or.to_numpy() != target.to_numpy(), AUDIT_COLUMNS].copy()
    rnf_rows = frame.loc[frame["RNF"] == 1, AUDIT_COLUMNS].copy()
    _print_frame(f"=== mismatched rows: {len(mismatch)} ===", mismatch)
    _print_frame(f"=== RNF rows: {len(rnf_rows)} ===", rnf_rows)
    if not mismatch.empty:
        combination_counts = mismatch[MODE_COLUMNS + [TARGET]].value_counts().rename("rows").reset_index()
        _print_frame("=== mode combinations on mismatched rows ===", combination_counts)

    return {
        "mode_counts": {name: int(frame[name].sum()) for name in MODE_COLUMNS},
        "n_failures": int(target.sum()),
        "or_mismatch": int(len(mismatch)),
        "process_or_mismatch": int((process_or.to_numpy() != target.to_numpy()).sum()),
        "mismatch": mismatch,
        "rnf_rows": rnf_rows,
    }


def write_tables(frame: pd.DataFrame) -> None:
    MODES_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame[ID_COLUMNS + MODE_COLUMNS + [TARGET]].to_csv(MODES_PATH, index=False)
    frame[MODEL_COLUMNS].to_csv(MODELING_PATH, index=False)
    print(f"\nmode table: {MODES_PATH.relative_to(ROOT)}")
    print(f"model input: {MODELING_PATH.relative_to(ROOT)}")
    print(f"columns dropped from the model input: {ID_COLUMNS + MODE_COLUMNS}")


def _sorted_ints(values: np.ndarray) -> list[int]:
    return [int(value) for value in np.sort(np.asarray(values))]


def _positive_count(indices: list[int], target: np.ndarray) -> int:
    return int(target[np.asarray(indices, dtype=int)].sum())


def make_stratified_split(target: np.ndarray) -> dict[str, object]:
    indices = np.arange(len(target))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=TEST_SEED,
        stratify=target,
    )
    train = _sorted_ints(train_idx)
    test = _sorted_ints(test_idx)
    return {
        "protocol": "stratified_holdout",
        "test_size": TEST_SIZE,
        "seed": TEST_SEED,
        "train_indices": train,
        "test_indices": test,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_positives": _positive_count(train, target),
        "test_positives": _positive_count(test, target),
    }


def make_fewshot(train_indices: list[int], target: np.ndarray) -> dict[str, object]:
    train = np.asarray(train_indices, dtype=int)
    by_n: dict[str, dict[str, object]] = {}
    for size in FEWSHOT_SIZES:
        cells: dict[str, object] = {}
        for seed in SEEDS:
            rng = np.random.default_rng([size, seed])
            chosen: np.ndarray | None = None
            draws = 0
            for draws in range(1, MAX_DRAWS + 1):
                candidate = rng.choice(train, size=size, replace=False)
                if int(target[candidate].sum()) >= MIN_POSITIVES:
                    chosen = candidate
                    break
            if chosen is None:
                raise RuntimeError(f"n={size} seed={seed} did not reach {MIN_POSITIVES} positives")
            indices = _sorted_ints(chosen)
            cells[str(seed)] = {
                "positives": _positive_count(indices, target),
                "draws": draws,
                "indices": indices,
            }
        by_n[str(size)] = cells
    return {
        "protocol": "fewshot_subsample",
        "source": "stratified_train",
        "sizes": list(FEWSHOT_SIZES),
        "seeds": SEEDS,
        "min_positives": MIN_POSITIVES,
        "rng": "numpy.random.default_rng([n, seed])",
        "index_order": "ascending",
        "nested": False,
        "by_n": by_n,
    }


def make_block_split(frame: pd.DataFrame, target: np.ndarray) -> dict[str, object]:
    order = np.argsort(frame["UDI"].to_numpy(), kind="mergesort")
    n_test = int(round(len(frame) * TEST_SIZE))
    n_train = len(frame) - n_test
    train = _sorted_ints(order[:n_train])
    test = _sorted_ints(order[n_train:])
    train_udis = frame["UDI"].to_numpy()[train]
    test_udis = frame["UDI"].to_numpy()[test]
    return {
        "protocol": "udi_block",
        "rule": "UDI order, first 70% train, last 30% test",
        "train_udi_inclusive": [int(train_udis.min()), int(train_udis.max())],
        "test_udi_inclusive": [int(test_udis.min()), int(test_udis.max())],
        "train_indices": train,
        "test_indices": test,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_positives": _positive_count(train, target),
        "test_positives": _positive_count(test, target),
    }


def make_shift_split(frame: pd.DataFrame, target: np.ndarray) -> dict[str, object]:
    types = frame["Type"].to_numpy()
    train = _sorted_ints(np.flatnonzero((types == "L") | (types == "M")))
    test = _sorted_ints(np.flatnonzero(types == "H"))
    return {
        "protocol": "shift_lm_to_h",
        "train_types": ["L", "M"],
        "test_types": ["H"],
        "train_indices": train,
        "test_indices": test,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_positives": _positive_count(train, target),
        "test_positives": _positive_count(test, target),
    }


def fewshot_summary(fewshot: dict[str, object], train_positives: int, train_rows: int) -> list[dict[str, float]]:
    by_n = fewshot["by_n"]
    if not isinstance(by_n, dict):
        raise TypeError("fewshot.by_n must be a dict")
    rows: list[dict[str, float]] = []
    for size in FEWSHOT_SIZES:
        cells = by_n[str(size)]
        if not isinstance(cells, dict):
            raise TypeError("fewshot cells must be a dict")
        positives = [int(cells[str(seed)]["positives"]) for seed in SEEDS]
        draws = [int(cells[str(seed)]["draws"]) for seed in SEEDS]
        rows.append(
            {
                "n": size,
                "mean_positives": float(np.mean(positives)),
                "min_positives": int(min(positives)),
                "max_positives": int(max(positives)),
                "std_positives": float(np.std(positives, ddof=1)),
                "mean_draws": float(np.mean(draws)),
                "max_draws": int(max(draws)),
                "expected_positives": size * train_positives / train_rows,
                "p_fewer_than_2": _prob_fewer_than_two(size, train_positives, train_rows),
            }
        )
    return rows


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _split_line(name: str, split: dict[str, object]) -> str:
    return (
        f"| {name} | {split['train_rows']} | {split['train_positives']} | "
        f"{split['test_rows']} | {split['test_positives']} |"
    )


def write_report(
    inconsistencies: dict[str, object],
    stratified: dict[str, object],
    block: dict[str, object],
    shift: dict[str, object],
    summary_rows: list[dict[str, float]],
) -> None:
    mismatch = inconsistencies["mismatch"]
    rnf_rows = inconsistencies["rnf_rows"]
    if not isinstance(mismatch, pd.DataFrame) or not isinstance(rnf_rows, pd.DataFrame):
        raise TypeError("inconsistency tables must be DataFrames")

    summary = [
        "| n | Expected positives | P(X<2) | Mean | Min | Max | Std | Mean draws |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        summary.append(
            f"| {row['n']} | {row['expected_positives']:.2f} | {row['p_fewer_than_2']:.3f} | "
            f"{row['mean_positives']:.2f} | {row['min_positives']} | {row['max_positives']} | "
            f"{row['std_positives']:.2f} | {row['mean_draws']:.2f} |"
        )
    mode_counts = inconsistencies["mode_counts"]
    if not isinstance(mode_counts, dict):
        raise TypeError("mode_counts must be a dict")
    count_lines = "\n".join(f"| {name} | {mode_counts[name]} |" for name in MODE_COLUMNS)
    mismatch_text = mismatch.to_string(index=False) if not mismatch.empty else "(none)"
    rnf_text = rnf_rows.to_string(index=False) if not rnf_rows.empty else "(none)"
    report = f"""# AI4I 2020 split protocol

The seed count is **{N_SEEDS}** (`0` through `{N_SEEDS - 1}`). Few-shot samples are drawn from the stratified training pool. Each `(n, seed)` pair has its own stream and contains at least {MIN_POSITIVES} positives.

## Mode counts

| Mode | Rows |
|---|---:|
{count_lines}
| Machine failure | {inconsistencies['n_failures']} |

Rows where the OR of the five modes differs from `Machine failure`: **{inconsistencies['or_mismatch']}**.
Rows where the OR of the process modes differs from the target: **{inconsistencies['process_or_mismatch']}**.

### Mismatched rows

```
{mismatch_text}
```

### RNF rows

```
{rnf_text}
```

## Splits

Indices are row positions in `data/modeling.csv`. Row order matches the raw file.

| Protocol | Train rows | Train failures | Test rows | Test failures |
|---|---:|---:|---:|---:|
{_split_line("Stratified 30%, seed " + str(TEST_SEED), stratified)}
{_split_line("UDI block, last 30%", block)}
{_split_line("L+M -> H", shift)}

{chr(10).join(summary)}
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"report: {REPORT_PATH.relative_to(ROOT)}")


def write_splits(
    inconsistencies: dict[str, object],
    stratified: dict[str, object],
    fewshot: dict[str, object],
    block: dict[str, object],
    shift: dict[str, object],
    summary_rows: list[dict[str, float]],
) -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(SPLITS_DIR / "stratified.json", stratified)
    _write_json(SPLITS_DIR / "fewshot.json", fewshot)
    _write_json(SPLITS_DIR / "block_udi.json", block)
    _write_json(SPLITS_DIR / "shift_lm_to_h.json", shift)
    pd.DataFrame(summary_rows).to_csv(SPLITS_DIR / "fewshot_summary.csv", index=False)
    manifest = {
        "seed_count": N_SEEDS,
        "seeds": SEEDS,
        "min_positives": MIN_POSITIVES,
        "dropped_from_model_input": ID_COLUMNS + MODE_COLUMNS,
        "model_columns": MODEL_COLUMNS,
        "or_mismatch": inconsistencies["or_mismatch"],
        "process_or_mismatch": inconsistencies["process_or_mismatch"],
        "fewshot_summary": summary_rows,
    }
    _write_json(SPLITS_DIR / "manifest.json", manifest)
    print(f"splits: {SPLITS_DIR.relative_to(ROOT)}")


def _assert_partition(train: list[int], test: list[int], n_rows: int) -> None:
    if set(train) & set(test):
        raise AssertionError("train and test indices overlap")
    if set(train) | set(test) != set(range(n_rows)):
        raise AssertionError("train and test indices do not cover every row")


def check_splits(frame: pd.DataFrame, target: np.ndarray) -> None:
    stratified = json.loads((SPLITS_DIR / "stratified.json").read_text(encoding="utf-8"))
    fewshot = json.loads((SPLITS_DIR / "fewshot.json").read_text(encoding="utf-8"))
    block = json.loads((SPLITS_DIR / "block_udi.json").read_text(encoding="utf-8"))
    shift = json.loads((SPLITS_DIR / "shift_lm_to_h.json").read_text(encoding="utf-8"))
    n_rows = len(frame)
    _assert_partition(stratified["train_indices"], stratified["test_indices"], n_rows)
    _assert_partition(block["train_indices"], block["test_indices"], n_rows)
    _assert_partition(shift["train_indices"], shift["test_indices"], n_rows)

    train_set = set(stratified["train_indices"])
    for size in FEWSHOT_SIZES:
        for seed in SEEDS:
            cell = fewshot["by_n"][str(size)][str(seed)]
            indices = cell["indices"]
            if len(indices) != size or len(set(indices)) != size:
                raise AssertionError(f"n={size} seed={seed} does not have {size} unique indices")
            if set(indices) - train_set:
                raise AssertionError(f"n={size} seed={seed} leaks outside the training pool")
            if _positive_count(indices, target) < MIN_POSITIVES:
                raise AssertionError(f"n={size} seed={seed} has fewer than {MIN_POSITIVES} positives")

    types = frame["Type"].to_numpy()
    shift_train = np.asarray(shift["train_indices"])
    shift_test = np.asarray(shift["test_indices"])
    if set(np.unique(types[shift_train])) != {"L", "M"}:
        raise AssertionError("shift train contains a type other than L or M")
    if set(np.unique(types[shift_test])) != {"H"}:
        raise AssertionError("shift test contains a type other than H")

    order = np.argsort(frame["UDI"].to_numpy(), kind="mergesort")
    n_test = int(round(n_rows * TEST_SIZE))
    if block["train_indices"] != _sorted_ints(order[:-n_test]):
        raise AssertionError("UDI block train does not match UDI order")
    if block["test_indices"] != _sorted_ints(order[-n_test:]):
        raise AssertionError("UDI block test does not match UDI order")


def print_split_summary(
    stratified: dict[str, object],
    block: dict[str, object],
    shift: dict[str, object],
    summary_rows: list[dict[str, float]],
) -> None:
    print("\n=== splits ===")
    for name, split in (("stratified", stratified), ("udi block", block), ("L+M -> H", shift)):
        print(
            f"{name}: train {split['train_rows']} ({split['train_positives']} failures), "
            f"test {split['test_rows']} ({split['test_positives']} failures)"
        )
    print("\n=== few-shot ===")
    for row in summary_rows:
        print(
            f"n={row['n']} mean positives={row['mean_positives']:.2f} "
            f"range={row['min_positives']}-{row['max_positives']} "
            f"P(X<2)={row['p_fewer_than_2']:.3f}"
        )


def main() -> None:
    frame = load_raw()
    inconsistencies = report_inconsistencies(frame)
    write_tables(frame)
    target = frame[TARGET].to_numpy(dtype=int)
    stratified = make_stratified_split(target)
    fewshot = make_fewshot(stratified["train_indices"], target)
    block = make_block_split(frame, target)
    shift = make_shift_split(frame, target)
    summary_rows = fewshot_summary(fewshot, int(stratified["train_positives"]), int(stratified["train_rows"]))
    write_splits(inconsistencies, stratified, fewshot, block, shift, summary_rows)
    write_report(inconsistencies, stratified, block, shift, summary_rows)
    check_splits(frame, target)
    print_split_summary(stratified, block, shift, summary_rows)


if __name__ == "__main__":
    main()
