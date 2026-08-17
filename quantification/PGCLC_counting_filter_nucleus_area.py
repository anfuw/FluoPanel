# PGCLC counting

from pathlib import Path
import re
import numpy as np
import pandas as pd

RESULTS_DIR = Path("interactive_quantification_results")
FILELIST_CSV = Path("filelist.csv")
SUMMARY_DIR = Path("./PGC_counting_summary")
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_SUFFIX = "_analysis_results.csv"
PROCESSED_SUFFIX = "_analysis_results_processed.csv"
ANALYSIS_NAME_RE = re.compile(
    r"^(?P<group>.+)-(?P<series>[^-]+)_analysis_results(?:_processed)?\.csv$"
)

def original_analysis_files():
    files = sorted(RESULTS_DIR.glob(f"*{ORIGINAL_SUFFIX}"))
    return [path for path in files if not path.name.endswith(PROCESSED_SUFFIX)]

def processed_analysis_files():
    return sorted(RESULTS_DIR.glob(f"*{PROCESSED_SUFFIX}"))

def parse_analysis_filename(path):
    match = ANALYSIS_NAME_RE.match(path.name)
    if not match:
        return None, None
    return match.group("group"), match.group("series")

def safe_filename(value):
    value = str(value)
    return re.sub(r"[\\/:*?\"<>|]+", "_", value).strip()

def one_unique_value(series):
    values = series.dropna().astype(str).unique()
    if len(values) == 1:
        return values[0]
    return None

def group_series_sample_from_df(path, df):
    file_group, file_series = parse_analysis_filename(path)
    table_group = one_unique_value(df["group"]) if "group" in df.columns else None
    table_series = one_unique_value(df["series"]) if "series" in df.columns else None

    if file_group and table_group and file_group != table_group:
        print(f"Warning: filename group {file_group!r} differs from table group {table_group!r} in {path.name}")
    if file_series and table_series and file_series != table_series:
        print(f"Warning: filename series {file_series!r} differs from table series {table_series!r} in {path.name}")

    group = table_group or file_group or "unknown_group"
    series = table_series or file_series or path.stem
    sample = f"{group}-{series}"
    return group, series, sample

TRUE_STRINGS = {"1", "true", "t", "yes", "y"}

def truthy_series(series):
    numeric = pd.to_numeric(series, errors="coerce")
    text = series.astype(str).str.strip().str.lower()
    return numeric.eq(1) | text.isin(TRUE_STRINGS)

def build_gate(df, positive_columns=(), negative_columns=()):
    positive_columns = list(positive_columns)
    negative_columns = list(negative_columns)
    missing = [col for col in positive_columns + negative_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing gate column(s): {missing}. Available columns: {list(df.columns)}")

    mask = pd.Series(True, index=df.index)
    for col in positive_columns:
        mask &= truthy_series(df[col])
    for col in negative_columns:
        mask &= ~truthy_series(df[col])
    return mask.astype("int8")

def count_positive(series):
    return int(truthy_series(series).sum())

## Inspect inputs
analysis_files = original_analysis_files()
if not analysis_files:
    raise FileNotFoundError(f"No files found in {RESULTS_DIR} matching *{ORIGINAL_SUFFIX}")

if FILELIST_CSV.exists():
    filelist = pd.read_csv(FILELIST_CSV)
    filelist_groups = filelist["group"].dropna().astype(str).unique().tolist()
else:
    filelist = pd.DataFrame()
    filelist_groups = []

rows = []
for path in analysis_files:
    preview = pd.read_csv(path, nrows=1)
    group, series, sample = group_series_sample_from_df(path, preview)
    rows.append({"sample": sample, "group": group, "series": series, "file": path.name})

input_table = pd.DataFrame(rows).sort_values(["group", "series"], kind="stable")
print(input_table)

print("Groups from filelist.csv:", filelist_groups)
print("Groups from analysis files:", input_table["group"].drop_duplicates().tolist())
print("\nAvailable columns in the first analysis file:")
first_columns = pd.read_csv(analysis_files[0], nrows=0).columns.tolist()
print("\n".join(first_columns))


## Filter by nucleus area and append a PGC gate to processed copies
# User customisation point: set nucleus-area filtering and define PGC for this experiment.

NUCLEUS_AREA_COLUMN = "nucleus area"
MIN_NUCLEUS_AREA = 400

PGC_COLUMN = "PGC_OBNA"
PGC_POSITIVE_MARKERS = ["AP2g+", "Oct4+", "Nanog+", "Blimp1+"]
PGC_NEGATIVE_MARKERS = []

written = []
for in_path in original_analysis_files():
    df = pd.read_csv(in_path)
    if NUCLEUS_AREA_COLUMN not in df.columns:
        raise KeyError(f"{in_path.name} is missing {NUCLEUS_AREA_COLUMN!r}. Available columns: {list(df.columns)}")

    n_before = len(df)
    nucleus_area = pd.to_numeric(df[NUCLEUS_AREA_COLUMN], errors="coerce")
    df = df[nucleus_area >= MIN_NUCLEUS_AREA].copy()
    n_removed = n_before - len(df)

    df[PGC_COLUMN] = build_gate(
        df,
        positive_columns=PGC_POSITIVE_MARKERS,
        negative_columns=PGC_NEGATIVE_MARKERS,
    )
    out_path = in_path.with_name(f"{in_path.stem}_processed.csv")
    df.to_csv(out_path, index=False)
    written.append({"file": out_path.name, "kept_cells": int(len(df)), "removed_cells": int(n_removed)})

written_table = pd.DataFrame(written)
print(written_table)
print(
    f"Wrote {len(written)} processed files with {PGC_COLUMN!r} "
    f"after filtering {NUCLEUS_AREA_COLUMN!r} >= {MIN_NUCLEUS_AREA}."
)
print("Total removed cells:", int(written_table["removed_cells"].sum()) if not written_table.empty else 0)

## Append a sequential gate
# User customisation point: duplicate/edit this block for another sequential gate.
NEW_GATE_COLUMN = "PGC_ONB"
NEW_GATE_POSITIVE_MARKERS = ["Oct4+", "Nanog+", "Blimp1+"]
NEW_GATE_NEGATIVE_MARKERS = ["AP2g+"]

processed_files = processed_analysis_files()
if not processed_files:
    raise FileNotFoundError("No processed files found. Run the PGC gate cell first.")

updated = []
for path in processed_files:
    df = pd.read_csv(path)
    df[NEW_GATE_COLUMN] = build_gate(
        df,
        positive_columns=NEW_GATE_POSITIVE_MARKERS,
        negative_columns=NEW_GATE_NEGATIVE_MARKERS,
    )
    df.to_csv(path, index=False)
    updated.append(path)

print(f"Updated {len(updated)} processed files with {NEW_GATE_COLUMN!r}.")

# User customisation point: duplicate/edit this block for another sequential gate.
NEW_GATE_COLUMN = "PGC_ONA"
NEW_GATE_POSITIVE_MARKERS = ["Oct4+", "Nanog+", "AP2g+"]
NEW_GATE_NEGATIVE_MARKERS = []

processed_files = processed_analysis_files()
if not processed_files:
    raise FileNotFoundError("No processed files found. Run the PGC gate cell first.")

updated = []
for path in processed_files:
    df = pd.read_csv(path)
    df[NEW_GATE_COLUMN] = build_gate(
        df,
        positive_columns=NEW_GATE_POSITIVE_MARKERS,
        negative_columns=NEW_GATE_NEGATIVE_MARKERS,
    )
    df.to_csv(path, index=False)
    updated.append(path)

print(f"Updated {len(updated)} processed files with {NEW_GATE_COLUMN!r}.")

# User customisation point: duplicate/edit this block for another sequential gate.
NEW_GATE_COLUMN = "Pluripotent"
NEW_GATE_POSITIVE_MARKERS = ["Oct4+", "Nanog+"]
NEW_GATE_NEGATIVE_MARKERS = []

processed_files = processed_analysis_files()
if not processed_files:
    raise FileNotFoundError("No processed files found. Run the PGC gate cell first.")

updated = []
for path in processed_files:
    df = pd.read_csv(path)
    df[NEW_GATE_COLUMN] = build_gate(
        df,
        positive_columns=NEW_GATE_POSITIVE_MARKERS,
        negative_columns=NEW_GATE_NEGATIVE_MARKERS,
    )
    df.to_csv(path, index=False)
    updated.append(path)

print(f"Updated {len(updated)} processed files with {NEW_GATE_COLUMN!r}.")

# User customisation point: duplicate/edit this block for another sequential gate.
NEW_GATE_COLUMN = "non-PGC_OBNA"
NEW_GATE_POSITIVE_MARKERS = []
NEW_GATE_NEGATIVE_MARKERS = ["PGC_OBNA"]

processed_files = processed_analysis_files()
if not processed_files:
    raise FileNotFoundError("No processed files found. Run the PGC gate cell first.")

updated = []
for path in processed_files:
    df = pd.read_csv(path)
    df[NEW_GATE_COLUMN] = build_gate(
        df,
        positive_columns=NEW_GATE_POSITIVE_MARKERS,
        negative_columns=NEW_GATE_NEGATIVE_MARKERS,
    )
    df.to_csv(path, index=False)
    updated.append(path)

print(f"Updated {len(updated)} processed files with {NEW_GATE_COLUMN!r}.")

# User customisation point: duplicate/edit this block for another sequential gate.
NEW_GATE_COLUMN = "non-PGC_ONB"
NEW_GATE_POSITIVE_MARKERS = []
NEW_GATE_NEGATIVE_MARKERS = ["PGC_ONB"]

processed_files = processed_analysis_files()
if not processed_files:
    raise FileNotFoundError("No processed files found. Run the PGC gate cell first.")

updated = []
for path in processed_files:
    df = pd.read_csv(path)
    df[NEW_GATE_COLUMN] = build_gate(
        df,
        positive_columns=NEW_GATE_POSITIVE_MARKERS,
        negative_columns=NEW_GATE_NEGATIVE_MARKERS,
    )
    df.to_csv(path, index=False)
    updated.append(path)

print(f"Updated {len(updated)} processed files with {NEW_GATE_COLUMN!r}.")
# User customisation point: duplicate/edit this block for another sequential gate.
NEW_GATE_COLUMN = "non-PGC_ONA"
NEW_GATE_POSITIVE_MARKERS = []
NEW_GATE_NEGATIVE_MARKERS = ["PGC_ONA"]

processed_files = processed_analysis_files()
if not processed_files:
    raise FileNotFoundError("No processed files found. Run the PGC gate cell first.")

updated = []
for path in processed_files:
    df = pd.read_csv(path)
    df[NEW_GATE_COLUMN] = build_gate(
        df,
        positive_columns=NEW_GATE_POSITIVE_MARKERS,
        negative_columns=NEW_GATE_NEGATIVE_MARKERS,
    )
    df.to_csv(path, index=False)
    updated.append(path)

print(f"Updated {len(updated)} processed files with {NEW_GATE_COLUMN!r}.")

## Summarise counts by experimental group
# User customisation point: choose columns to count and convert to percentages.
COUNT_COLUMNS = ["Blimp1+", "PGC_OBNA", "PGC_ONA","PGC_ONB", "Pluripotent"]

processed_files = processed_analysis_files()
if not processed_files:
    raise FileNotFoundError("No processed files found. Run the gate cells first.")

summary_rows = {}
for path in processed_files:
    df = pd.read_csv(path)
    group, series, sample = group_series_sample_from_df(path, df)
    missing = [col for col in COUNT_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(f"{path.name} is missing count column(s): {missing}")

    row = {"total": int(len(df)), "group": group}
    for col in COUNT_COLUMNS:
        row[col] = count_positive(df[col])
    for col in COUNT_COLUMNS:
        row[f"%{col}"] = (row[col] / row["total"] * 100) if row["total"] else np.nan

    if sample in summary_rows:
        raise ValueError(f"Duplicate sample name {sample!r}. Check file names and group/series columns.")
    summary_rows[sample] = row

summary_all = pd.DataFrame.from_dict(summary_rows, orient="index")
summary_all.index.name = "sample"
ordered_columns = ["total", "group", *COUNT_COLUMNS, *[f"%{col}" for col in COUNT_COLUMNS]]
summary_all = summary_all[ordered_columns]

summary_out_path = SUMMARY_DIR / "PGC_number.csv"
summary_all.to_csv(summary_out_path, na_rep="")
print(f"Wrote stacked summary file: {summary_out_path}")

written_summary_files = []
for group, group_df in summary_all.groupby("group", sort=True):
    out_path = SUMMARY_DIR / f"{safe_filename(group)}_PGC_number.csv"
    group_df.sort_index().to_csv(out_path, na_rep="")
    written_summary_files.append(out_path)

print("Wrote summary files:")
for path in written_summary_files:
    print(path)
    
## Normalise summary percentage columns to a control group
# User customisation point: choose measurements and control group.
# Use percent columns here so the raw/non-normalised values are % of total cells.
NORMALISE_COLUMNS = ["%Blimp1+", "%PGC_OBNA", "%PGC_ONA", "%PGC_ONB", "%Pluripotent"]
CONTROL_GROUP = "BMP+"

summary_paths = sorted(SUMMARY_DIR.glob("*_PGC_number.csv"))
if not summary_paths:
    raise FileNotFoundError("No <group>_PGC_number.csv files found. Run the summary cell first.")

summary_frames = []
for path in summary_paths:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df.index.name = "sample"
    summary_frames.append(df)

combined_summary = pd.concat(summary_frames, axis=0)

if "group" not in combined_summary.columns:
    raise KeyError("The summary CSVs must contain a 'group' column.")

if isinstance(NORMALISE_COLUMNS, str):
    NORMALISE_COLUMNS = [NORMALISE_COLUMNS]

missing_columns = [col for col in NORMALISE_COLUMNS if col not in combined_summary.columns]
if missing_columns:
    raise KeyError(
        f"These NORMALISE_COLUMNS were not found: {missing_columns}. "
        f"Available columns: {list(combined_summary.columns)}"
    )

control_mask = combined_summary["group"].astype(str).eq(str(CONTROL_GROUP))
if not control_mask.any():
    available_groups = combined_summary["group"].dropna().astype(str).unique().tolist()
    raise ValueError(f"CONTROL_GROUP {CONTROL_GROUP!r} not found. Available groups: {available_groups}")

normalised = pd.DataFrame(
    {"group": combined_summary["group"].astype(str)},
    index=combined_summary.index,
)

control_means = {}

for column in NORMALISE_COLUMNS:
    values = pd.to_numeric(combined_summary[column], errors="coerce")
    control_mean = values[control_mask].mean()

    if pd.isna(control_mean) or control_mean == 0:
        raise ValueError(
            f"Control mean for {column!r} in {CONTROL_GROUP!r} is {control_mean}."
        )

    normalised_column = f"{column}_normalised_to_{safe_filename(CONTROL_GROUP)}_mean"

    normalised[column] = values
    normalised[normalised_column] = values / control_mean
    control_means[column] = control_mean

normalised.index.name = "sample"

out_path = SUMMARY_DIR / "PGC_number_normalised.csv"
normalised.to_csv(out_path, na_rep="")

split_paths = []
for group, group_df in normalised.groupby("group", sort=True):
    group_out_path = SUMMARY_DIR / f"{safe_filename(group)}_PGC_number_normalised.csv"
    group_df.sort_index().to_csv(group_out_path, na_rep="")
    split_paths.append(group_out_path)


for column, mean_value in control_means.items():
    print(f"Control mean for {column}: {mean_value}")

print(f"Wrote stacked normalised file: {out_path}")
print("Wrote split normalised files:")
for path in split_paths:
    print(path)