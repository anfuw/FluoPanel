#!/usr/bin/env python3
# %% [markdown]
# # Channel quantification with nucleus-area filter, raw means, and sample-level log2 ratios
#
# This workflow analyses `interactive_quantification_results/*_analysis_results_processed.csv`
# files for PGC versus non-PGC nuclear channel levels after filtering out cells
# with small nucleus area.
#
# All user-editable settings are in the configuration block below. The rest of
# the workflow should run without manual edits when switching to another
# corrected channel column.

# %%
# =========================
# USER CONFIGURATION
# =========================

from pathlib import Path
import re

import numpy as np
import pandas as pd

INPUT_DIR = Path("interactive_quantification_results")
FILELIST_CSV = Path("filelist.csv")
SERIESLIST_CSV = Path("seg-processing/serieslist.csv")
OUTPUT_DIR = INPUT_DIR / "IBRE4_quantification_filter_nucleus_area_log2_outputs"

EXPERIMENT_BATCH = Path.cwd().name

CHANNEL_COL = "nucleus IBRE4 corrected"
CHANNEL_NAME = "IBRE4"

# Unnormalised nuclear mean-intensity column used only for the two raw sample
# means in each *_sample_level_diagnostic.csv output.
RAW_CHANNEL_COL = "nucleus IBRE4"

PGC_GATES = ["PGC", "Pluripotent"]

NUCLEUS_AREA_COL = "nucleus area"
MIN_NUCLEUS_AREA = 200

OVERWRITE_OUTPUTS = True

WRITE_CELL_LEVEL_GROUP_OUTPUTS = True
WRITE_SAMPLE_LEVEL_DIAGNOSTIC_OUTPUTS = True
WRITE_SAMPLE_LEVEL_PAIRED_OUTPUTS = True
WRITE_SAMPLE_LEVEL_RATIO_OUTPUTS = True

SAMPLE_AGGREGATION_METHOD = "mean"

# Optional exclusions. Examples:
# EXCLUDE_SAMPLES = [("BMP+_ctrl", "Series006"), "base-Series001"]
# EXCLUDE_PLANES = [(0, 0, 3)]  # file_id, series_id, plane_id
EXCLUDE_SAMPLES = []
EXCLUDE_PLANES = []

# %% [markdown]
# ## Helper functions

# %%
BASE_COLUMNS = [
    "group",
    "series",
    "file_id",
    "series_id",
    "plane_id",
    "cell id",
    NUCLEUS_AREA_COL,
    CHANNEL_COL,
    RAW_CHANNEL_COL,
]
SAMPLE_COLUMNS = ["group", "series", "file_id", "series_id"]
SAMPLE_PLANE_COLUMNS = ["file_id", "series_id", "plane_id"]


def drop_unnamed_columns(df):
    return df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")].copy()


def safe_name(value):
    text = str(value)
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", text).strip("_")


def value_column_label():
    return safe_name(CHANNEL_COL)


def raw_mean_col_names(gate):
    raw_label = safe_name(RAW_CHANNEL_COL)
    gate_label = safe_name(gate)
    return (
        f"{gate_label}_mean_raw_{raw_label}",
        f"non-{gate_label}_mean_raw_{raw_label}",
    )


def output_path(*parts):
    file_name = "_".join([safe_name(EXPERIMENT_BATCH), *[safe_name(part) for part in parts if part]])
    return OUTPUT_DIR / f"{file_name}.csv"


def write_csv(df, path):
    path = Path(path)
    if path.exists() and not OVERWRITE_OUTPUTS:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, na_rep="")
    return path


def to_binary(series, name):
    numeric = pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip().str.lower()
    out = pd.Series(pd.NA, index=series.index, dtype="Int64")
    out.loc[numeric.eq(1)] = 1
    out.loc[numeric.eq(0)] = 0
    out.loc[text.isin(["true", "t", "yes", "y"])] = 1
    out.loc[text.isin(["false", "f", "no", "n"])] = 0
    missing_tokens = text.isin(["", "nan", "none", "<na>"]) | series.isna()
    bad = out.isna() & ~missing_tokens
    if bad.any():
        examples = series.loc[bad].astype(str).drop_duplicates().head(10).tolist()
        raise ValueError(f"Column {name} contains non-boolean values: {examples}")
    return out


def apply_exclusions(df):
    out = df.copy()
    if EXCLUDE_SAMPLES:
        sample_mask = pd.Series(False, index=out.index)
        sample_label = out["group"].astype(str) + "-" + out["series"].astype(str)
        for item in EXCLUDE_SAMPLES:
            if isinstance(item, str):
                sample_mask |= sample_label.eq(item) | out["series"].astype(str).eq(item)
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                sample_mask |= out["group"].astype(str).eq(str(item[0])) & out["series"].astype(str).eq(str(item[1]))
            else:
                raise ValueError(f"Unsupported EXCLUDE_SAMPLES entry: {item}")
        out = out.loc[~sample_mask].copy()
    if EXCLUDE_PLANES:
        plane_mask = pd.Series(False, index=out.index)
        for item in EXCLUDE_PLANES:
            if isinstance(item, (tuple, list)) and len(item) == 3:
                file_id, series_id, plane_id = item
                plane_mask |= (
                    out["file_id"].astype(str).eq(str(file_id))
                    & out["series_id"].astype(str).eq(str(series_id))
                    & out["plane_id"].astype(str).eq(str(plane_id))
                )
            else:
                raise ValueError(f"Unsupported EXCLUDE_PLANES entry: {item}")
        out = out.loc[~plane_mask].copy()
    return out


def ordered_observed_groups(long_df, filelist):
    configured = filelist["group"].dropna().astype(str).drop_duplicates().tolist()
    observed = long_df["group"].dropna().astype(str).drop_duplicates().tolist()
    ordered = [group for group in configured if group in observed]
    ordered += sorted([group for group in observed if group not in ordered])
    return ordered

# %% [markdown]
# ## Load metadata and processed CSVs
#
# `filelist.csv` is treated as the group authority, and
# `seg-processing/serieslist.csv` is treated as the series authority.

# %%
def load_processed_cells():
    filelist = drop_unnamed_columns(pd.read_csv(FILELIST_CSV))
    serieslist = drop_unnamed_columns(pd.read_csv(SERIESLIST_CSV))

    required_filelist_cols = {"group", "file_id"}
    required_serieslist_cols = {"series", "series_id", "file_id"}
    missing_filelist = required_filelist_cols - set(filelist.columns)
    missing_serieslist = required_serieslist_cols - set(serieslist.columns)
    if missing_filelist:
        raise ValueError(f"filelist.csv is missing required columns: {sorted(missing_filelist)}")
    if missing_serieslist:
        raise ValueError(f"seg-processing/serieslist.csv is missing required columns: {sorted(missing_serieslist)}")

    expected_samples = serieslist.merge(
        filelist[["file_id", "group"]].drop_duplicates(),
        on="file_id",
        how="left",
    )
    expected_keys = expected_samples[["group", "series", "file_id", "series_id"]].drop_duplicates()

    processed_files = sorted(INPUT_DIR.glob("*_analysis_results_processed.csv"))
    if not processed_files:
        raise FileNotFoundError(f"No processed CSVs found in {INPUT_DIR}")

    required_columns = BASE_COLUMNS + PGC_GATES
    non_gate_columns = [f"non-{gate}" for gate in PGC_GATES]
    frames = []
    file_issues = []

    for path in processed_files:
        df = drop_unnamed_columns(pd.read_csv(path))
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            file_issues.append({"file": path.name, "missing_columns": missing})
            continue
        keep_columns = BASE_COLUMNS + PGC_GATES + [col for col in non_gate_columns if col in df.columns]
        frames.append(df.loc[:, keep_columns].copy())

    if file_issues:
        raise ValueError(pd.DataFrame(file_issues).to_string(index=False))

    long_df = pd.concat(frames, ignore_index=True)
    long_df = apply_exclusions(long_df)

    numeric_columns = [
        "file_id",
        "series_id",
        "plane_id",
        "cell id",
        NUCLEUS_AREA_COL,
        CHANNEL_COL,
        RAW_CHANNEL_COL,
    ]
    for col in numeric_columns:
        long_df[col] = pd.to_numeric(long_df[col], errors="coerce")

    pre_area_filter_n = len(long_df)
    area_keep = long_df[NUCLEUS_AREA_COL].ge(MIN_NUCLEUS_AREA)
    long_df = long_df.loc[area_keep].copy()
    removed_area_filter_n = pre_area_filter_n - len(long_df)
    if long_df.empty:
        raise ValueError(
            f"Nucleus-area filter removed all cells. "
            f"Lower MIN_NUCLEUS_AREA below {MIN_NUCLEUS_AREA} or inspect {NUCLEUS_AREA_COL}."
        )

    if long_df[CHANNEL_COL].isna().any():
        print(f"Warning: {long_df[CHANNEL_COL].isna().sum()} rows have missing {CHANNEL_COL}")
    if long_df[RAW_CHANNEL_COL].isna().any():
        print(f"Warning: {long_df[RAW_CHANNEL_COL].isna().sum()} rows have missing {RAW_CHANNEL_COL}")

    observed_keys = long_df[["group", "series", "file_id", "series_id"]].drop_duplicates()
    metadata_check = observed_keys.merge(
        expected_keys,
        on=["group", "series", "file_id", "series_id"],
        how="left",
        indicator=True,
    )
    missing_metadata = metadata_check.loc[metadata_check["_merge"].ne("both")]
    if not missing_metadata.empty:
        raise ValueError(
            "Some processed CSV sample IDs do not match filelist.csv/serieslist.csv:\n"
            + missing_metadata.drop(columns=["_merge"]).to_string(index=False)
        )

    print(f"Found {len(processed_files)} processed CSV files")
    print("Groups from filelist.csv:", filelist["group"].dropna().astype(str).drop_duplicates().tolist())
    print(
        f"Nucleus-area filter kept {len(long_df):,} / {pre_area_filter_n:,} cells "
        f"with {NUCLEUS_AREA_COL} >= {MIN_NUCLEUS_AREA}; removed {removed_area_filter_n:,} cells"
    )
    print(f"Loaded {len(long_df):,} cells after optional exclusions and nucleus-area filtering")

    return long_df, filelist

# %% [markdown]
# ## Standardize PGC and non-PGC gate columns

# %%
def standardize_gate_columns(long_df):
    long_df = long_df.copy()
    gate_summary_rows = []

    for gate in PGC_GATES:
        non_gate = f"non-{gate}"
        long_df[gate] = to_binary(long_df[gate], gate).fillna(0).astype(int)
        if non_gate in long_df.columns:
            converted_non_gate = to_binary(long_df[non_gate], non_gate)
            inferred_rows = converted_non_gate.isna()
            converted_non_gate = converted_non_gate.fillna(0).astype(int)
            converted_non_gate.loc[inferred_rows] = 1 - long_df.loc[inferred_rows, gate]
            long_df[non_gate] = converted_non_gate.astype(int)
        else:
            long_df[non_gate] = 1 - long_df[gate]

        overlap = long_df[gate].eq(1) & long_df[non_gate].eq(1)
        if overlap.any():
            raise ValueError(f"{gate} and {non_gate} overlap in {int(overlap.sum())} rows")

        unassigned = long_df[gate].eq(0) & long_df[non_gate].eq(0)
        gate_summary_rows.append(
            {
                "gate": gate,
                "non_gate": non_gate,
                "PGC_cells": int(long_df[gate].sum()),
                "non_PGC_cells": int(long_df[non_gate].sum()),
                "unassigned_cells": int(unassigned.sum()),
            }
        )

    gate_summary = pd.DataFrame(gate_summary_rows)
    return long_df, gate_summary

# %% [markdown]
# ## Build cell-level and sample-level comparison tables
#
# For each PGC gate, the denominator for the normalized cell value is calculated
# separately within each `(file_id, series_id, plane_id)` from the matching
# non-PGC class:
#
# `mean(non-PGC channel value in the same file_id, series_id, plane_id)`

# %%
def ratio_col_name():
    return f"{safe_name(CHANNEL_NAME)}_ratio_to_mean_nonPGC_same_sample_plane"


def denominator_col_name():
    return f"mean_nonPGC_{safe_name(CHANNEL_NAME)}_same_sample_plane"


def build_gate_cell_table(source_df, gate):
    non_gate = f"non-{gate}"
    ratio_col = ratio_col_name()
    denominator_col = denominator_col_name()
    denominator_n_col = "nonPGC_n_for_denominator"

    work = source_df.copy()
    work["PGC_gate"] = gate
    work["cell_class"] = pd.NA
    work.loc[work[gate].eq(1), "cell_class"] = "PGC"
    work.loc[work[non_gate].eq(1), "cell_class"] = "non-PGC"
    work = work.loc[work["cell_class"].notna()].copy()
    work = work.loc[work[CHANNEL_COL].notna()].copy()

    denominator = (
        work.loc[work["cell_class"].eq("non-PGC")]
        .groupby(SAMPLE_PLANE_COLUMNS, dropna=False)[CHANNEL_COL]
        .agg(**{denominator_col: "mean", denominator_n_col: "count"})
        .reset_index()
    )
    work = work.merge(denominator, on=SAMPLE_PLANE_COLUMNS, how="left")
    work[ratio_col] = work[CHANNEL_COL] / work[denominator_col]
    invalid_denominator = work[denominator_col].isna() | work[denominator_col].le(0)
    work.loc[invalid_denominator, ratio_col] = pd.NA

    return work.sort_values(
        ["group", "file_id", "series_id", "series", "plane_id", "cell id"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_cell_level_pair_table(gate_table, group):
    ratio_col = ratio_col_name()
    channel_label = value_column_label()
    group_table = gate_table.loc[gate_table["group"].astype(str).eq(str(group))]
    pgc = group_table.loc[group_table["cell_class"].eq("PGC")].reset_index(drop=True)
    non_pgc = group_table.loc[group_table["cell_class"].eq("non-PGC")].reset_index(drop=True)

    return pd.concat(
        [
            pgc[CHANNEL_COL].rename(f"PGC_{channel_label}"),
            non_pgc[CHANNEL_COL].rename(f"non-PGC_{channel_label}"),
            pgc[ratio_col].rename(f"PGC_{ratio_col}"),
            non_pgc[ratio_col].rename(f"non-PGC_{ratio_col}"),
        ],
        axis=1,
    )


def build_sample_summary(gate_table, gate):
    ratio_col = ratio_col_name()
    raw_gate_mean_col, raw_non_gate_mean_col = raw_mean_col_names(gate)
    sample_means = (
        gate_table.groupby(SAMPLE_COLUMNS + ["cell_class"], dropna=False)[ratio_col]
        .agg(SAMPLE_AGGREGATION_METHOD)
        .unstack("cell_class")
        .reset_index()
    )
    sample_counts = (
        gate_table.groupby(SAMPLE_COLUMNS + ["cell_class"], dropna=False)
        .size()
        .unstack("cell_class", fill_value=0)
        .reset_index()
        .rename(columns={"PGC": "PGC_n", "non-PGC": "non-PGC_n"})
    )
    raw_sample_means = (
        gate_table.groupby(SAMPLE_COLUMNS + ["cell_class"], dropna=False)[RAW_CHANNEL_COL]
        .mean()
        .unstack("cell_class")
        .reset_index()
        .rename(columns={"PGC": raw_gate_mean_col, "non-PGC": raw_non_gate_mean_col})
    )
    sample_summary = (
        sample_means
        .merge(sample_counts, on=SAMPLE_COLUMNS, how="left")
        .merge(raw_sample_means, on=SAMPLE_COLUMNS, how="left")
    )
    for column in ["PGC", "non-PGC"]:
        if column not in sample_summary.columns:
            sample_summary[column] = pd.NA
    for column in [raw_gate_mean_col, raw_non_gate_mean_col]:
        if column not in sample_summary.columns:
            sample_summary[column] = pd.NA
    for column in ["PGC_n", "non-PGC_n"]:
        if column not in sample_summary.columns:
            sample_summary[column] = 0
        sample_summary[column] = sample_summary[column].fillna(0).astype(int)
    sample_summary[f"{safe_name(CHANNEL_NAME)}_PGC_to_nonPGC_ratio"] = sample_summary["PGC"] / sample_summary["non-PGC"]
    ratio_col = f"{safe_name(CHANNEL_NAME)}_PGC_to_nonPGC_ratio"
    sample_summary[ratio_col] = sample_summary[ratio_col].replace([float("inf"), -float("inf")], pd.NA)
    sample_summary["include_in_sample_level_outputs"] = (
        sample_summary["PGC_n"].gt(0)
        & sample_summary["non-PGC_n"].gt(0)
        & sample_summary["PGC"].notna()
        & sample_summary["non-PGC"].notna()
        & sample_summary[ratio_col].notna()
    )

    def drop_reason(row):
        reasons = []
        if row["PGC_n"] <= 0:
            reasons.append("no_PGC_cells")
        if row["non-PGC_n"] <= 0:
            reasons.append("no_non_PGC_cells")
        if pd.isna(row["PGC"]):
            reasons.append("missing_PGC_mean")
        if pd.isna(row["non-PGC"]):
            reasons.append("missing_non_PGC_mean")
        if pd.isna(row[ratio_col]):
            reasons.append("missing_ratio")
        return ";".join(reasons) if reasons else "included"

    sample_summary["sample_level_drop_reason"] = sample_summary.apply(drop_reason, axis=1)
    ordered_cols = SAMPLE_COLUMNS + [
        "PGC_n",
        "non-PGC_n",
        raw_gate_mean_col,
        raw_non_gate_mean_col,
        "PGC",
        "non-PGC",
        ratio_col,
        "include_in_sample_level_outputs",
        "sample_level_drop_reason",
    ]
    return sample_summary.loc[:, ordered_cols].sort_values(["group", "file_id", "series_id", "series"], kind="mergesort").reset_index(drop=True)


def build_sample_level_paired_table(sample_summary, groups):
    ratio_col = f"{safe_name(CHANNEL_NAME)}_PGC_to_nonPGC_ratio"
    log2_ratio_label = f"log2_{safe_name(CHANNEL_NAME)}_PGC_to_nonPGC_ratio"
    columns = []

    for group in groups:
        group_summary = sample_summary.loc[
            sample_summary["group"].astype(str).eq(str(group))
        ].reset_index(drop=True)

        group_ratio = pd.to_numeric(group_summary[ratio_col], errors="coerce")
        nonpositive_ratio = group_ratio.notna() & group_ratio.le(0)
        if nonpositive_ratio.any():
            affected_samples = group_summary.loc[
                nonpositive_ratio, ["group", "series", "file_id", "series_id"]
            ]
            raise ValueError(
                f"Cannot calculate log2 for non-positive {ratio_col} values:\n"
                + affected_samples.to_string(index=False)
            )

        columns.extend(
            [
                group_summary["PGC"].rename(f"PGC({group})"),
                group_summary["non-PGC"].rename(f"non-PGC({group})"),
                np.log2(group_ratio).rename(f"{log2_ratio_label}({group})"),
            ]
        )

    return pd.concat(columns, axis=1)


def build_sample_level_ratio_table(sample_summary, groups):
    ratio_col = f"{safe_name(CHANNEL_NAME)}_PGC_to_nonPGC_ratio"
    columns = []
    for group in groups:
        group_summary = sample_summary.loc[sample_summary["group"].astype(str).eq(str(group))].reset_index(drop=True)
        columns.append(group_summary[ratio_col].rename(f"{CHANNEL_NAME} ratio({group})"))
    return pd.concat(columns, axis=1)

# %% [markdown]
# ## Write outputs
#
# Outputs are written directly into `OUTPUT_DIR`; rerunning the workflow
# overwrites previous notebook-generated CSVs when `OVERWRITE_OUTPUTS = True`.

# %%
def write_outputs(long_df, filelist):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    groups = ordered_observed_groups(long_df, filelist)
    written_paths = []

    for gate in PGC_GATES:
        gate_table = build_gate_cell_table(long_df, gate)

        if WRITE_CELL_LEVEL_GROUP_OUTPUTS:
            for group in groups:
                wide = build_cell_level_pair_table(gate_table, group)
                path = output_path(group, gate, CHANNEL_NAME, "PGC_vs_nonPGC")
                written_paths.append(write_csv(wide, path))

        sample_summary = build_sample_summary(gate_table, gate)
        valid_sample_summary = sample_summary.loc[sample_summary["include_in_sample_level_outputs"]].copy()

        if WRITE_SAMPLE_LEVEL_DIAGNOSTIC_OUTPUTS:
            diagnostic_path = output_path(gate, CHANNEL_NAME, "sample_level_diagnostic")
            written_paths.append(write_csv(sample_summary, diagnostic_path))

        if WRITE_SAMPLE_LEVEL_PAIRED_OUTPUTS:
            paired = build_sample_level_paired_table(valid_sample_summary, groups)
            path = output_path(gate, CHANNEL_NAME, "sample_level_PGC_vs_nonPGC")
            written_paths.append(write_csv(paired, path))

        if WRITE_SAMPLE_LEVEL_RATIO_OUTPUTS:
            ratio = build_sample_level_ratio_table(valid_sample_summary, groups)
            path = output_path(gate, CHANNEL_NAME, "sample_level_PGC_to_nonPGC_ratio")
            written_paths.append(write_csv(ratio, path))

    print("Wrote output CSVs:")
    for path in written_paths:
        print(f"- {path}")
    return written_paths


def main():
    long_df, filelist = load_processed_cells()
    long_df, gate_summary = standardize_gate_columns(long_df)
    print(gate_summary.to_string(index=False))
    return write_outputs(long_df, filelist)


if __name__ == "__main__":
    main()
