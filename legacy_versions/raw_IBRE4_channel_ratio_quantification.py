#!/usr/bin/env python3
# %% [markdown]
# # Raw per-nucleus ratios from a configurable channel of interest
#
# This workflow reads accepted
# `interactive_quantification_results/*_analysis_results_processed.csv` files.
# It calculates raw channel-of-interest/other-channel ratios for every nucleus
# without using any gate for inclusion, then writes:
#
# - one appended per-nucleus CSV per experimental group;
# - one sample-level summary CSV per experimental group; and
# - one saturation-status CSV covering sample, group, and overall scopes.
#
# The primary sample endpoint for each marker is:
#
# `mean(per-nucleus raw channel-of-interest/other-channel ratio)`
#
# Its statistical-scale companion is:
#
# `log2(mean(per-nucleus raw channel-of-interest/other-channel ratio))`
#
# Per-nucleus log2 ratios are intentionally not written because they are not
# used to construct this endpoint.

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

# Change only this value to use another raw nuclear channel of interest, for
# example "Otx2". This channel is the numerator of every calculated ratio.
# Ratio column names change with it. The output directory also changes
# automatically when OUTPUT_DIR is None.
CHANNEL_OF_INTEREST = "IBRE4"

# None means: use every available raw nuclear intensity channel as a denominator
# except the channel of interest and channels listed in
# EXCLUDE_COMPARISON_CHANNELS.
# Alternatively, supply an explicit list such as ["Oct4", "Nanog", "Otx2"].
COMPARISON_CHANNELS = None
EXCLUDE_COMPARISON_CHANNELS = ["DAPI"]

NUCLEUS_AREA_COL = "nucleus area"
MIN_NUCLEUS_AREA = 200
SATURATION_VALUE = 255.0

# None creates a channel-of-interest-specific directory under INPUT_DIR.
OUTPUT_DIR = "raw_ratios_to_IBRE4"

# False protects existing result files from accidental replacement.
OVERWRITE_OUTPUTS = False


# %% [markdown]
# ## Constants and small helpers

# %%
SAMPLE_COLUMNS = ["group", "series", "file_id", "series_id"]
CELL_KEY_COLUMNS = SAMPLE_COLUMNS + ["plane_id", "cell id"]

NON_GATE_COLUMNS = {
    "group",
    "series",
    "file_id",
    "series_id",
    "plane_id",
    "cell id",
    "Centroid_Z",
    "Centroid_X",
    "Centroid_Y",
    "nucleus_label_area_pixels",
    "DAPI_baseline",
    "mean_DAPI_this_plane",
    "DAPI_correction_factor",
}


def drop_unnamed_columns(df):
    return df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")].copy()


def safe_name(value):
    text = str(value)
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", text).strip("_")


def configured_output_dir():
    if OUTPUT_DIR is not None:
        return Path(OUTPUT_DIR)
    return INPUT_DIR / (
        f"raw_nucleus_ratios_from_{safe_name(CHANNEL_OF_INTEREST)}_outputs"
    )


def raw_nucleus_col(channel):
    return f"nucleus {channel}"


def ratio_col_name(comparison_channel):
    return (
        f"{safe_name(CHANNEL_OF_INTEREST)}_to_"
        f"{safe_name(comparison_channel)}_raw_ratio"
    )


def mean_raw_col_name(channel):
    return f"mean_raw_nucleus_{safe_name(channel)}"


def mean_ratio_col_name(comparison_channel):
    return f"mean_per_nucleus_{ratio_col_name(comparison_channel)}"


def log2_mean_ratio_col_name(comparison_channel):
    return f"log2_{mean_ratio_col_name(comparison_channel)}"


def write_csv(df, path):
    path = Path(path)
    if path.exists() and not OVERWRITE_OUTPUTS:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, na_rep="")
    return path


def require_columns(df, required, source_name):
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: {missing}"
        )


def require_one_value(df, column, source_name):
    values = df[column].dropna().drop_duplicates().tolist()
    if len(values) != 1:
        raise ValueError(
            f"{source_name} must contain exactly one non-missing {column!r} "
            f"value; found {values[:10]}"
        )
    return values[0]


def convert_required_numeric(df, columns, source_name):
    out = df.copy()
    for column in columns:
        try:
            out[column] = pd.to_numeric(out[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{source_name} contains a non-numeric value in {column!r}"
            ) from exc
        if out[column].isna().any():
            raise ValueError(
                f"{source_name} contains {int(out[column].isna().sum())} "
                f"missing values in required numeric column {column!r}"
            )
    return out


def raw_nucleus_channels(columns):
    channels = []
    for column in columns:
        text = str(column)
        if not text.startswith("nucleus "):
            continue
        if text == NUCLEUS_AREA_COL or text.endswith(" corrected"):
            continue
        channels.append(text.removeprefix("nucleus "))
    return channels


def is_binary_annotation(series):
    nonmissing = series.dropna()
    if nonmissing.empty:
        return False
    numeric = pd.to_numeric(nonmissing, errors="coerce")
    return numeric.notna().all() and numeric.isin([0, 1]).all()


def detected_gate_columns(df):
    gates = []
    for column in df.columns:
        if column in NON_GATE_COLUMNS:
            continue
        if str(column).startswith("nucleus ") or str(column).startswith("cell "):
            continue
        if is_binary_annotation(df[column]):
            gates.append(column)
    return gates


def ordered_unique(items):
    seen = set()
    ordered = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


# %% [markdown]
# ## Load metadata and accepted processed files

# %%
def load_metadata():
    filelist = drop_unnamed_columns(pd.read_csv(FILELIST_CSV))
    serieslist = drop_unnamed_columns(pd.read_csv(SERIESLIST_CSV))

    require_columns(filelist, ["group", "file_id"], FILELIST_CSV.name)
    require_columns(
        serieslist,
        ["series", "series_id", "file_id"],
        SERIESLIST_CSV.name,
    )

    if filelist["file_id"].duplicated().any():
        raise ValueError("filelist.csv contains duplicate file_id values")
    if serieslist[["file_id", "series_id"]].duplicated().any():
        raise ValueError(
            "seg-processing/serieslist.csv contains duplicate "
            "(file_id, series_id) values"
        )

    expected_samples = serieslist[["file_id", "series_id", "series"]].merge(
        filelist[["file_id", "group"]],
        on="file_id",
        how="left",
        validate="many_to_one",
    )
    if expected_samples["group"].isna().any():
        raise ValueError(
            "Some serieslist.csv rows have no matching group in filelist.csv"
        )

    return filelist, expected_samples


def resolve_comparison_channels(available_channels):
    if CHANNEL_OF_INTEREST not in available_channels:
        raise ValueError(
            f"Channel of interest {CHANNEL_OF_INTEREST!r} was not found. "
            f"Available raw nuclear channels: {available_channels}"
        )

    if COMPARISON_CHANNELS is None:
        excluded = set(EXCLUDE_COMPARISON_CHANNELS) | {CHANNEL_OF_INTEREST}
        comparison_channels = [
            channel for channel in available_channels if channel not in excluded
        ]
    else:
        comparison_channels = list(COMPARISON_CHANNELS)
        if CHANNEL_OF_INTEREST in comparison_channels:
            raise ValueError(
                "COMPARISON_CHANNELS must not contain CHANNEL_OF_INTEREST"
            )

    comparison_channels = ordered_unique(comparison_channels)
    missing = [
        channel
        for channel in comparison_channels
        if channel not in available_channels
    ]
    if missing:
        raise ValueError(
            f"Configured comparison channels were not found: {missing}. "
            f"Available raw nuclear channels: {available_channels}"
        )
    if not comparison_channels:
        raise ValueError("No comparison channels remain after configuration")

    return comparison_channels


def load_accepted_cells():
    filelist, expected_samples = load_metadata()
    processed_paths = sorted(
        INPUT_DIR.glob("*_analysis_results_processed.csv")
    )
    if not processed_paths:
        raise FileNotFoundError(
            f"No *_analysis_results_processed.csv files found in {INPUT_DIR}"
        )

    frames = []
    gate_columns = []
    first_available_channels = None
    comparison_channels = None

    for path in processed_paths:
        df = drop_unnamed_columns(pd.read_csv(path))
        source_name = path.name

        require_columns(df, CELL_KEY_COLUMNS + [NUCLEUS_AREA_COL], source_name)

        available_channels = raw_nucleus_channels(df.columns)
        if first_available_channels is None:
            first_available_channels = available_channels
            comparison_channels = resolve_comparison_channels(available_channels)
        elif available_channels != first_available_channels:
            raise ValueError(
                f"Raw nuclear channel schema differs in {source_name}. "
                f"Expected {first_available_channels}; found {available_channels}"
            )

        required_measurements = [
            raw_nucleus_col(CHANNEL_OF_INTEREST),
            *[raw_nucleus_col(channel) for channel in comparison_channels],
        ]
        require_columns(df, required_measurements, source_name)

        numeric_columns = [
            "file_id",
            "series_id",
            "plane_id",
            "cell id",
            NUCLEUS_AREA_COL,
            *[raw_nucleus_col(channel) for channel in available_channels],
        ]
        df = convert_required_numeric(df, numeric_columns, source_name)

        group = str(require_one_value(df, "group", source_name))
        series = str(require_one_value(df, "series", source_name))
        file_id = require_one_value(df, "file_id", source_name)
        series_id = require_one_value(df, "series_id", source_name)

        expected_match = expected_samples.loc[
            expected_samples["file_id"].astype(str).eq(str(file_id))
            & expected_samples["series_id"].astype(str).eq(str(series_id))
            & expected_samples["group"].astype(str).eq(group)
            & expected_samples["series"].astype(str).eq(series)
        ]
        if expected_match.empty:
            raise ValueError(
                f"Metadata in {source_name} does not match "
                "filelist.csv/serieslist.csv: "
                f"group={group!r}, series={series!r}, "
                f"file_id={file_id}, series_id={series_id}"
            )

        below_area = df[NUCLEUS_AREA_COL].lt(MIN_NUCLEUS_AREA)
        if below_area.any():
            raise ValueError(
                f"{source_name} contains {int(below_area.sum())} nuclei with "
                f"{NUCLEUS_AREA_COL} < {MIN_NUCLEUS_AREA}. The accepted "
                "processed inputs were expected to be area-filtered already."
            )

        file_gates = detected_gate_columns(df)
        gate_columns.extend(file_gates)
        df["source_file"] = source_name
        frames.append(df)

    gate_columns = ordered_unique(gate_columns)
    long_df = pd.concat(frames, ignore_index=True, sort=False)

    duplicated = long_df.duplicated(CELL_KEY_COLUMNS, keep=False)
    if duplicated.any():
        examples = long_df.loc[duplicated, CELL_KEY_COLUMNS].head(10)
        raise ValueError(
            "Duplicate nucleus keys were found across accepted inputs:\n"
            + examples.to_string(index=False)
        )

    for gate in gate_columns:
        if gate not in long_df.columns:
            long_df[gate] = pd.NA
        nonmissing = long_df[gate].dropna()
        numeric = pd.to_numeric(nonmissing, errors="coerce")
        if not numeric.notna().all() or not numeric.isin([0, 1]).all():
            raise ValueError(
                f"Auto-detected gate column {gate!r} contains a non-binary value"
            )
        converted = pd.Series(pd.NA, index=long_df.index, dtype="Int64")
        converted.loc[nonmissing.index] = numeric.astype(int)
        long_df[gate] = converted

    configured_groups = filelist["group"].dropna().astype(str).drop_duplicates()
    observed_groups = long_df["group"].dropna().astype(str).drop_duplicates()
    groups = [group for group in configured_groups if group in set(observed_groups)]
    groups.extend(
        sorted(group for group in observed_groups if group not in set(groups))
    )

    print(f"Found {len(processed_paths)} accepted processed CSV files")
    print(f"Loaded {len(long_df):,} nuclei")
    print("Observed groups:", groups)
    print("Raw nuclear channels:", first_available_channels)
    print("Channel of interest (ratio numerator):", CHANNEL_OF_INTEREST)
    print("Comparison channels (ratio denominators):", comparison_channels)
    print("Preserved gate annotations:", gate_columns)

    return (
        long_df,
        groups,
        first_available_channels,
        comparison_channels,
        gate_columns,
    )


# %% [markdown]
# ## Per-nucleus ratios

# %%
def calculate_per_nucleus_ratios(long_df, comparison_channels):
    out = long_df.copy()
    interest_col = raw_nucleus_col(CHANNEL_OF_INTEREST)

    negative_interest = out[interest_col].lt(0)
    if negative_interest.any():
        examples = out.loc[
            negative_interest,
            CELL_KEY_COLUMNS + [interest_col],
        ].head(10)
        raise ValueError(
            f"Raw fluorescence column {interest_col!r} contains "
            f"{int(negative_interest.sum())} negative values:\n"
            + examples.to_string(index=False)
        )

    for channel in comparison_channels:
        denominator_col = raw_nucleus_col(channel)
        invalid_denominator = out[denominator_col].le(0)
        if invalid_denominator.any():
            examples = out.loc[
                invalid_denominator,
                CELL_KEY_COLUMNS + [denominator_col],
            ].head(10)
            raise ValueError(
                f"Cannot divide by non-positive {denominator_col!r} values. "
                f"Found {int(invalid_denominator.sum())} affected nuclei:\n"
                + examples.to_string(index=False)
            )
        out[ratio_col_name(channel)] = out[interest_col] / out[denominator_col]

    return out


def build_group_per_nucleus_table(ratio_df, group, comparison_channels, gate_columns):
    group_df = ratio_df.loc[
        ratio_df["group"].astype(str).eq(str(group))
    ].copy()

    output_columns = [
        "group",
        "series",
        "plane_id",
        "cell id",
        *[ratio_col_name(channel) for channel in comparison_channels],
        *gate_columns,
    ]
    table = group_df.loc[:, output_columns].rename(
        columns={"plane_id": "plane", "cell id": "cell ID"}
    )
    return table.sort_values(
        ["series", "plane", "cell ID"], kind="mergesort"
    ).reset_index(drop=True)


# %% [markdown]
# ## Sample-level summaries

# %%
def build_sample_summary(ratio_df, comparison_channels):
    channels_to_summarize = ordered_unique(
        [CHANNEL_OF_INTEREST, *comparison_channels]
    )
    rows = []

    for sample_key, sample_df in ratio_df.groupby(
        SAMPLE_COLUMNS, dropna=False, sort=False
    ):
        row = dict(zip(SAMPLE_COLUMNS, sample_key))
        row["n_nuclei"] = int(len(sample_df))

        for channel in channels_to_summarize:
            row[mean_raw_col_name(channel)] = float(
                sample_df[raw_nucleus_col(channel)].mean()
            )

        for channel in comparison_channels:
            mean_ratio = float(sample_df[ratio_col_name(channel)].mean())
            if not np.isfinite(mean_ratio) or mean_ratio <= 0:
                raise ValueError(
                    f"Sample {row['group']}-{row['series']} has invalid "
                    f"{mean_ratio_col_name(channel)}={mean_ratio}; "
                    "log2 cannot be calculated"
                )
            row[mean_ratio_col_name(channel)] = mean_ratio
            row[log2_mean_ratio_col_name(channel)] = float(np.log2(mean_ratio))

        rows.append(row)

    ordered_columns = [
        *SAMPLE_COLUMNS,
        "n_nuclei",
        *[mean_raw_col_name(channel) for channel in channels_to_summarize],
    ]
    for channel in comparison_channels:
        ordered_columns.extend(
            [
                mean_ratio_col_name(channel),
                log2_mean_ratio_col_name(channel),
            ]
        )

    summary = pd.DataFrame(rows).loc[:, ordered_columns]
    return summary.sort_values(
        ["group", "file_id", "series_id", "series"], kind="mergesort"
    ).reset_index(drop=True)


# %% [markdown]
# ## Whole-nucleus mean saturation status

# %%
def saturation_rows_for_subset(subset, scope, group, series, channels):
    rows = []
    for channel in channels:
        column = raw_nucleus_col(channel)
        values = subset[column]
        equal_saturation = np.isclose(
            values.to_numpy(dtype=float),
            SATURATION_VALUE,
            rtol=0,
            atol=1e-12,
        )
        above_saturation = values.gt(SATURATION_VALUE)
        rows.append(
            {
                "scope": scope,
                "group": group,
                "series": series,
                "channel": channel,
                "n_nuclei": int(len(values)),
                "n_raw_mean_equal_255": int(equal_saturation.sum()),
                "percent_raw_mean_equal_255": (
                    float(equal_saturation.mean() * 100) if len(values) else np.nan
                ),
                "n_raw_mean_above_255": int(above_saturation.sum()),
                "max_raw_nucleus_mean": float(values.max()),
            }
        )
    return rows


def build_saturation_status(long_df, groups, available_channels):
    rows = []

    for sample_key, sample_df in long_df.groupby(
        SAMPLE_COLUMNS, dropna=False, sort=False
    ):
        group, series, _, _ = sample_key
        rows.extend(
            saturation_rows_for_subset(
                sample_df,
                scope="sample",
                group=group,
                series=series,
                channels=available_channels,
            )
        )

    for group in groups:
        group_df = long_df.loc[
            long_df["group"].astype(str).eq(str(group))
        ]
        rows.extend(
            saturation_rows_for_subset(
                group_df,
                scope="group",
                group=group,
                series="ALL",
                channels=available_channels,
            )
        )

    rows.extend(
        saturation_rows_for_subset(
            long_df,
            scope="all_groups",
            group="ALL",
            series="ALL",
            channels=available_channels,
        )
    )

    status = pd.DataFrame(rows)
    scope_order = pd.Categorical(
        status["scope"],
        categories=["sample", "group", "all_groups"],
        ordered=True,
    )
    status = status.assign(_scope_order=scope_order)
    return status.sort_values(
        ["_scope_order", "group", "series", "channel"],
        kind="mergesort",
    ).drop(columns="_scope_order").reset_index(drop=True)


# %% [markdown]
# ## Write outputs

# %%
def write_outputs(
    ratio_df,
    sample_summary,
    saturation_status,
    groups,
    comparison_channels,
    gate_columns,
):
    output_dir = configured_output_dir()
    written_paths = []

    for group in groups:
        group_label = safe_name(group)

        per_nucleus = build_group_per_nucleus_table(
            ratio_df,
            group,
            comparison_channels,
            gate_columns,
        )
        per_nucleus_path = output_dir / (
            f"{group_label}_all_nuclei_raw_ratios_from_"
            f"{safe_name(CHANNEL_OF_INTEREST)}.csv"
        )
        written_paths.append(write_csv(per_nucleus, per_nucleus_path))

        group_summary = sample_summary.loc[
            sample_summary["group"].astype(str).eq(str(group))
        ].reset_index(drop=True)
        summary_path = output_dir / (
            f"{group_label}_sample_level_raw_ratio_summary_from_"
            f"{safe_name(CHANNEL_OF_INTEREST)}.csv"
        )
        written_paths.append(write_csv(group_summary, summary_path))

    saturation_path = output_dir / "saturation_status.csv"
    written_paths.append(write_csv(saturation_status, saturation_path))

    print("Wrote output CSVs:")
    for path in written_paths:
        print(f"- {path}")
    return written_paths


def main():
    (
        long_df,
        groups,
        available_channels,
        comparison_channels,
        gate_columns,
    ) = load_accepted_cells()
    ratio_df = calculate_per_nucleus_ratios(long_df, comparison_channels)
    sample_summary = build_sample_summary(ratio_df, comparison_channels)
    saturation_status = build_saturation_status(
        long_df,
        groups,
        available_channels,
    )
    return write_outputs(
        ratio_df,
        sample_summary,
        saturation_status,
        groups,
        comparison_channels,
        gate_columns,
    )


if __name__ == "__main__":
    main()
