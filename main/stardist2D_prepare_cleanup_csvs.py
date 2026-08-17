#!/usr/bin/env python3
"""Prepare cleaned StarDist CSVs for FluoJo.

This script was transcribed from stardist2D_prepare_cleanup_csvs.ipynb.
Run it from the project folder that contains filelist.csv and seg-processing/.
"""


# %% [markdown] cell 0
# Prepare cleaned StarDist CSVs for FluoJo
#
# This notebook creates a z-correction table and cleaned per-plane CSVs for interactive gating.
#
# Assumptions used here:
# - The DAPI baseline is calculated from `nucleus DAPI`.
# - For each `(file_id, series_id)` sample, the shallowest plane is the minimum `plane_id`.
# - `DAPI_correction_factor = plane mean nucleus DAPI / shallowest-plane mean nucleus DAPI`.
# - Corrected nucleus and cell marker values are `raw value / DAPI_correction_factor`.
# - Rows with `nucleus area` below `MIN_NUCLEUS_AREA_PIXELS` are excluded before calculating DAPI correction factors and before writing cleanup CSVs. The default minimum is 200.
# - Two-channel label TIFFs use channel/page 2, index `1`, as the StarDist nucleus label mask.


# %% cell 1
from pathlib import Path
import re

import numpy as np
import pandas as pd
from PIL import Image


try:
    display
except NameError:
    def display(obj):
        if hasattr(obj, "to_string"):
            print(obj.to_string())
        else:
            print(obj)

ROOT = Path.cwd()
SEG_DIR = ROOT / "seg-processing"
FILELIST_PATH = ROOT / "filelist.csv"
SERIESLIST_PATH = SEG_DIR / "serieslist.csv"

DAPI_COLUMN = "nucleus DAPI"
NUCLEUS_AREA_COLUMN = "nucleus area"
# Edit this value to set the minimum nucleus area kept in the cleanup workflow.
# Set to 0 or None to keep all nuclei regardless of area.
MIN_NUCLEUS_AREA_PIXELS = 200
NUCLEUS_LABEL_CHANNEL_INDEX = 1
CLEANUP_SUFFIX = "-cleanup.csv"
Z_CORRECTION_OUTPUT = SEG_DIR / "z_correction_factors.csv"

if not SEG_DIR.exists():
    raise FileNotFoundError(f"Could not find segmentation folder: {SEG_DIR}")

print(f"Working folder: {ROOT}")
print(f"Segmentation folder: {SEG_DIR}")
if MIN_NUCLEUS_AREA_PIXELS is None or MIN_NUCLEUS_AREA_PIXELS <= 0:
    print("Nucleus area filter: disabled")
else:
    print(f"Nucleus area filter: keeping rows with {NUCLEUS_AREA_COLUMN} >= {MIN_NUCLEUS_AREA_PIXELS}")


# %% cell 2
LABEL_CSV_RE = re.compile(r"^labels-(?P<file_id>\d+)-(?P<series_id>\d+)-(?P<plane_id>\d+)\.csv$")


def clean_table(df):
    return df.loc[:, ~df.columns.str.startswith("Unnamed:")]


def unique_preserve(items):
    seen = set()
    output = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def parse_label_csv_path(csv_path):
    match = LABEL_CSV_RE.match(csv_path.name)
    if match is None:
        raise ValueError(f"Unexpected label CSV name: {csv_path.name}")
    return {key: int(value) for key, value in match.groupdict().items()}


def filter_min_nucleus_area(df, source_name, min_area=MIN_NUCLEUS_AREA_PIXELS):
    rows_before = int(len(df))
    if min_area is None or min_area <= 0:
        return df.copy(), {
            "csv": source_name,
            "min_nucleus_area_pixels": min_area,
            "cell_count_before_area_filter": rows_before,
            "cell_count": rows_before,
            "removed_by_area_filter": 0,
        }

    if NUCLEUS_AREA_COLUMN not in df.columns:
        raise KeyError(
            f"{source_name} does not contain required nucleus area column for filtering: "
            f"{NUCLEUS_AREA_COLUMN}"
        )

    area_values = pd.to_numeric(df[NUCLEUS_AREA_COLUMN], errors="coerce")
    keep_mask = area_values >= float(min_area)
    filtered = df.loc[keep_mask].copy()
    rows_after = int(len(filtered))
    return filtered, {
        "csv": source_name,
        "min_nucleus_area_pixels": min_area,
        "cell_count_before_area_filter": rows_before,
        "cell_count": rows_after,
        "removed_by_area_filter": rows_before - rows_after,
    }


def read_tif_stack(tif_path):
    frames = []
    with Image.open(tif_path) as img:
        n_frames = getattr(img, "n_frames", 1)
        for frame_idx in range(n_frames):
            img.seek(frame_idx)
            frames.append(np.array(img))
    if len(frames) == 1:
        return frames[0]
    return np.stack(frames, axis=0)


def select_nucleus_label_channel(labels, tif_path, channel_index=NUCLEUS_LABEL_CHANNEL_INDEX):
    labels = np.asarray(labels)
    if labels.ndim == 2:
        return labels

    labels = np.squeeze(labels)
    if labels.ndim == 2:
        return labels

    if labels.ndim == 3 and labels.shape[0] > channel_index:
        return labels[channel_index]
    if labels.ndim == 3 and labels.shape[-1] > channel_index:
        return labels[..., channel_index]

    raise ValueError(f"Expected a 2D or 2-channel label image for {tif_path.name}, got shape {labels.shape}")


def centroids_from_label_tif(tif_path, file_id, series_id, plane_id):
    if not tif_path.exists():
        raise FileNotFoundError(f"Missing label TIFF: {tif_path}")

    labels = select_nucleus_label_channel(read_tif_stack(tif_path), tif_path)
    yy, xx = np.nonzero(labels)
    label_ids = labels[yy, xx].astype(np.int64)

    counts = np.bincount(label_ids)
    x_sum = np.bincount(label_ids, weights=xx)
    y_sum = np.bincount(label_ids, weights=yy)
    present = np.flatnonzero(counts)
    present = present[present != 0]

    return pd.DataFrame(
        {
            "file_id": file_id,
            "series_id": series_id,
            "plane_id": plane_id,
            "cell id": present.astype(int),
            "Centroid_Z": float(plane_id),
            "Centroid_X": x_sum[present] / counts[present],
            "Centroid_Y": y_sum[present] / counts[present],
            "nucleus_label_area_pixels": counts[present].astype(int),
        }
    )


def metadata_tables():
    file_meta = pd.DataFrame(columns=["file_id", "group"])
    series_meta = pd.DataFrame(columns=["file_id", "series_id", "series"])

    if FILELIST_PATH.exists():
        file_meta = clean_table(pd.read_csv(FILELIST_PATH))
        keep = [col for col in ["file_id", "group"] if col in file_meta.columns]
        file_meta = file_meta[keep].drop_duplicates()

    if SERIESLIST_PATH.exists():
        series_meta = clean_table(pd.read_csv(SERIESLIST_PATH))
        keep = [col for col in ["file_id", "series_id", "series"] if col in series_meta.columns]
        series_meta = series_meta[keep].drop_duplicates()

    return file_meta, series_meta


# %% cell 3
label_csvs = sorted(
    path
    for path in SEG_DIR.glob("labels-*.csv")
    if not path.name.endswith(CLEANUP_SUFFIX) and LABEL_CSV_RE.match(path.name)
)

if not label_csvs:
    raise FileNotFoundError(f"No labels-<file_id>-<series_id>-<plane_id>.csv files found in {SEG_DIR}")

print(f"Found {len(label_csvs)} per-plane label CSV files.")
print("First five:")
for path in label_csvs[:5]:
    print("-", path.name)


# %% [markdown] cell 4
# 1. Calculate z-correction factors
#
# For every `(file_id, series_id)` sample, this cell finds the shallowest `plane_id`, calculates its mean `nucleus DAPI` as `DAPI_baseline`, then calculates `DAPI_correction_factor` for every plane in that sample.


# %% cell 5
dapi_rows = []
area_filter_rows = []

for csv_path in label_csvs:
    meta = parse_label_csv_path(csv_path)
    df = clean_table(pd.read_csv(csv_path))
    df, area_filter_info = filter_min_nucleus_area(df, csv_path.name)
    area_filter_rows.append({**meta, **area_filter_info})

    if DAPI_COLUMN not in df.columns:
        raise KeyError(f"{csv_path.name} does not contain required DAPI column: {DAPI_COLUMN}")

    dapi_values = pd.to_numeric(df[DAPI_COLUMN], errors="coerce")
    dapi_rows.append(
        {
            **meta,
            "cell_count_before_area_filter": area_filter_info["cell_count_before_area_filter"],
            "cell_count": area_filter_info["cell_count"],
            "removed_by_area_filter": area_filter_info["removed_by_area_filter"],
            "min_nucleus_area_pixels": area_filter_info["min_nucleus_area_pixels"],
            "mean_DAPI": float(dapi_values.mean()),
        }
    )

area_filter_table = pd.DataFrame(area_filter_rows).sort_values(["file_id", "series_id", "plane_id"])
dapi_table = pd.DataFrame(dapi_rows).sort_values(["file_id", "series_id", "plane_id"])
dapi_table["shallowest_plane_id"] = dapi_table.groupby(["file_id", "series_id"])["plane_id"].transform("min")

baseline_table = (
    dapi_table[dapi_table["plane_id"] == dapi_table["shallowest_plane_id"]]
    [["file_id", "series_id", "mean_DAPI"]]
    .rename(columns={"mean_DAPI": "DAPI_baseline"})
)

correction_table = dapi_table.merge(baseline_table, on=["file_id", "series_id"], how="left", validate="many_to_one")
correction_table["DAPI_correction_factor"] = correction_table["mean_DAPI"] / correction_table["DAPI_baseline"]

file_meta, series_meta = metadata_tables()
if not file_meta.empty:
    correction_table = correction_table.merge(file_meta, on="file_id", how="left")
if not series_meta.empty:
    correction_table = correction_table.merge(series_meta, on=["file_id", "series_id"], how="left")

front_cols = [col for col in ["group", "series", "file_id", "series_id", "plane_id"] if col in correction_table.columns]
other_cols = [col for col in correction_table.columns if col not in front_cols]
correction_table = correction_table[front_cols + other_cols]

correction_table.to_csv(Z_CORRECTION_OUTPUT, index=False)
print(f"Saved z-correction factors to: {Z_CORRECTION_OUTPUT}")
if MIN_NUCLEUS_AREA_PIXELS is not None and MIN_NUCLEUS_AREA_PIXELS > 0:
    removed_total = int(area_filter_table["removed_by_area_filter"].sum())
    before_total = int(area_filter_table["cell_count_before_area_filter"].sum())
    after_total = int(area_filter_table["cell_count"].sum())
    print(
        f"Nucleus area filter kept {after_total}/{before_total} rows "
        f"and removed {removed_total} rows below {MIN_NUCLEUS_AREA_PIXELS}."
    )
display(correction_table)


# %% [markdown] cell 6
# 2. Build cleaned per-plane CSVs
#
# Each cleaned CSV keeps sample identifiers, `cell id`, nucleus columns, cell columns, reconstructed nucleus centroids, and corrected intensity columns. The output naming pattern is `labels-<file_id>-<series_id>-<plane_id>-cleanup.csv`.


# %% cell 7
correction_lookup = correction_table.set_index(["file_id", "series_id", "plane_id"])[
    ["DAPI_baseline", "mean_DAPI", "DAPI_correction_factor"]
].to_dict("index")

group_lookup = {}
series_lookup = {}
if not file_meta.empty and {"file_id", "group"}.issubset(file_meta.columns):
    group_lookup = file_meta.set_index("file_id")["group"].to_dict()
if not series_meta.empty and {"file_id", "series_id", "series"}.issubset(series_meta.columns):
    series_lookup = series_meta.set_index(["file_id", "series_id"])["series"].to_dict()

cleanup_paths = []
cleanup_filter_rows = []
problems = []

for csv_path in label_csvs:
    meta = parse_label_csv_path(csv_path)
    file_id = meta["file_id"]
    series_id = meta["series_id"]
    plane_id = meta["plane_id"]
    correction = correction_lookup[(file_id, series_id, plane_id)]
    factor = correction["DAPI_correction_factor"]

    df = clean_table(pd.read_csv(csv_path))
    df, area_filter_info = filter_min_nucleus_area(df, csv_path.name)
    cleanup_filter_rows.append({**meta, **area_filter_info})

    nucleus_cols = [col for col in df.columns if col.lower().startswith("nucleus ")]
    cell_cols = [col for col in df.columns if col.lower().startswith("cell ") and col.lower() != "cell id"]
    measurement_cols = unique_preserve(nucleus_cols + cell_cols)
    intensity_cols = [col for col in measurement_cols if "area" not in col.lower()]

    id_cols = [col for col in ["file_id", "series_id", "plane_id", "cell id"] if col in df.columns]
    keep_cols = unique_preserve(id_cols + measurement_cols)
    clean_df = df[keep_cols].copy()

    for id_col, id_value in [("file_id", file_id), ("series_id", series_id), ("plane_id", plane_id)]:
        if id_col not in clean_df.columns:
            clean_df[id_col] = id_value
        elif not (clean_df[id_col].astype(int) == id_value).all():
            raise ValueError(f"{csv_path.name} has {id_col} values that do not match its filename")

    tif_path = csv_path.with_suffix(".tif")
    centroids = centroids_from_label_tif(tif_path, file_id, series_id, plane_id)
    clean_df = clean_df.merge(
        centroids,
        on=["file_id", "series_id", "plane_id", "cell id"],
        how="left",
        validate="one_to_one",
    )

    missing_centroids = int(clean_df[["Centroid_X", "Centroid_Y"]].isna().any(axis=1).sum())
    if missing_centroids:
        problems.append({"csv": csv_path.name, "missing_centroids": missing_centroids})

    clean_df["DAPI_baseline"] = correction["DAPI_baseline"]
    clean_df["mean_DAPI_this_plane"] = correction["mean_DAPI"]
    clean_df["DAPI_correction_factor"] = factor
    clean_df["group"] = group_lookup.get(file_id, f"file_{file_id}")
    clean_df["series"] = series_lookup.get((file_id, series_id), f"series_{series_id}")

    for col in intensity_cols:
        clean_df[f"{col} corrected"] = pd.to_numeric(clean_df[col], errors="coerce") / factor

    feature_cols = []
    for col in measurement_cols:
        feature_cols.append(col)
        corrected_col = f"{col} corrected"
        if corrected_col in clean_df.columns:
            feature_cols.append(corrected_col)

    output_cols = unique_preserve(
        [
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
        ]
        + feature_cols
    )
    output_cols = [col for col in output_cols if col in clean_df.columns]
    clean_df = clean_df[output_cols]

    out_path = csv_path.with_name(f"{csv_path.stem}{CLEANUP_SUFFIX}")
    clean_df.to_csv(out_path, index=False)
    cleanup_paths.append(out_path)

cleanup_filter_table = pd.DataFrame(cleanup_filter_rows).sort_values(["file_id", "series_id", "plane_id"])
print(f"Saved {len(cleanup_paths)} cleaned CSV files.")
if MIN_NUCLEUS_AREA_PIXELS is not None and MIN_NUCLEUS_AREA_PIXELS > 0:
    removed_total = int(cleanup_filter_table["removed_by_area_filter"].sum())
    before_total = int(cleanup_filter_table["cell_count_before_area_filter"].sum())
    after_total = int(cleanup_filter_table["cell_count"].sum())
    print(
        f"Nucleus area filter kept {after_total}/{before_total} rows "
        f"and removed {removed_total} rows below {MIN_NUCLEUS_AREA_PIXELS}."
    )
if problems:
    print("Centroid warnings:")
    display(pd.DataFrame(problems))
else:
    print("All cleaned rows have matched centroids.")


# %% [markdown] cell 8
# 3. Preview one cleaned file


# %% cell 9
preview_path = cleanup_paths[0]
preview = pd.read_csv(preview_path)
print(preview_path.name)
print(list(preview.columns))
display(preview.head())
