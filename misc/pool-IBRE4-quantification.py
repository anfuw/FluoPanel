#!/usr/bin/env python3
"""Pool matching interactive-quantification CSV outputs across batches.

Place this script in the overarching Stella_LDN folder and run it from there:

    python3 pool_quantification_outputs.py

The script discovers batch folders that contain the configured nested results
directory, removes each batch folder name from the start of each CSV filename,
then row-appends CSVs with matching suffixes. Prism-style wide outputs are
compacted after pooling so padded blank rows do not become internal gaps.
Pooled output filenames begin with "pooled_".
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# User-editable settings
# ---------------------------------------------------------------------------

# When this script is placed in the overarching Stella_LDN folder, this points
# to that folder. You can override it at runtime with --root.
ROOT_DIR = Path(__file__).resolve().parent

# Nested folder expected inside each experimental batch folder.
RESULTS_SUBDIR = (
    Path("interactive_quantification_results")
    / "IBRE4_quantification_filter_nucleus_area_log2_outputs"
)

# Output folder under ROOT_DIR.
POOLED_RESULTS_DIR_NAME = "IBRE4_pooled_results"

# Output filename prefix. For example:
#   20240809_LDN_tif_PGC_OS_pSmad_sample_level_diagnostic.csv
# becomes:
#   pooled_PGC_OS_pSmad_sample_level_diagnostic.csv
POOLED_PREFIX = "pooled"

# Auto-discover all batch folders under ROOT_DIR when this is None.
# Otherwise, provide folder names such as ["20240809_LDN_tif", "20240926_LDN_tif"].
BATCH_DIRS: list[str] | None = None

# Batch folder names to ignore during auto-discovery.
EXCLUDE_BATCHES = {"pooled_results"}

# Only write pooled outputs for filename suffixes present in at least this many
# experimental batches.
MIN_BATCHES_PER_POOLED_FILE = 2

# Keep False to respect no-overwrite workflows. Use --overwrite only when you
# intentionally want to refresh pooled outputs.
OVERWRITE_OUTPUTS = False

# If overwriting is enabled and a pooled output already exists, back it up first.
BACKUP_EXISTING_OUTPUTS = True

# Keep False for Prism-style outputs. Turn on only if you want an extra
# source_batch column inserted into every pooled CSV.
ADD_SOURCE_BATCH_COLUMN = False

# If True, require exactly matching column names and order for files pooled
# together. This is safer for analysis outputs because mismatched columns often
# mean the files came from different workflow versions.
STRICT_COLUMN_MATCH = True

# Compact Prism-style wide outputs after appending across batches. This removes
# internal blank rows while still allowing shorter groups to end with bottom
# padding in the rectangular CSV file.
COMPACT_PRISM_WIDE_OUTPUTS = True

# Write a compact manifest describing what was pooled and what was skipped.
WRITE_MANIFEST = True


# ---------------------------------------------------------------------------
# Pooling implementation
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Append matching CSV outputs across Stella_LDN experimental batches "
            "after stripping each batch folder name from the filename prefix."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT_DIR,
        help="Overarching folder containing experimental batch folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for pooled CSV outputs. Defaults to ROOT_DIR/pooled_results.",
    )
    parser.add_argument(
        "--min-batches",
        type=int,
        default=MIN_BATCHES_PER_POOLED_FILE,
        help="Minimum number of batches required before writing a pooled file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=OVERWRITE_OUTPUTS,
        help="Allow existing pooled CSV outputs to be refreshed.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_false",
        dest="backup_existing",
        default=BACKUP_EXISTING_OUTPUTS,
        help="When used with --overwrite, do not back up existing outputs first.",
    )
    parser.add_argument(
        "--add-source-batch-column",
        action="store_true",
        default=ADD_SOURCE_BATCH_COLUMN,
        help="Insert a source_batch column into each pooled CSV.",
    )
    parser.add_argument(
        "--relaxed-columns",
        action="store_false",
        dest="strict_columns",
        default=STRICT_COLUMN_MATCH,
        help="Allow pooling files with different columns by taking the column union.",
    )
    parser.add_argument(
        "--no-compact-wide",
        action="store_false",
        dest="compact_wide",
        default=COMPACT_PRISM_WIDE_OUTPUTS,
        help="Do not compact padded rows from Prism-style wide pooled outputs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be pooled without writing outputs.",
    )
    return parser.parse_args()


def discover_batch_output_dirs(root_dir: Path) -> list[tuple[str, Path]]:
    if BATCH_DIRS is None:
        batch_dirs = [
            path
            for path in sorted(root_dir.iterdir())
            if path.is_dir()
            and path.name not in EXCLUDE_BATCHES
            and (path / RESULTS_SUBDIR).is_dir()
        ]
    else:
        batch_dirs = []
        for batch in BATCH_DIRS:
            path = Path(batch)
            if not path.is_absolute():
                path = root_dir / path
            if (path / RESULTS_SUBDIR).is_dir():
                batch_dirs.append(path)
            else:
                print(f"Skipping {path.name}: missing {RESULTS_SUBDIR}")

    return [(batch_dir.name, batch_dir / RESULTS_SUBDIR) for batch_dir in batch_dirs]


def index_csvs_by_suffix(
    batch_output_dirs: list[tuple[str, Path]],
) -> tuple[dict[str, list[tuple[str, Path]]], list[dict[str, str]]]:
    indexed: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    skipped_rows: list[dict[str, str]] = []

    for batch_name, output_dir in batch_output_dirs:
        expected_prefix = f"{batch_name}_"
        for csv_path in sorted(output_dir.glob("*.csv")):
            if not csv_path.name.startswith(expected_prefix):
                skipped_rows.append(
                    {
                        "status": "skipped",
                        "reason": "filename does not start with batch prefix",
                        "batch": batch_name,
                        "suffix": "",
                        "source_file": str(csv_path),
                        "output_file": "",
                        "source_rows": "",
                        "output_rows": "",
                    }
                )
                continue

            suffix = csv_path.name[len(expected_prefix) :]
            indexed[suffix].append((batch_name, csv_path))

    return dict(indexed), skipped_rows


def backup_existing_output(output_path: Path, timestamp: str) -> Path:
    backup_path = output_path.with_name(f"{output_path.name}.backup-{timestamp}")
    if backup_path.exists():
        raise FileExistsError(f"Backup path already exists: {backup_path}")
    shutil.copy2(output_path, backup_path)
    return backup_path


def read_and_concat(
    suffix: str,
    entries: list[tuple[str, Path]],
    *,
    add_source_batch_column: bool,
    strict_columns: bool,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    frames: list[pd.DataFrame] = []
    source_rows: list[dict[str, str]] = []
    expected_columns: list[str] | None = None
    union_columns: list[str] = []

    for batch_name, csv_path in entries:
        frame = pd.read_csv(csv_path)
        if add_source_batch_column:
            frame.insert(0, "source_batch", batch_name)

        columns = list(frame.columns)
        if expected_columns is None:
            expected_columns = columns
            union_columns = columns.copy()
        elif columns != expected_columns:
            if Counter(columns) == Counter(expected_columns):
                frame = frame.reindex(columns=expected_columns)
                columns = list(frame.columns)
            elif strict_columns:
                raise ValueError(
                    "Column mismatch while pooling suffix "
                    f"{suffix!r}.\nFirst columns: {expected_columns}\n"
                    f"{csv_path} columns: {columns}"
                )
            for column in columns:
                if column not in union_columns:
                    union_columns.append(column)

        frames.append(frame)
        source_rows.append(
            {
                "batch": batch_name,
                "source_file": str(csv_path),
                "source_rows": str(len(frame)),
            }
        )

    if not frames:
        return pd.DataFrame(), source_rows

    if strict_columns:
        pooled = pd.concat(frames, ignore_index=True)
    else:
        pooled = pd.concat(
            [frame.reindex(columns=union_columns) for frame in frames],
            ignore_index=True,
        )

    return pooled, source_rows


def compact_column_groups(
    frame: pd.DataFrame,
    column_groups: list[list[str]],
) -> pd.DataFrame:
    """Drop padding rows within each column group, then rebuild a wide table."""
    pieces: list[pd.DataFrame] = []

    for columns in column_groups:
        compacted = frame[columns].dropna(how="all").reset_index(drop=True)
        pieces.append(compacted)

    if not pieces:
        return frame

    max_rows = max(len(piece) for piece in pieces)
    padded_pieces = [piece.reindex(range(max_rows)) for piece in pieces]
    compacted_frame = pd.concat(padded_pieces, axis=1)
    return compacted_frame.reindex(columns=frame.columns)


def compact_ratio_table(frame: pd.DataFrame) -> pd.DataFrame:
    column_groups = [[column] for column in frame.columns]
    return compact_column_groups(frame, column_groups)


def sample_pair_key(column: str) -> str | None:
    if column.startswith("PGC(") and column.endswith(")"):
        return column[len("PGC(") : -1]
    if column.startswith("non-PGC(") and column.endswith(")"):
        return column[len("non-PGC(") : -1]
    return None


def compact_sample_pair_table(frame: pd.DataFrame) -> pd.DataFrame:
    column_groups: list[list[str]] = []
    seen_keys: set[str] = set()

    for column in frame.columns:
        key = sample_pair_key(column)
        if key is None or key in seen_keys:
            continue

        pair_columns = [f"PGC({key})", f"non-PGC({key})"]
        missing_columns = [name for name in pair_columns if name not in frame.columns]
        if missing_columns:
            raise ValueError(
                "Cannot compact sample-level pair table because a paired "
                f"column is missing for {key!r}: {missing_columns}"
            )

        column_groups.append(pair_columns)
        seen_keys.add(key)

    ungrouped_columns = [
        column for column in frame.columns if sample_pair_key(column) is None
    ]
    column_groups.extend([[column] for column in ungrouped_columns])
    return compact_column_groups(frame, column_groups)


def compact_cell_level_pair_table(frame: pd.DataFrame) -> pd.DataFrame:
    pgc_columns = [column for column in frame.columns if column.startswith("PGC_")]
    non_pgc_columns = [
        column for column in frame.columns if column.startswith("non-PGC_")
    ]
    grouped_columns = set(pgc_columns + non_pgc_columns)
    other_columns = [column for column in frame.columns if column not in grouped_columns]

    column_groups: list[list[str]] = []
    if pgc_columns:
        column_groups.append(pgc_columns)
    if non_pgc_columns:
        column_groups.append(non_pgc_columns)
    column_groups.extend([[column] for column in other_columns])

    return compact_column_groups(frame, column_groups)


def compact_pooled_output(
    suffix: str,
    frame: pd.DataFrame,
    *,
    add_source_batch_column: bool,
    compact_wide: bool,
) -> tuple[pd.DataFrame, str]:
    if not compact_wide:
        return frame, "not compacted"

    if "sample_level_diagnostic" in suffix:
        return frame, "not compacted: diagnostic table"

    if add_source_batch_column:
        raise ValueError(
            "Wide-output compaction is incompatible with --add-source-batch-column. "
            "Run without --add-source-batch-column or add --no-compact-wide."
        )

    if suffix.endswith("_sample_level_PGC_vs_nonPGC.csv"):
        return compact_sample_pair_table(frame), "compacted sample PGC/non-PGC pairs"

    if suffix.endswith("_sample_level_PGC_to_nonPGC_ratio.csv"):
        return compact_ratio_table(frame), "compacted ratio columns"

    if suffix.endswith("_PGC_vs_nonPGC.csv"):
        return compact_cell_level_pair_table(frame), "compacted cell-level class columns"

    return frame, "not compacted: unrecognized table shape"


def make_manifest_row(
    *,
    status: str,
    reason: str,
    batch: str,
    suffix: str,
    source_file: str,
    output_file: str,
    source_rows: str,
    output_rows: str,
) -> dict[str, str]:
    return {
        "status": status,
        "reason": reason,
        "batch": batch,
        "suffix": suffix,
        "source_file": source_file,
        "output_file": output_file,
        "source_rows": source_rows,
        "output_rows": output_rows,
    }


def write_csv_safely(
    frame: pd.DataFrame,
    output_path: Path,
    *,
    overwrite: bool,
    backup_existing: bool,
    timestamp: str,
    dry_run: bool,
) -> str:
    if dry_run:
        return "dry-run"

    if output_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_path}\n"
                "Re-run with --overwrite to refresh it."
            )
        if backup_existing:
            backup_path = backup_existing_output(output_path, timestamp)
            print(f"Backed up existing output: {backup_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, na_rep="")
    return "written"


def main() -> None:
    args = parse_args()
    root_dir = args.root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root_dir / POOLED_RESULTS_DIR_NAME
    )

    batch_output_dirs = discover_batch_output_dirs(root_dir)
    if not batch_output_dirs:
        raise FileNotFoundError(
            f"No batch folders under {root_dir} contain {RESULTS_SUBDIR}"
        )

    print(f"Root folder: {root_dir}")
    print(f"Pooled output folder: {output_dir}")
    print("Batch output folders:")
    for batch_name, output_path in batch_output_dirs:
        print(f"  - {batch_name}: {output_path}")

    indexed, manifest_rows = index_csvs_by_suffix(batch_output_dirs)
    shared_suffixes = {
        suffix: entries
        for suffix, entries in sorted(indexed.items())
        if len(entries) >= args.min_batches
    }

    for suffix, entries in sorted(indexed.items()):
        if suffix in shared_suffixes:
            continue
        batches = ", ".join(batch_name for batch_name, _ in entries)
        manifest_rows.append(
            make_manifest_row(
                status="skipped",
                reason=f"present in fewer than {args.min_batches} batches",
                batch=batches,
                suffix=suffix,
                source_file="; ".join(str(path) for _, path in entries),
                output_file="",
                source_rows="",
                output_rows="",
            )
        )

    print(f"Matched CSV suffixes to pool: {len(shared_suffixes)}")
    if not shared_suffixes:
        print("Nothing to pool.")
        return

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    planned_outputs = [
        output_dir / f"{POOLED_PREFIX}_{suffix}" for suffix in shared_suffixes
    ]
    if WRITE_MANIFEST:
        planned_outputs.append(output_dir / f"{POOLED_PREFIX}_manifest.csv")

    existing_outputs = [path for path in planned_outputs if path.exists()]
    if existing_outputs and not args.overwrite and not args.dry_run:
        existing_text = "\n".join(f"  - {path}" for path in existing_outputs)
        raise FileExistsError(
            "Refusing to overwrite existing pooled outputs:\n"
            f"{existing_text}\n"
            "Re-run with --overwrite to refresh them after backup."
        )

    for suffix, entries in shared_suffixes.items():
        output_path = output_dir / f"{POOLED_PREFIX}_{suffix}"
        pooled, source_rows = read_and_concat(
            suffix,
            entries,
            add_source_batch_column=args.add_source_batch_column,
            strict_columns=args.strict_columns,
        )
        pooled_before_compaction_rows = len(pooled)
        pooled, compaction_note = compact_pooled_output(
            suffix,
            pooled,
            add_source_batch_column=args.add_source_batch_column,
            compact_wide=args.compact_wide,
        )

        write_status = write_csv_safely(
            pooled,
            output_path,
            overwrite=args.overwrite,
            backup_existing=args.backup_existing,
            timestamp=timestamp,
            dry_run=args.dry_run,
        )

        source_row_text = "; ".join(
            f"{row['batch']}={row['source_rows']}" for row in source_rows
        )
        print(
            f"{write_status}: {output_path.name} "
            f"({source_row_text}; pooled_rows={pooled_before_compaction_rows}"
            f"->{len(pooled)}; {compaction_note})"
        )

        for row in source_rows:
            manifest_rows.append(
                make_manifest_row(
                    status=write_status,
                    reason=f"pooled; {compaction_note}",
                    batch=row["batch"],
                    suffix=suffix,
                    source_file=row["source_file"],
                    output_file=str(output_path),
                    source_rows=row["source_rows"],
                    output_rows=str(len(pooled)),
                )
            )

    if WRITE_MANIFEST:
        manifest = pd.DataFrame(manifest_rows)
        manifest_path = output_dir / f"{POOLED_PREFIX}_manifest.csv"
        write_status = write_csv_safely(
            manifest,
            manifest_path,
            overwrite=args.overwrite,
            backup_existing=args.backup_existing,
            timestamp=timestamp,
            dry_run=args.dry_run,
        )
        print(f"{write_status}: {manifest_path.name} ({len(manifest)} rows)")


if __name__ == "__main__":
    main()
