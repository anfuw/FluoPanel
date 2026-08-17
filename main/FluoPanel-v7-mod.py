import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import ColumnDataSource, PolySelectTool, LassoSelectTool, Span, ColorBar
from bokeh.palettes import Greys256, Turbo256
from bokeh.plotting import figure
from bokeh.transform import linear_cmap

try:
    from skimage.filters import threshold_otsu
except ImportError:
    threshold_otsu = None

try:
    from PIL import Image
except ImportError:
    Image = None


pn.extension(sizing_mode="stretch_width")


LABEL_CLEANUP_RE = re.compile(r"^labels-(?P<file_id>\d+)-(?P<series_id>\d+)-(?P<plane_id>\d+)-cleanup\.csv$")


def _watch_span_location(widget, span):
    @pn.io.with_lock
    async def update_span_location(event):
        span.location = event.new

    widget.param.watch(update_span_location, "value")


class FluoPanel:
    def __init__(self):
        self.current_dir = Path(os.getcwd()).resolve()
        self.seg_dir = self.current_dir / "seg-processing"
        self.output_dir = self.current_dir / "interactive_quantification_results"
        self.output_dir.mkdir(parents=False, exist_ok=True)

        self.filelist_path = self.current_dir / "filelist.csv"
        self.serieslist_path = self.seg_dir / "serieslist.csv"
        self.records_path = self.seg_dir / "records.csv"
        self.planelist_path = self.current_dir / "planelist.csv"
        self.loaded_from_cleanup = False

        self.df = None
        self.sample_info = None
        self.gating_history = {}
        self.gate_base_history = {}
        self.current_global_selection = []
        self.label_masks = {}
        self.mask_sources = {}
        self.raw_sources = {}
        self.raw_figures = {}

        # --- UI Elements ---
        self.file_selector = pn.widgets.Select(
            name="Select Sample",
            options=self.get_file_pairs(),
        )
        self.base_population = pn.widgets.Select(
            name="Base Population (Parent Gate)",
            options=["All_Cells"],
        )

        self.highlight_subgroups = pn.widgets.MultiChoice(
            name="Highlight Subgroups (2D only)",
            options=[],
            placeholder="Select gates to overlay...",
        )

        self.calc_copos_btn = pn.widgets.Button(
            name="Intersect Gates",
            button_type="success",
            width=160,
        )
        self.calc_copos_btn.on_click(self.calculate_copositive)

        self.calc_union_btn = pn.widgets.Button(
            name="Union Gates",
            button_type="primary",
            width=160,
        )
        self.calc_union_btn.on_click(self.calculate_union)

        self.feature_x = pn.widgets.Select(name="Feature X")
        self.feature_y = pn.widgets.Select(
            name='Feature Y (Select "None" for 1D)',
            options=["None"],
        )
        self.feature_z = pn.widgets.Select(
            name="Feature Color (Z - Optional)",
            options=["None"],
        )
        self.x_axis_scale = pn.widgets.Select(
            name="X Axis Scale",
            options=["linear", "log"],
            value="linear",
            width=130,
        )
        self.y_axis_scale = pn.widgets.Select(
            name="Y Axis Scale",
            options=["linear", "log"],
            value="linear",
            width=130,
        )
        self.raw_tif_selector = pn.widgets.Select(
            name="Inspection TIFF",
            options={"Auto-detect": "__auto__"},
            value="__auto__",
        )
        self.raw_channel_selector = pn.widgets.Select(
            name="Inspection Channel",
            options={"1: DAPI": 1},
            value=1,
        )

        self.add_plot_btn = pn.widgets.Button(
            name="Add Plot to Workspace",
            button_type="warning",
        )
        self.add_plot_btn.on_click(self.add_2d_plot)

        self.clear_plots_btn = pn.widgets.Button(
            name="Clear Workspace",
            button_type="danger",
        )
        self.clear_plots_btn.on_click(self.clear_workspace)

        self.gate_name_input = pn.widgets.TextInput(
            name="Gate Name",
            placeholder="e.g., Oct4_high",
        )

        self.save_gate_btn = pn.widgets.Button(
            name="Save Current Gate",
            button_type="primary",
        )
        self.save_gate_btn.on_click(self.save_current_gate)

        self.remove_gate_select = pn.widgets.Select(
            name="Select Gate to Remove",
            options=[],
        )
        self.remove_gate_btn = pn.widgets.Button(
            name="Remove Saved Gate",
            button_type="danger",
        )
        self.remove_gate_btn.on_click(self.remove_gate)

        self.export_csv_btn = pn.widgets.Button(
            name="Export Analysis CSV",
            button_type="success",
        )
        self.export_csv_btn.on_click(self.export_data)

        self.append_csv_btn = pn.widgets.Button(
            name="Append Analysis CSV",
            button_type="default",
            styles={"background": "#d946ef", "border-color": "#d946ef", "color": "white"},
        )
        self.append_csv_btn.on_click(self.append_analysis_csv)

        self.status_text = pn.pane.Markdown("Status: Ready to load data.")

        self.file_selector.param.watch(self.load_data, "value")
        self.base_population.param.watch(lambda event: self.update_stats(), "value")
        self.raw_tif_selector.param.watch(self._on_raw_tif_change, "value")
        self.raw_channel_selector.param.watch(self._on_raw_channel_change, "value")

        self.plots_workspace = pn.FlexBox(
            align_items="flex-start",
            justify_content="flex-start",
            flex_direction="row",
            flex_wrap="wrap",
            gap="10px",
            sizing_mode="stretch_width",
        )
        self.spatial_panel = pn.Column(
            "### Image Panel",
            "Select a sample to load per-plane nuclei masks and raw TIFF images.",
            width=920,
            height=140,
            sizing_mode="fixed",
        )
        self.stats_table = pn.widgets.DataFrame(height=220, sizing_mode="stretch_width")

    @staticmethod
    def _clean_table(df):
        return df.loc[:, ~df.columns.str.startswith("Unnamed:")]

    @staticmethod
    def _slug(text):
        return re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(text)).strip("_")

    @staticmethod
    def _format_pct(count, denominator):
        if denominator == 0:
            return 0.0
        return round((float(count) / float(denominator)) * 100.0, 3)

    def get_file_pairs(self):
        cleanup_files = list(self.seg_dir.glob("labels-*-cleanup.csv")) if self.seg_dir.exists() else []
        required_paths = [self.filelist_path, self.serieslist_path]

        missing = [
            str(path.relative_to(self.current_dir))
            for path in required_paths
            if not path.exists()
        ]
        if missing:
            return {f"(Missing: {', '.join(missing)})": None}
        if not cleanup_files:
            return {"(No cleanup CSVs found; run prepare_cleanup_csvs.ipynb first)": None}

        try:
            filelist = self._clean_table(pd.read_csv(self.filelist_path))
            serieslist = self._clean_table(pd.read_csv(self.serieslist_path))
            records = self._records_from_cleanup_files(cleanup_files)
        except Exception as exc:
            return {f"(Could not read metadata: {exc})": None}

        required_file_cols = {"file_id", "group"}
        required_series_cols = {"file_id", "series_id", "series"}
        if not required_file_cols.issubset(filelist.columns):
            return {"(filelist.csv must contain file_id and group)": None}
        if not required_series_cols.issubset(serieslist.columns):
            return {"(serieslist.csv must contain file_id, series_id, and series)": None}

        sample_planes = (
            records.drop_duplicates()
            .groupby(["file_id", "series_id"])["plane_id"]
            .apply(lambda x: sorted(x.astype(int).unique().tolist()))
            .reset_index()
        )
        samples = (
            sample_planes
            .merge(serieslist[["file_id", "series_id", "series"]], on=["file_id", "series_id"], how="left")
            .merge(filelist[["file_id", "group"]], on="file_id", how="left")
            .sort_values(["file_id", "series_id"])
        )

        pairs = {"-- Select a Sample --": None}
        for _, row in samples.iterrows():
            file_id = int(row["file_id"])
            series_id = int(row["series_id"])
            group = str(row.get("group") or f"file_{file_id}")
            series = str(row.get("series") or f"series_{series_id}")
            plane_ids = row["plane_id"]
            plane_text = ", ".join(str(plane_id) for plane_id in plane_ids)
            label = f"{group} - {series} ({plane_text})"
            pairs[label] = {
                "file_id": file_id,
                "series_id": series_id,
                "group": group,
                "series": series,
                "plane_ids": plane_ids,
            }
        return pairs

    def _records_from_cleanup_files(self, cleanup_files):
        rows = []
        for path in cleanup_files:
            match = LABEL_CLEANUP_RE.match(path.name)
            if match:
                rows.append({key: int(value) for key, value in match.groupdict().items()})
        if not rows:
            raise FileNotFoundError("No labels-<file_id>-<series_id>-<plane_id>-cleanup.csv files found.")
        return pd.DataFrame(rows)

    def _cleanup_csv_path(self, file_id, series_id, plane_id):
        return self.seg_dir / f"labels-{file_id}-{series_id}-{plane_id}-cleanup.csv"

    def _label_tif_path(self, file_id, series_id, plane_id):
        return self.seg_dir / f"labels-{file_id}-{series_id}-{plane_id}.tif"

    def _channel_names_for_file(self, file_id):
        if not self.filelist_path.exists():
            return []
        filelist = self._clean_table(pd.read_csv(self.filelist_path))
        row = filelist[filelist["file_id"] == file_id]
        if row.empty:
            return []

        channel_cols = sorted(
            [col for col in row.columns if re.fullmatch(r"channel\d+", col)],
            key=lambda col: int(re.search(r"\d+", col).group()),
        )
        names = []
        for col in channel_cols:
            value = row.iloc[0][col]
            if pd.notna(value) and str(value):
                names.append(str(value))
        return names

    def _all_original_tifs(self):
        return sorted(
            path
            for path in self.current_dir.glob("*/*.tif")
            if path.parent != self.seg_dir and path.is_file()
        )

    def _auto_raw_tif_candidates(self, sample_info):
        group_dir = self.current_dir / sample_info["group"]
        if not group_dir.exists():
            return []

        series = str(sample_info["series"])
        candidates = sorted(group_dir.glob(f"*{series}*.tif"))
        if candidates:
            return candidates

        series_number = sample_info["series_id"] + 1
        return sorted(group_dir.glob(f"*serie_{series_number}*.tif"))

    def _set_raw_tif_options(self):
        if not self.sample_info:
            self.raw_tif_selector.options = {"Auto-detect": "__auto__"}
            self.raw_tif_selector.value = "__auto__"
            return

        auto_candidates = self._auto_raw_tif_candidates(self.sample_info)
        auto_label = f"Auto-detect: {auto_candidates[0].name}" if auto_candidates else "Auto-detect (not found)"
        options = {auto_label: "__auto__"}

        for path in self._all_original_tifs():
            rel_path = path.relative_to(self.current_dir)
            options[str(rel_path)] = str(path)

        self.raw_tif_selector.options = options
        self.raw_tif_selector.value = "__auto__"

    def _resolve_raw_tif_path(self):
        if not self.sample_info:
            return None

        selected = self.raw_tif_selector.value
        if selected == "__auto__":
            candidates = self._auto_raw_tif_candidates(self.sample_info)
            return candidates[0] if candidates else None

        return Path(selected) if selected else None

    def _read_imagej_metadata(self, tif_path):
        if Image is None:
            raise RuntimeError("Pillow is required to read TIFF files for the image panel.")

        with Image.open(tif_path) as img:
            n_frames = int(getattr(img, "n_frames", 1))
            description = str(img.tag_v2.get(270, ""))

        def parse_int(pattern):
            match = re.search(pattern, description, flags=re.IGNORECASE)
            return int(match.group(1)) if match else None

        n_channels = parse_int(r"channels\s*=\s*(\d+)") or parse_int(r"SizeC\s*=\s*(\d+)")
        n_slices = parse_int(r"slices\s*=\s*(\d+)") or parse_int(r"SizeZ\s*=\s*(\d+)")

        channel_names = self._channel_names_for_file(self.sample_info["file_id"]) if self.sample_info else []
        if n_channels is None:
            n_channels = len(channel_names) or 1
        if n_slices is None:
            n_slices = max(1, n_frames // max(1, n_channels))

        return {
            "n_frames": n_frames,
            "n_channels": int(n_channels),
            "n_slices": int(n_slices),
        }

    def _set_channel_options(self):
        if not self.sample_info:
            self.raw_channel_selector.options = {"1: DAPI": 1}
            self.raw_channel_selector.value = 1
            return

        channel_names = self._channel_names_for_file(self.sample_info["file_id"])
        tif_path = self._resolve_raw_tif_path()
        if tif_path and tif_path.exists():
            try:
                n_channels = self._read_imagej_metadata(tif_path)["n_channels"]
            except Exception:
                n_channels = len(channel_names) or 1
        else:
            n_channels = len(channel_names) or 1

        options = {}
        for channel_number in range(1, n_channels + 1):
            channel_name = channel_names[channel_number - 1] if channel_number <= len(channel_names) else f"Channel {channel_number}"
            options[f"{channel_number}: {channel_name}"] = channel_number

        current = self.raw_channel_selector.value
        self.raw_channel_selector.options = options
        self.raw_channel_selector.value = current if current in options.values() else 1

    def _read_label_mask(self, plane_id):
        if Image is None:
            raise RuntimeError("Pillow is required to read label TIFF files.")

        label_path = self._label_tif_path(self.sample_info["file_id"], self.sample_info["series_id"], plane_id)
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label TIFF: {label_path.name}")

        with Image.open(label_path) as img:
            img.seek(1 if getattr(img, "n_frames", 1) > 1 else 0)
            return np.asarray(img).astype(np.int64)

    def _read_raw_plane(self, plane_id):
        tif_path = self._resolve_raw_tif_path()
        if tif_path is None or not tif_path.exists():
            return None
        if Image is None:
            raise RuntimeError("Pillow is required to read raw TIFF files.")

        metadata = self._read_imagej_metadata(tif_path)
        n_channels = metadata["n_channels"]
        channel_number = int(self.raw_channel_selector.value or 1)

        # User-facing channel numbers are 1-based. PIL seek indices are 0-based.
        frame_number = int(plane_id) * n_channels + channel_number
        seek_index = frame_number - 1
        if seek_index < 0 or seek_index >= metadata["n_frames"]:
            raise IndexError(
                f"Frame {frame_number} is outside {tif_path.name} "
                f"({metadata['n_frames']} frames, {n_channels} channels)."
            )

        with Image.open(tif_path) as img:
            img.seek(seek_index)
            return np.asarray(img).astype(np.float32)

    @staticmethod
    def _labels_to_rgba(labels, highlight_ids=None):
        highlight_ids = set(int(value) for value in (highlight_ids or []))
        rgba = np.zeros(labels.shape + (4,), dtype=np.uint8)
        nuclei = labels > 0
        rgba[nuclei] = [70, 110, 160, 190]

        if highlight_ids:
            highlighted = np.isin(labels, list(highlight_ids))
            rgba[highlighted] = [255, 45, 25, 255]

        rgba = np.flipud(rgba)
        return np.ascontiguousarray(rgba).view(dtype=np.uint32).reshape(labels.shape)

    def _load_records_for_sample(self, sample_info):
        cleanup_tables = []
        for plane_id in sample_info["plane_ids"]:
            cleanup_path = self._cleanup_csv_path(sample_info["file_id"], sample_info["series_id"], plane_id)
            if not cleanup_path.exists():
                raise FileNotFoundError(f"Missing cleanup CSV: {cleanup_path.name}")
            cleanup_tables.append(pd.read_csv(cleanup_path))

        self.loaded_from_cleanup = True
        sample_df = pd.concat(cleanup_tables, ignore_index=True) if cleanup_tables else pd.DataFrame()
        if sample_df.empty:
            raise ValueError("No records found for this sample.")
        return sample_df

    def _load_sample_table(self, sample_info):
        sample_df = self._load_records_for_sample(sample_info)
        sample_df["group"] = sample_info["group"]
        sample_df["series"] = sample_info["series"]

        centroid_cols = {"Centroid_X", "Centroid_Y", "Centroid_Z"}
        if not centroid_cols.issubset(sample_df.columns):
            missing_cols = ", ".join(sorted(centroid_cols - set(sample_df.columns)))
            raise ValueError(
                f"Cleanup CSVs must contain imported centroid columns. Missing: {missing_cols}"
            )

        return sample_df

    def _preferred_numeric_columns(self):
        if self.df is None:
            return []

        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        hidden_cols = {"_orig_index"}
        numeric_cols = [col for col in numeric_cols if col not in hidden_cols]

        metadata = {
            "file_id",
            "series_id",
            "plane_id",
            "cell id",
            "Centroid_X",
            "Centroid_Y",
            "Centroid_Z",
            "label_area_pixels",
            "nucleus_label_area_pixels",
            "DAPI_baseline",
            "mean_DAPI_this_plane",
            "DAPI_correction_factor",
        }
        centroid_cols = [col for col in ["Centroid_Z", "Centroid_X", "Centroid_Y"] if col in numeric_cols]
        area_cols = [col for col in ["nucleus area", "cell area"] if col in numeric_cols]
        nucleus_intensities = [
            col
            for col in numeric_cols
            if col not in metadata
            and col.lower().startswith("nucleus ")
            and "area" not in col.lower()
        ]
        cell_intensities = [
            col
            for col in numeric_cols
            if col not in metadata
            and col.lower().startswith("cell ")
            and "area" not in col.lower()
        ]
        nucleus_corrected = [col for col in nucleus_intensities if col.endswith(" corrected")]
        nucleus_raw = [col for col in nucleus_intensities if not col.endswith(" corrected")]
        cell_corrected = [col for col in cell_intensities if col.endswith(" corrected")]
        cell_raw = [col for col in cell_intensities if not col.endswith(" corrected")]
        return centroid_cols + area_cols + nucleus_corrected + nucleus_raw + cell_corrected + cell_raw

    def load_data(self, event):
        selection = event.new
        if not selection:
            return
        try:
            self.status_text.object = "Status: Loading cleanup CSVs and imported centroids..."
            self.plots_workspace[:] = []
            self.current_global_selection = []
            self.sample_info = selection

            self.df = self._load_sample_table(selection)
            self.df["_orig_index"] = np.arange(len(self.df))

            missing_centroids = int(self.df[["Centroid_X", "Centroid_Y"]].isna().any(axis=1).sum())
            plane_text = ", ".join(str(p) for p in selection["plane_ids"])
            if missing_centroids:
                self.status_text.object = (
                    f"⚠️ **Loaded {len(self.df)} cells from {selection['group']} - {selection['series']} "
                    "using cleanup CSVs "
                    f"(planes {plane_text}), but {missing_centroids} centroid values are missing.**"
                )
            else:
                self.status_text.object = (
                    f"✅ **Loaded {len(self.df)} cells from {selection['group']} - {selection['series']} "
                    "using cleanup CSVs "
                    f"(planes {plane_text}).**"
                )

            self.gating_history = {"All_Cells": np.ones(len(self.df), dtype=bool)}
            self.gate_base_history = {"All_Cells": "All_Cells"}
            self.update_gate_selectors()
            self.base_population.value = "All_Cells"

            numeric_cols = self._preferred_numeric_columns()
            self.feature_x.options = numeric_cols
            self.feature_y.options = ["None"] + numeric_cols
            self.feature_z.options = ["None"] + numeric_cols

            default_x = next((col for col in numeric_cols if col.endswith(" corrected") and "DAPI" not in col), None)
            if default_x is None:
                default_x = next((col for col in numeric_cols if col.startswith("nucleus ") and "DAPI" not in col), None)
            if default_x is None and numeric_cols:
                default_x = numeric_cols[0]
            if default_x:
                self.feature_x.value = default_x

            self.update_stats()
            self._set_raw_tif_options()
            self._set_channel_options()
            self.build_spatial_panel()
        except Exception as e:
            self.status_text.object = f"❌ **Error:** {str(e)}"

    def update_gate_selectors(self):
        opts = list(self.gating_history.keys())
        self.base_population.options = opts
        self.highlight_subgroups.options = [o for o in opts if o != "All_Cells"]
        self.remove_gate_select.options = [o for o in opts if o != "All_Cells"]

    def clear_workspace(self, event):
        self.plots_workspace[:] = []
        self.current_global_selection = []
        self.update_spatial_panel()
        self.status_text.object = "Workspace cleared."

    def remove_gate(self, event):
        gate_name = self.remove_gate_select.value
        if gate_name and gate_name in self.gating_history:
            del self.gating_history[gate_name]
            self.gate_base_history.pop(gate_name, None)
            self.update_gate_selectors()
            self.update_stats()
            self.status_text.object = f"Removed gate: {gate_name}"

    def _calculated_gate_inputs(self, action_label):
        if self.df is None:
            self.status_text.object = "⚠️ **Load a sample before calculating a gate.**"
            return None, None, None

        name = self.gate_name_input.value.strip()
        if not name:
            self.status_text.object = f"⚠️ **Enter a gate name before calculating {action_label}.**"
            return None, None, None

        base_gate = self.base_population.value
        subgroups = list(self.highlight_subgroups.value or [])
        if not subgroups:
            self.status_text.object = f"⚠️ **Select at least one highlighted subgroup before calculating {action_label}.**"
            return None, None, None

        return name, base_gate, subgroups

    def _save_calculated_gate(self, name, mask, base_gate, action_label, subgroups):
        self.gating_history[name] = mask
        self.gate_base_history[name] = base_gate
        self.gate_name_input.value = ""
        self.update_gate_selectors()
        self.update_stats()

        selected_indices = np.flatnonzero(mask).astype(int).tolist()
        self._apply_global_selection(selected_indices)

        count = int(mask.sum())
        percent_all = self._format_pct(count, self.gating_history["All_Cells"].sum())
        subgroup_text = ", ".join(subgroups)
        self.status_text.object = (
            f"✅ **Saved {action_label}: {name} "
            f"({count} cells, {percent_all}% of all cells; from {subgroup_text})**"
        )

    def calculate_copositive(self, event):
        name, base_gate, subgroups = self._calculated_gate_inputs("intersection")
        if name is None:
            return

        combined_mask = self.gating_history[base_gate].copy()
        for sg in subgroups:
            combined_mask = combined_mask & self.gating_history[sg]

        self._save_calculated_gate(name, combined_mask, base_gate, "intersection", subgroups)

    def calculate_union(self, event):
        name, base_gate, subgroups = self._calculated_gate_inputs("union")
        if name is None:
            return

        combined_mask = np.zeros(len(self.df), dtype=bool)
        for sg in subgroups:
            combined_mask = combined_mask | self.gating_history[sg]
        combined_mask = combined_mask & self.gating_history[base_gate]

        self._save_calculated_gate(name, combined_mask, base_gate, "union", subgroups)

    def add_2d_plot(self, event=None):
        if self.df is None or not self.feature_x.value:
            return

        x_col = self.feature_x.value
        y_col = self.feature_y.value
        z_col = self.feature_z.value
        x_axis_type = self.x_axis_scale.value
        y_axis_type = self.y_axis_scale.value
        base_gate = self.base_population.value
        subgroups_to_highlight = self.highlight_subgroups.value

        try:
            base_mask = self.gating_history[base_gate]
            subset_df = self.df[base_mask]
            plot_df = subset_df.copy()

            if x_axis_type == "log":
                plot_df = plot_df[pd.to_numeric(plot_df[x_col], errors="coerce") > 0]
            if y_col != "None" and y_axis_type == "log":
                plot_df = plot_df[pd.to_numeric(plot_df[y_col], errors="coerce") > 0]

            if plot_df.empty:
                self.status_text.object = "⚠️ **No positive values are available for the selected log axis plot.**"
                return

            dropped_for_log = len(subset_df) - len(plot_df)
            source = ColumnDataSource(plot_df.to_dict("list"))

            def selection_callback(attr, old, new):
                if not new:
                    self._apply_global_selection([])
                    return
                self._apply_global_selection([source.data["_orig_index"][i] for i in new])

            source.selected.on_change("indices", selection_callback)
            threshold_controls = pn.Row()

            if y_col == "None":
                p = figure(
                    title=f"1D: {x_col} ({base_gate})",
                    tools="pan,wheel_zoom,reset",
                    width=350,
                    height=300,
                    x_axis_type=x_axis_type,
                    y_axis_type=y_axis_type,
                )
                p.xaxis.axis_label = x_col
                p.yaxis.axis_label = "Frequency"

                data = pd.to_numeric(subset_df[x_col], errors="coerce").dropna().values
                if x_axis_type == "log":
                    data = data[data > 0]
                    if len(data) == 0:
                        self.status_text.object = "⚠️ **No positive values are available for the selected log X-axis histogram.**"
                        return

                default_val = float(np.nanmean(data)) if len(data) > 0 else 0.0
                if len(data) > 0:
                    if x_axis_type == "log" and float(np.nanmin(data)) != float(np.nanmax(data)):
                        edges = np.geomspace(float(np.nanmin(data)), float(np.nanmax(data)), 51)
                        hist, edges = np.histogram(data, bins=edges)
                    else:
                        hist, edges = np.histogram(data, bins=50)

                    if y_axis_type == "log":
                        visible = hist > 0
                        p.quad(
                            top=hist[visible],
                            bottom=np.full(int(visible.sum()), 0.5),
                            left=edges[:-1][visible],
                            right=edges[1:][visible],
                            fill_color="skyblue",
                            line_color="white",
                        )
                    else:
                        p.quad(
                            top=hist,
                            bottom=0,
                            left=edges[:-1],
                            right=edges[1:],
                            fill_color="skyblue",
                            line_color="white",
                        )

                    if threshold_otsu is not None:
                        bin_centers = (edges[:-1] + edges[1:]) / 2
                        try:
                            otsu_val = threshold_otsu(hist=(hist, bin_centers))
                            line_bottom = 0.5 if y_axis_type == "log" else 0
                            p.line(
                                [otsu_val, otsu_val],
                                [line_bottom, max(hist)],
                                color="orange",
                                line_width=2,
                                legend_label=f"Otsu: {otsu_val:.2f}",
                            )
                            default_val = float(otsu_val)
                        except Exception:
                            pass

                vline = Span(
                    location=default_val,
                    dimension="height",
                    line_color="red",
                    line_dash="dashed",
                    line_width=2,
                )
                p.add_layout(vline)
                tx = pn.widgets.FloatInput(name=f"{x_col} Thresh", value=default_val, width=120)
                _watch_span_location(tx, vline)
                confirm_threshold_btn = pn.widgets.Button(
                    name="Confirm Threshold",
                    button_type="success",
                    width=140,
                )

                def confirm_threshold(event):
                    threshold = tx.value
                    if threshold is None:
                        self.status_text.object = "⚠️ **Enter a threshold before confirming.**"
                        return
                    if x_axis_type == "log" and threshold <= 0:
                        self.status_text.object = "⚠️ **Log-axis thresholds must be greater than 0.**"
                        return

                    values = pd.to_numeric(subset_df[x_col], errors="coerce")
                    selected_df = subset_df[values > threshold]
                    selected_indices = selected_df["_orig_index"].astype(int).tolist()
                    self._apply_global_selection(selected_indices)

                    percent_parent = self._format_pct(len(selected_indices), len(subset_df))
                    self.status_text.object = (
                        f"✅ **Confirmed threshold:** {x_col} > {threshold:.4g} "
                        f"selected {len(selected_indices)} cells ({percent_parent}% of {base_gate})."
                    )

                confirm_threshold_btn.on_click(confirm_threshold)
                threshold_controls.extend([tx, confirm_threshold_btn])

            else:
                p = figure(
                    title=f"2D: {x_col} vs {y_col} ({base_gate})",
                    tools="pan,wheel_zoom,reset",
                    width=350,
                    height=300,
                    x_axis_type=x_axis_type,
                    y_axis_type=y_axis_type,
                )
                p.xaxis.axis_label = x_col
                p.yaxis.axis_label = y_col

                if z_col == "None":
                    p.scatter(
                        x=x_col,
                        y=y_col,
                        source=source,
                        size=4,
                        alpha=0.3,
                        color="gray",
                        nonselection_alpha=0.1,
                        selection_color="red",
                    )
                else:
                    if not plot_df.empty:
                        z_min = float(plot_df[z_col].min()) if not plot_df[z_col].isna().all() else 0.0
                        z_max = float(plot_df[z_col].max()) if not plot_df[z_col].isna().all() else 1.0
                        if z_min == z_max:
                            z_max += 0.1
                    else:
                        z_min, z_max = 0.0, 1.0

                    mapper = linear_cmap(field_name=z_col, palette=Turbo256, low=z_min, high=z_max)
                    p.scatter(
                        x=x_col,
                        y=y_col,
                        source=source,
                        size=4,
                        alpha=0.6,
                        color=mapper,
                        nonselection_alpha=0.1,
                        selection_color="red",
                    )

                    color_bar = ColorBar(color_mapper=mapper["transform"], width=8, location=(0, 0), title=z_col)
                    p.add_layout(color_bar, "right")

                colors = ["green", "yellow", "magenta", "cyan", "orange"]
                for i, subgroup in enumerate(subgroups_to_highlight):
                    sub_mask = self.gating_history[subgroup]
                    final_mask = base_mask & sub_mask
                    sub_df = self.df[final_mask]
                    if x_axis_type == "log":
                        sub_df = sub_df[pd.to_numeric(sub_df[x_col], errors="coerce") > 0]
                    if y_axis_type == "log":
                        sub_df = sub_df[pd.to_numeric(sub_df[y_col], errors="coerce") > 0]
                    if not sub_df.empty:
                        sub_source = ColumnDataSource(sub_df.to_dict("list"))
                        color = colors[i % len(colors)]
                        p.scatter(
                            x=x_col,
                            y=y_col,
                            source=sub_source,
                            size=5,
                            alpha=0.5,
                            color=color,
                            legend_label=subgroup,
                        )

                if p.legend:
                    p.legend.click_policy = "hide"
                    p.legend.label_text_font_size = "8pt"

                p.add_tools(PolySelectTool(), LassoSelectTool())

                def_x = float(plot_df[x_col].mean()) if not plot_df.empty else 0.0
                def_y = float(plot_df[y_col].mean()) if not plot_df.empty else 0.0
                vline = Span(
                    location=def_x,
                    dimension="height",
                    line_color="red",
                    line_dash="dashed",
                    line_width=2,
                )
                hline = Span(
                    location=def_y,
                    dimension="width",
                    line_color="green",
                    line_dash="dashed",
                    line_width=2,
                )
                p.add_layout(vline)
                p.add_layout(hline)

                tx = pn.widgets.FloatInput(name="X Thresh", value=def_x, width=110)
                ty = pn.widgets.FloatInput(name="Y Thresh", value=def_y, width=110)
                _watch_span_location(tx, vline)
                _watch_span_location(ty, hline)
                threshold_controls.extend([tx, ty])

            remove_btn = pn.widgets.Button(name="Remove Plot", button_type="danger", width=100)
            plot_card = pn.Column(
                pn.Row(threshold_controls, pn.Spacer(), remove_btn),
                pn.pane.Bokeh(p),
                width=380,
                sizing_mode="fixed",
                styles={"background": "#f5f5f5", "padding": "10px"},
            )
            remove_btn.on_click(lambda e: self.plots_workspace.remove(plot_card))
            self.plots_workspace.append(plot_card)
            if dropped_for_log:
                self.status_text.object = f"Added plot. Filtered {dropped_for_log} non-positive points for log axis display."
        except Exception as e:
            self.status_text.object = f"❌ **Error:** {str(e)}"

    def _on_raw_tif_change(self, event):
        if self.df is None:
            return
        self._set_channel_options()
        self.refresh_raw_images()

    def _on_raw_channel_change(self, event):
        if self.df is None:
            return
        self.refresh_raw_images()

    @staticmethod
    def _style_image_figure(fig):
        fig.grid.visible = False
        fig.axis.visible = False
        fig.toolbar.logo = None

    def build_spatial_panel(self):
        self.label_masks = {}
        self.mask_sources = {}
        self.raw_sources = {}
        self.raw_figures = {}
        self.spatial_panel[:] = ["### Image Panel", "Loading per-plane image panel..."]

        if self.df is None or not self.sample_info:
            return

        self.spatial_panel.height = 95 + 450 * len(self.sample_info["plane_ids"])

        rows = [
            pn.pane.Markdown("### Image Panel"),
            pn.Row(
                pn.pane.Markdown("**Selected nuclei mask**", width=430),
                pn.pane.Markdown("**Raw TIFF inspection channel**", width=430),
                width=900,
            )
        ]

        for plane_id in self.sample_info["plane_ids"]:
            labels = self._read_label_mask(plane_id)
            self.label_masks[int(plane_id)] = labels
            height, width = labels.shape

            mask_source = ColumnDataSource({"image": [self._labels_to_rgba(labels)]})
            mask_fig = figure(
                title=f"plane_id {plane_id} (original z {int(plane_id) + 1}): selected nuclei",
                width=430,
                height=430,
                match_aspect=True,
                tools="pan,wheel_zoom,reset,save",
            )
            mask_fig.image_rgba(image="image", x=0, y=0, dw=width, dh=height, source=mask_source)
            self._style_image_figure(mask_fig)
            self.mask_sources[int(plane_id)] = mask_source

            raw = self._raw_image_for_plane(plane_id, labels.shape)
            raw_source = ColumnDataSource({"image": [raw]})
            raw_fig = figure(
                title=self._raw_figure_title(plane_id),
                width=430,
                height=430,
                match_aspect=True,
                tools="pan,wheel_zoom,reset,save",
            )
            raw_fig.image(image="image", x=0, y=0, dw=width, dh=height, source=raw_source, palette=Greys256)
            self._style_image_figure(raw_fig)
            self.raw_sources[int(plane_id)] = raw_source
            self.raw_figures[int(plane_id)] = raw_fig

            rows.append(pn.Row(pn.pane.Bokeh(mask_fig), pn.pane.Bokeh(raw_fig), width=900))

        self.spatial_panel[:] = rows
        self.update_spatial_panel()

    def _raw_figure_title(self, plane_id):
        channel_number = int(self.raw_channel_selector.value or 1)
        channel_label = f"channel {channel_number}"
        for label, value in self.raw_channel_selector.options.items():
            if value == channel_number:
                channel_label = label
                break

        tif_path = self._resolve_raw_tif_path()
        tif_name = tif_path.name if tif_path else "no TIFF selected"
        return f"plane_id {plane_id} (original z {int(plane_id) + 1}): {channel_label} | {tif_name}"

    def _raw_image_for_plane(self, plane_id, fallback_shape):
        try:
            raw = self._read_raw_plane(plane_id)
        except Exception as exc:
            self.status_text.object = f"⚠️ **Raw TIFF display issue:** {exc}"
            raw = None

        if raw is None:
            return np.zeros(fallback_shape, dtype=np.float32)
        return np.flipud(raw.astype(np.float32))

    def refresh_raw_images(self):
        if not self.sample_info:
            return

        for plane_id, source in self.raw_sources.items():
            fallback_shape = self.label_masks[plane_id].shape if plane_id in self.label_masks else (1024, 1024)
            source.data = {"image": [self._raw_image_for_plane(plane_id, fallback_shape)]}
            if plane_id in self.raw_figures:
                self.raw_figures[plane_id].title.text = self._raw_figure_title(plane_id)

    def update_spatial_panel(self, highlight_global_indices=None):
        if self.df is None or not self.mask_sources:
            return

        selected_by_plane = {}
        if highlight_global_indices:
            selected = self.df.iloc[highlight_global_indices]
            for plane_id, plane_df in selected.groupby("plane_id"):
                selected_by_plane[int(plane_id)] = set(plane_df["cell id"].astype(int).tolist())

        for plane_id, source in self.mask_sources.items():
            labels = self.label_masks[plane_id]
            source.data = {"image": [self._labels_to_rgba(labels, selected_by_plane.get(plane_id, set()))]}

    def _apply_global_selection(self, selected_indices):
        self.current_global_selection = [int(index) for index in selected_indices]
        self.update_spatial_panel(highlight_global_indices=self.current_global_selection)

    def save_current_gate(self, event):
        name = self.gate_name_input.value.strip()
        if self.df is None:
            self.status_text.object = "⚠️ **Load a sample before saving a gate.**"
            return
        if not name:
            self.status_text.object = "⚠️ **Enter a gate name before saving.**"
            return
        mask = np.zeros(len(self.df), dtype=bool)
        mask[self.current_global_selection] = True
        self.gating_history[name] = mask
        self.gate_base_history[name] = (
            self.base_population.value
            if self.base_population.value in self.gating_history
            else "All_Cells"
        )
        self.gate_name_input.value = ""
        self.update_gate_selectors()
        self.update_stats()

        count = int(mask.sum())
        percent_all = self._format_pct(count, self.gating_history["All_Cells"].sum())
        self.status_text.object = f"✅ **Saved: {name} ({count} cells, {percent_all}% of all cells)**"

    def _stats_dataframe(self):
        if not self.gating_history:
            return pd.DataFrame(columns=["Gate", "Cell_Count", "Percent_of_All", "Saved_Base", "Percent_of_Saved_Base"])

        total = int(self.gating_history["All_Cells"].sum())
        stats = []
        for gate, mask in self.gating_history.items():
            count = int(mask.sum())
            base_name = self.gate_base_history.get(gate, "All_Cells")
            base_mask = self.gating_history.get(base_name)
            percent_base = np.nan if base_mask is None else self._format_pct(count, int(base_mask.sum()))
            stats.append(
                {
                    "Gate": gate,
                    "Cell_Count": count,
                    "Percent_of_All": self._format_pct(count, total),
                    "Saved_Base": base_name,
                    "Percent_of_Saved_Base": percent_base,
                }
            )
        return pd.DataFrame(stats)

    def update_stats(self):
        self.stats_table.value = self._stats_dataframe()

    def _export_prefix(self):
        if not self.sample_info:
            return "sample"
        return self._slug(f"{self.sample_info['group']}-{self.sample_info['series']}")

    def _analysis_output_paths(self):
        prefix = self._export_prefix()
        out_filename = f"{prefix}_analysis_results.csv"
        summary_filename = f"{prefix}_gate_summary.csv"
        return (
            out_filename,
            summary_filename,
            self.output_dir / out_filename,
            self.output_dir / summary_filename,
        )

    def export_data(self, event):
        if self.df is None or not self.sample_info:
            return

        out_df = self.df.drop(columns=["_orig_index"], errors="ignore").copy()
        for gate, mask in self.gating_history.items():
            if gate != "All_Cells":
                out_df[gate] = mask.astype(int)

        out_filename, summary_filename, out_path, summary_path = self._analysis_output_paths()

        out_df.to_csv(out_path, index=False)
        self._stats_dataframe().to_csv(summary_path, index=False)

        status_msg = f"Saved CSV: {out_filename}<br>Saved gate summary: {summary_filename}"

        self.status_text.object = status_msg

    def append_analysis_csv(self, event):
        if self.df is None or not self.sample_info:
            self.status_text.object = "⚠️ **Load a sample before appending analysis CSVs.**"
            return

        out_filename, summary_filename, out_path, summary_path = self._analysis_output_paths()
        if not out_path.exists():
            self.status_text.object = (
                f"⚠️ **No existing result CSV available to append:** {out_filename}"
            )
            return

        gate_names = [gate for gate in self.gating_history if gate != "All_Cells"]
        if not gate_names:
            self.status_text.object = "⚠️ **No saved gates are available to append.**"
            return

        existing = pd.read_csv(out_path)
        new_gate_names = [gate for gate in gate_names if gate not in existing.columns]
        skipped_gate_names = [gate for gate in gate_names if gate in existing.columns]
        if not new_gate_names:
            skipped_text = ", ".join(skipped_gate_names)
            self.status_text.object = (
                "⚠️ **No new gates appended.** "
                f"These gate column(s) already exist in {out_filename}: {skipped_text}"
            )
            return

        current = self.df.drop(columns=["_orig_index"], errors="ignore").copy()
        key_cols = [
            col
            for col in ["file_id", "series_id", "plane_id", "cell id"]
            if col in existing.columns and col in current.columns
        ]

        if key_cols and not existing[key_cols].duplicated().any() and not current[key_cols].duplicated().any():
            gate_table = current[key_cols].copy()
            for gate in new_gate_names:
                gate_table[gate] = self.gating_history[gate].astype(int)

            existing_index = pd.MultiIndex.from_frame(existing[key_cols])
            gate_lookup = gate_table.set_index(key_cols)
            for gate in new_gate_names:
                appended = existing_index.map(gate_lookup[gate])
                if appended.isna().any():
                    missing_count = int(appended.isna().sum())
                    self.status_text.object = (
                        f"⚠️ **Append failed:** {missing_count} row(s) in {out_filename} "
                        "could not be matched to the current sample by file/series/plane/cell id."
                    )
                    return
                existing[gate] = appended.astype(int)
        elif len(existing) == len(current):
            for gate in new_gate_names:
                existing[gate] = self.gating_history[gate].astype(int)
        else:
            self.status_text.object = (
                f"⚠️ **Append failed:** {out_filename} has {len(existing)} rows, "
                f"but the current sample has {len(current)} rows and no unique cell-id key could be used."
            )
            return

        existing.to_csv(out_path, index=False)

        appended_summary = self._stats_dataframe()
        appended_summary = appended_summary[appended_summary["Gate"].isin(new_gate_names)]
        if summary_path.exists():
            existing_summary = pd.read_csv(summary_path)
            if "Gate" in existing_summary.columns:
                appended_summary = appended_summary[
                    ~appended_summary["Gate"].isin(existing_summary["Gate"].astype(str))
                ]
                summary_out = pd.concat([existing_summary, appended_summary], ignore_index=True)
            else:
                summary_out = pd.concat([existing_summary, appended_summary], ignore_index=True)
        else:
            summary_out = appended_summary
        summary_out.to_csv(summary_path, index=False)

        appended_text = ", ".join(new_gate_names)
        status_msg = (
            f"Appended gate column(s) to {out_filename}: {appended_text}<br>"
            f"Updated gate summary: {summary_filename}"
        )
        if skipped_gate_names:
            status_msg += f"<br>Skipped existing gate column(s): {', '.join(skipped_gate_names)}"
        self.status_text.object = status_msg

    def view(self):
        controls = pn.Column(
            "### StarDist Plane Gating Tool",
            self.file_selector,
            self.status_text,
            pn.layout.Divider(),
            self.base_population,
            self.highlight_subgroups,
            self.gate_name_input,
            self.save_gate_btn,
            pn.Row(self.calc_copos_btn, self.calc_union_btn),
            pn.layout.Divider(),
            pn.Row(self.feature_x, self.feature_y),
            self.feature_z,
            pn.Row(self.x_axis_scale, self.y_axis_scale),
            pn.Row(self.add_plot_btn, self.clear_plots_btn),
            pn.layout.Divider(),
            "**Image Panel**",
            self.raw_tif_selector,
            self.raw_channel_selector,
            pn.layout.Divider(),
            "**Manage Gates**",
            self.remove_gate_select,
            self.remove_gate_btn,
            self.stats_table,
            self.export_csv_btn,
            self.append_csv_btn,
            width=350,
        )
        workspace = pn.Column(
            self.plots_workspace,
            pn.layout.Divider(),
            self.spatial_panel,
            sizing_mode="stretch_width",
        )
        return pn.Row(controls, workspace, sizing_mode="stretch_width")


tool = FluoPanel()
app = tool.view()
app.servable()

if __name__ == "__main__":
    app.show()
