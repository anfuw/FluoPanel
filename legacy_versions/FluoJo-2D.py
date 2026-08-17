import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import plotly.graph_objects as go
from bokeh.models import ColumnDataSource, PolySelectTool, LassoSelectTool, Span, ColorBar
from bokeh.palettes import Turbo256
from bokeh.plotting import figure
from bokeh.transform import linear_cmap

try:
    from skimage.filters import threshold_otsu
except ImportError:
    threshold_otsu = None


pn.extension("plotly", sizing_mode="stretch_width")


LABEL_CLEANUP_RE = re.compile(r"^labels-(?P<file_id>\d+)-(?P<series_id>\d+)-(?P<plane_id>\d+)-cleanup\.csv$")


class FluoJo:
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
        self.current_global_selection = []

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
            name="Calculate Co-positivity (Base ∩ Highlights)",
            button_type="success",
        )
        self.calc_copos_btn.on_click(self.calculate_copositive)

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

        self.status_text = pn.pane.Markdown("Status: Ready to load data.")

        self.file_selector.param.watch(self.load_data, "value")
        self.base_population.param.watch(lambda event: self.update_stats(), "value")

        self.plots_workspace = pn.FlexBox(align_items="start", justify_content="start")
        self.plot_3d_pane = pn.pane.Plotly()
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
                f"Cleanup CSVs must contain imported centroid columns for 3D plotting. Missing: {missing_cols}"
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
        area_cols = [col for col in ["nucleus area"] if col in numeric_cols]
        nucleus_intensities = [
            col
            for col in numeric_cols
            if col not in metadata
            and col.lower().startswith("nucleus ")
            and "area" not in col.lower()
        ]
        corrected = [col for col in nucleus_intensities if col.endswith(" corrected")]
        raw = [col for col in nucleus_intensities if not col.endswith(" corrected")]
        return centroid_cols + area_cols + corrected + raw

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
            self.update_3d_plot()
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
        self.update_3d_plot()
        self.status_text.object = "Workspace cleared."

    def remove_gate(self, event):
        gate_name = self.remove_gate_select.value
        if gate_name and gate_name in self.gating_history:
            del self.gating_history[gate_name]
            self.update_gate_selectors()
            self.update_stats()
            self.status_text.object = f"Removed gate: {gate_name}"

    def calculate_copositive(self, event):
        base_gate = self.base_population.value
        subgroups = self.highlight_subgroups.value

        if not subgroups:
            self.status_text.object = "⚠️ **Please select at least one highlighted subgroup to calculate co-positivity.**"
            return

        combined_mask = self.gating_history[base_gate].copy()
        for sg in subgroups:
            combined_mask = combined_mask & self.gating_history[sg]

        new_gate_name = f"{base_gate} -> {' + '.join(subgroups)}"

        self.gating_history[new_gate_name] = combined_mask
        self.update_gate_selectors()
        self.update_stats()

        cell_count = int(combined_mask.sum())
        percent_all = self._format_pct(cell_count, self.gating_history["All_Cells"].sum())
        self.status_text.object = (
            f"✅ **Calculated co-positivity: {new_gate_name} "
            f"({cell_count} cells, {percent_all}% of all cells)**"
        )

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
                    self.current_global_selection = []
                    self.update_3d_plot(base_mask=base_mask, parent_name=base_gate)
                    return
                self.current_global_selection = [source.data["_orig_index"][i] for i in new]
                self.update_3d_plot(
                    base_mask=base_mask,
                    parent_name=base_gate,
                    highlight_global_indices=self.current_global_selection,
                )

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
                tx.param.watch(lambda e: setattr(vline, "location", e.new), "value")
                threshold_controls.append(tx)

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
                tx.param.watch(lambda e: setattr(vline, "location", e.new), "value")
                ty.param.watch(lambda e: setattr(hline, "location", e.new), "value")
                threshold_controls.extend([tx, ty])

            remove_btn = pn.widgets.Button(name="Remove Plot", button_type="danger", width=100)
            plot_card = pn.Column(
                pn.Row(threshold_controls, pn.Spacer(), remove_btn),
                pn.pane.Bokeh(p),
                styles={"background": "#f5f5f5", "padding": "10px"},
            )
            remove_btn.on_click(lambda e: self.plots_workspace.remove(plot_card))
            self.plots_workspace.append(plot_card)
            if dropped_for_log:
                self.status_text.object = f"Added plot. Filtered {dropped_for_log} non-positive points for log axis display."
        except Exception as e:
            self.status_text.object = f"❌ **Error:** {str(e)}"

    def update_3d_plot(self, base_mask=None, parent_name="All_Cells", highlight_global_indices=None):
        if self.df is None:
            return
        if base_mask is None:
            base_mask = np.ones(len(self.df), dtype=bool)

        subset_df = self.df[base_mask]
        traces = []

        if not np.all(base_mask):
            other = self.df[~base_mask]
            traces.append(
                go.Scatter3d(
                    x=other["Centroid_X"],
                    y=other["Centroid_Y"],
                    z=other["Centroid_Z"],
                    mode="markers",
                    marker=dict(size=2, color="gray", opacity=0.2),
                    name="Context",
                )
            )

        traces.append(
            go.Scatter3d(
                x=subset_df["Centroid_X"],
                y=subset_df["Centroid_Y"],
                z=subset_df["Centroid_Z"],
                mode="markers",
                marker=dict(size=3, color="steelblue", opacity=0.5),
                name=parent_name,
            )
        )

        if highlight_global_indices:
            hl = self.df.iloc[highlight_global_indices]
            traces.append(
                go.Scatter3d(
                    x=hl["Centroid_X"],
                    y=hl["Centroid_Y"],
                    z=hl["Centroid_Z"],
                    mode="markers",
                    marker=dict(size=4, color="red", opacity=1.0),
                    name="Selection",
                )
            )

        title_sample = ""
        if self.sample_info is not None:
            title_sample = f"{self.sample_info['group']} - {self.sample_info['series']} | "

        fig = go.Figure(data=traces)
        fig.update_layout(
            title=f"{title_sample}XY + Plane Map (Parent: {parent_name})",
            scene=dict(
                xaxis_title="X",
                yaxis_title="Y",
                zaxis_title="Plane ID",
                aspectmode="cube",
                aspectratio=dict(x=1, y=1, z=1),
            ),
            width=500,
            height=450,
            margin=dict(l=0, r=0, b=0, t=30),
            uirevision="constant",
        )
        self.plot_3d_pane.object = fig

    def save_current_gate(self, event):
        name = self.gate_name_input.value.strip()
        if not name or not self.current_global_selection:
            return
        mask = np.zeros(len(self.df), dtype=bool)
        mask[self.current_global_selection] = True
        self.gating_history[name] = mask
        self.gate_name_input.value = ""
        self.update_gate_selectors()
        self.update_stats()

        count = int(mask.sum())
        percent_all = self._format_pct(count, self.gating_history["All_Cells"].sum())
        self.status_text.object = f"✅ **Saved: {name} ({count} cells, {percent_all}% of all cells)**"

    def _stats_dataframe(self):
        if not self.gating_history:
            return pd.DataFrame(columns=["Gate", "Cell_Count", "Percent_of_All", "Current_Base", "Percent_of_Current_Base"])

        total = int(self.gating_history["All_Cells"].sum())
        base_name = self.base_population.value if self.base_population.value in self.gating_history else "All_Cells"
        base_total = int(self.gating_history[base_name].sum())
        stats = []
        for gate, mask in self.gating_history.items():
            count = int(mask.sum())
            stats.append(
                {
                    "Gate": gate,
                    "Cell_Count": count,
                    "Percent_of_All": self._format_pct(count, total),
                    "Current_Base": base_name,
                    "Percent_of_Current_Base": self._format_pct(count, base_total),
                }
            )
        return pd.DataFrame(stats)

    def update_stats(self):
        self.stats_table.value = self._stats_dataframe()

    def _export_prefix(self):
        if not self.sample_info:
            return "sample"
        return self._slug(f"{self.sample_info['group']}-{self.sample_info['series']}")

    def export_data(self, event):
        if self.df is None or not self.sample_info:
            return

        out_df = self.df.drop(columns=["_orig_index"], errors="ignore").copy()
        for gate, mask in self.gating_history.items():
            if gate != "All_Cells":
                out_df[gate] = mask.astype(int)

        prefix = self._export_prefix()
        out_filename = f"{prefix}_analysis_results.csv"
        summary_filename = f"{prefix}_gate_summary.csv"
        out_path = self.output_dir / out_filename
        summary_path = self.output_dir / summary_filename

        out_df.to_csv(out_path, index=False)
        self._stats_dataframe().to_csv(summary_path, index=False)

        status_msg = f"Saved CSV: {out_filename}<br>Saved gate summary: {summary_filename}"

        if len(self.plots_workspace) > 0 or self.plot_3d_pane.object is not None:
            try:
                html_filename = f"{prefix}_workspace_plots.html"
                html_path = self.output_dir / html_filename

                export_layout = pn.Column(
                    f"## Spatial Gating Analysis Plots: {self.sample_info['group']} - {self.sample_info['series']}",
                    pn.Row(self.plots_workspace.clone(), self.plot_3d_pane.clone()),
                )

                export_layout.save(str(html_path), title=f"{prefix} Gating Plots")
                status_msg = (
                    f"Saved CSV: {out_filename}<br>"
                    f"Saved gate summary: {summary_filename}<br>"
                    f"Saved plots: {html_filename}"
                )
            except Exception as e:
                status_msg = (
                    f"Saved CSV: {out_filename}<br>"
                    f"Saved gate summary: {summary_filename}<br>"
                    f"Plot export failed: {str(e)}"
                )

        self.status_text.object = status_msg

    def view(self):
        controls = pn.Column(
            "### StarDist Plane Gating Tool",
            self.file_selector,
            self.status_text,
            pn.layout.Divider(),
            self.base_population,
            self.highlight_subgroups,
            self.calc_copos_btn,
            pn.Row(self.feature_x, self.feature_y),
            self.feature_z,
            pn.Row(self.x_axis_scale, self.y_axis_scale),
            pn.Row(self.add_plot_btn, self.clear_plots_btn),
            pn.layout.Divider(),
            self.gate_name_input,
            self.save_gate_btn,
            pn.layout.Divider(),
            "**Manage Gates**",
            self.remove_gate_select,
            self.remove_gate_btn,
            self.stats_table,
            self.export_csv_btn,
            width=350,
        )
        return pn.Row(controls, self.plots_workspace, self.plot_3d_pane)


tool = FluoJo()
app = tool.view()
app.servable()

if __name__ == "__main__":
    app.show()
