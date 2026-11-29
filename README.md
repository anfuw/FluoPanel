# FluoPanel

FluoPanel is an interactive tool for exploring multichannel fluorescence measurements from segmented microscopy images. It links intensity-based cell selection to per-plane nucleus masks and displays the original immunostaining image alongside the masks, so you can inspect which nuclei belong to a selected population.


<img width="925" height="819" alt="Screenshot 2026-11-29 at 01 36 55" src="https://github.com/user-attachments/assets/4119a57a-53fa-4251-9f5f-7dfc5c7bfa35" />



The current workflow uses these two scripts, in order:

1. [`main/1_stardist2D_prepare_cleanup_csvs.py`](main/1_stardist2D_prepare_cleanup_csvs.py): filter small nuclei, calculate DAPI-based depth correction factors, reconstruct nucleus centroids, and prepare cleaned measurement tables.
2. [`main/2_FluoPanel.py`](main/2_FluoPanel.py): launch the stable interactive application for plotting, gating, image inspection, and CSV export.

FluoPanel starts from existing StarDist segmentation labels and per-object measurements. These scripts do not perform segmentation. The environment below covers this two-script workflow; StarDist, TensorFlow, and a GPU are not required to run it.

## Installation

Both FluoJo and FluoPanel use the same **`bokeh` Conda environment**. Their `bokeh_environment.yml` files are identical: create the environment once, then reuse it for either application.

The shared environment includes Python 3.11, NumPy, pandas, Panel, Bokeh, scikit-image, scikit-learn, Plotly, Pillow, tifffile, and imagecodecs. Core versions match the locally checked environment, including **Panel 1.8.10 / Bokeh 3.9.0 / Plotly 6.6.0 / Pillow 12.2.0**. It covers the current preparation scripts and dashboards in both repositories. Segmentation outputs must already exist; Cellpose, StarDist, TensorFlow, and Jupyter are not required to run these workflows.

Install [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html) through Miniconda or Anaconda, and Git if you want to clone the repository. In a terminal (Anaconda Prompt on Windows), get the code:

```bash
git clone https://github.com/anfuw/FluoPanel.git
cd FluoPanel
```

If you downloaded a ZIP, extract it and open a terminal in the extracted `FluoPanel` directory instead.

### First installation

If you do not already have a `bokeh` environment, create it from [`bokeh_environment.yml`](bokeh_environment.yml):

```bash
conda env create --file bokeh_environment.yml
conda activate bokeh
```

### Existing shared environment

If you already use `bokeh` for FluoJo or FluoPanel, update it from this repository instead of creating it again:

```bash
conda env update --name bokeh --file bokeh_environment.yml
conda activate bokeh
```

Run the update from either repository; the files specify the same dependencies. This updates the shared environment used by both applications. The command omits `--prune` to retain additional installed packages where compatible.

Check the shared dependencies:

```bash
python -c "import numpy, pandas, panel, bokeh, skimage, sklearn, plotly, PIL, tifffile, imagecodecs; print('FluoJo and FluoPanel dependencies are ready')"
```

For later sessions, run `conda activate bokeh` and follow the application's launch instructions below. The YAML specifies application dependencies without a machine-specific `prefix` or operating-system library pins; Conda resolves platform-specific builds. See the [Conda environment guide](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html) for environment management.

## Prepare your dataset folder

**Both scripts read data from the terminal's current working directory.** Run them from your dataset folder, using the path to the scripts in your FluoPanel checkout. The dataset folder and repository can be in different locations.

Expected layout, illustrated with one sample and two planes:

```text
my_dataset/
├── filelist.csv
├── control/
│   └── sample_serie_1.tif
└── seg-processing/
    ├── serieslist.csv
    ├── labels-0-0-0.csv
    ├── labels-0-0-0.tif
    ├── labels-0-0-1.csv
    └── labels-0-0-1.tif
```

The three numbers in each label filename are `file_id`, `series_id`, and `plane_id`. Use integer IDs without leading zeros, consistently across filenames and metadata. For raw image inspection, `plane_id` is a zero-based z-plane index: plane `0` is the first z-plane.

### Metadata

`filelist.csv` must contain `file_id` and `group`. Add `channel1`, `channel2`, etc. in the order of the raw TIFF channels to provide channel names and a fallback channel count:

```csv
file_id,group,channel1,channel2,channel3
0,control,DAPI,MarkerA,MarkerB
```

`seg-processing/serieslist.csv` must contain `file_id`, `series_id`, and `series`:

```csv
file_id,series_id,series
0,0,serie_1
```

Use one metadata row per file and one per `(file_id, series_id)` pair. The application groups all available cleaned planes for each pair into one sample. Both metadata files are required by the app, although the preparation script can run without them. `records.csv` and `planelist.csv` are not required by this workflow.

### Measurement CSVs and label TIFFs

Each `labels-<file_id>-<series_id>-<plane_id>.csv` needs:

| Column | Purpose |
| --- | --- |
| `cell id` | Integer object label matching the nucleus label TIFF; unique within a plane. |
| `nucleus area` | Nucleus area in pixels, required for the default area filter. |
| `nucleus DAPI` | Nuclear DAPI intensity used to calculate the depth correction. |
| `nucleus <marker>` / `cell <marker>` | Additional measurements to inspect and gate. |
| `file_id`, `series_id`, `plane_id` | Optional in the raw CSV; if present, they must match the filename. |

Column names are case-sensitive where shown. The preparation script retains measurements beginning with `nucleus ` or `cell `; other measurement names are not carried into the cleaned table.

Each CSV needs a TIFF with the same filename stem. Background must have label `0`. A single-page 2D nucleus label image is supported; for a two-page label TIFF, the **second page (index 1)** must contain the nucleus labels. These are integer segmentation masks, rather than RGB previews. Centroids are calculated from these labels and matched to `cell id`.

### Original images for inspection

Put original `.tif` files in an immediate subfolder of the dataset folder. Automatic detection looks inside the folder named by `group`, first for a filename containing the `series` value, then for `serie_<series_id + 1>`. If several files match, it uses the first in sorted order; check the **Inspection TIFF** selector and choose the correct file when necessary.

Raw image reading assumes a multipage TIFF with channels varying fastest within each z-plane: all channels for z-plane 0, then all channels for z-plane 1, and so on. The reader uses ImageJ-style `channels`/`slices` metadata (or `SizeC`/`SizeZ` values), with channel names from `filelist.csv` as a fallback. Arbitrary OME-TIFF axis orders and time series are not handled automatically. The raw image planes must correspond to the label masks in position and orientation.

## Step 1 — Prepare the cleaned CSVs

Activate the environment and change to your dataset folder. Replace the two example paths with your actual paths:

```bash
conda activate bokeh
cd "/path/to/my_dataset"
python "/path/to/FluoPanel/main/1_stardist2D_prepare_cleanup_csvs.py"
```

Before running, review these settings near the top of the preparation script:

| Setting | Default | Meaning |
| --- | --- | --- |
| `MIN_NUCLEUS_AREA_PIXELS` | `200` | Keep rows with `nucleus area >= 200`; set to `0` or `None` to disable the filter. |
| `DAPI_COLUMN` | `"nucleus DAPI"` | Column used for the correction baseline. |
| `NUCLEUS_LABEL_CHANNEL_INDEX` | `1` | Nucleus page used during centroid reconstruction. Keep the nucleus mask on page 2 for compatibility with the app's multipage label reader. |

The area filter is applied **before** calculating DAPI means and writing cleaned CSVs. For each `(file_id, series_id)` sample, the smallest available `plane_id` is treated as the shallowest plane:

```text
DAPI baseline = mean nucleus DAPI in the shallowest available plane
correction factor for a plane = mean nucleus DAPI in that plane / DAPI baseline
corrected measurement = raw measurement / correction factor
```

The script preserves raw measurements and adds a ` corrected` column for each retained nucleus/cell measurement whose name does not contain `area`, including DAPI. It also adds centroids, sample metadata, and correction-factor columns. `Centroid_X` and `Centroid_Y` are pixel coordinates; `Centroid_Z` is the plane index, not a physical depth.

Check that retained cells remain in each plane and that DAPI baselines and correction factors are finite and positive. The script does not guard against zero or invalid baselines. This correction assumes plane-wise DAPI differences are a suitable reference for intensity adjustment; assess that assumption for your experiment.

Outputs are written inside `seg-processing/`:

- `z_correction_factors.csv`: per-plane DAPI means, baselines, factors, and area-filter counts.
- `labels-<file_id>-<series_id>-<plane_id>-cleanup.csv`: cleaned per-plane measurements and centroids.

The terminal reports filtered cell counts and any unmatched centroids. Rerunning preparation overwrites these generated CSVs.

## Step 2 — Launch FluoPanel

**Stay in the dataset folder** and launch the stable app with this command, replacing the repository path:

```bash
panel serve "/path/to/FluoPanel/main/2_FluoPanel.py" --show --address localhost --port 5006
```

This uses [Panel's server command](https://panel.holoviz.org/how_to/server/commandline.html) and opens the app in your browser. If a browser window does not open, visit [http://localhost:5006/2_FluoPanel](http://localhost:5006/2_FluoPanel). Keep the terminal running while using the app; press `Ctrl+C` in that terminal to stop it.

For subsequent sessions, run `conda activate bokeh`, change to the same dataset folder, and run the launch command again. Repeat preparation when the source measurements or preparation settings change.

## Select and inspect cells

1. Choose **Select Sample**. FluoPanel loads the sample's cleaned CSVs across all available planes. `All_Cells` contains all rows retained after preparation.
2. Set **Base Population (Parent Gate)** to `All_Cells` or a saved gate. Choose **Feature X** and **Feature Y**; use `None` for Feature Y to make a 1D histogram. Features ending in ` corrected` contain the DAPI-adjusted values. **Feature Color (Z - Optional)** colours a 2D scatter plot by another measurement; it does not create a third spatial axis.
3. Set linear or log axes, then click **Add Plot to Workspace**. Settings are captured when a plot is added; add a new plot after changing features, parent populations, or subgroup overlays. Log axes exclude non-positive values from that plot.
4. On a **2D plot**, use the toolbar's polygon or lasso selection tool to select cells. The selected points are highlighted, and their nucleus labels appear red in the image panel. **X Thresh** and **Y Thresh** move reference lines only; they do not select cells or create a quadrant gate.
5. Inspect the selected nuclei alongside the original image using **Inspection TIFF** and **Inspection Channel**. The image panel displays one mask/raw-image pair per plane.
6. Enter a unique **Gate Name**, such as `MarkerA_high`, and click **Save Current Gate**. The latest active selection is saved. Reusing a gate name replaces that gate; avoid names that duplicate measurement columns.

For a **1D histogram**, adjust the threshold and click **Confirm Threshold** to select cells whose value is strictly greater than the threshold. Then save that selection as a named gate. When available, Otsu's method supplies an initial suggestion; changing the number alone does not confirm the selection.

Saved gates can be used as parent populations or selected in **Highlight Subgroups (2D only)** before adding a new scatter plot. These coloured overlays show gate membership; selecting an overlay or hiding its legend entry does not filter the CSV export. To combine saved gates, select them under **Highlight Subgroups**, enter a new gate name, and click **Intersect Gates** or **Union Gates**. Both operations are restricted to the chosen parent population.

The statistics table reports each gate's count, percentage of `All_Cells`, saved parent, and percentage of that saved parent. Gates and selections are held in the current session: selecting another sample or restarting the app resets them. Export before switching samples. Counts are per-plane segmented objects; the workflow does not merge repeated appearances of a nucleus across z-planes into unique 3D cells.

## Export results and keep only selected cells

Click **Export Analysis CSV** to write two files to the dataset's `interactive_quantification_results/` folder:

| File | Contents |
| --- | --- |
| `<group>-<series>_analysis_results.csv` | All loaded cells, raw/corrected measurements, metadata, and a `1`/`0` membership column for each saved gate. |
| `<group>-<series>_gate_summary.csv` | Gate counts and percentages. |

Spaces and other special characters in the sample prefix are replaced with underscores. Files are saved on the computer running FluoPanel, and a later export of the same sample overwrites them.

**The current app exports all loaded cells. It does not automatically restrict the export to highlighted points, the selected parent population, or highlighted subgroup overlays.** To obtain a CSV containing only cells selected on a 2D plot:

1. Select the cells with the polygon or lasso tool.
2. Save the selection as a named gate, for example `Selected_cells`.
3. Click **Export Analysis CSV**.
4. Keep only rows where the `Selected_cells` column equals `1`.

For example, run Python in the activated `bokeh` environment and execute the following, replacing the filename and gate name with yours. Relative paths assume you are still in the dataset folder:

```python
from pathlib import Path
import pandas as pd

input_csv = Path("interactive_quantification_results/control-serie_1_analysis_results.csv")
gate_name = "Selected_cells"

results = pd.read_csv(input_csv)
selected = results.loc[results[gate_name].eq(1)].copy()
output_csv = input_csv.with_name(input_csv.stem + "_selected_only.csv")
selected.to_csv(output_csv, index=False)
print(f"Saved {len(selected)} selected cells to {output_csv}")
```

To include several saved subgroups, first create a named union or intersection in the app, export, and filter on that new gate's column. Unsaved selections are not recorded in the analysis CSV. The exported membership tables do not restore an interactive gating session.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| `panel: command not found` or a missing Python module | Activate `bokeh` in the terminal used to launch the app. |
| Missing `seg-processing/` or metadata | Change to the dataset folder before running either script; check filenames and required columns. |
| No samples or a message asking for `prepare_cleanup_csvs.ipynb` | Run `main/1_stardist2D_prepare_cleanup_csvs.py` first. That message uses the old notebook name. |
| Missing centroids or labels | Check that each measurement CSV has a matching label TIFF and that `cell id` matches the nucleus labels on the expected page. |
| Empty or invalid corrected values | Check the area-filter counts, `nucleus DAPI`, and `z_correction_factors.csv` for empty planes, zeros, or non-finite values. |
| Blank or incorrect raw image | Choose the correct **Inspection TIFF** and channel; check the group folder, `.tif` extension, channel count, zero-based plane IDs, and TIFF frame order. |
| Points disappear on log axes | Zero and negative values cannot be displayed on a log axis; use linear axes to inspect them. |
| Threshold changes do not select cells | In 1D, click **Confirm Threshold**. In 2D, use polygon/lasso selection; threshold lines are visual guides. |
| CSV contains unselected cells | Save the selection as a gate and filter its exported membership column to `1`, as shown above. |
| Port `5006` is already in use | Launch with `--port 5007` and use the URL printed in the terminal. |

## Repository layout

- `main/`: the current preparation script and stable interactive app documented here.
- `bokeh_environment.yml`: shared dependencies for the current FluoJo and FluoPanel workflows; keep identical in both repositories.
- `legacy_versions/`: earlier implementations retained for reference.
- `quantification/` and `misc/`: additional analysis scripts outside this workflow.

## Note

This project was developed with AI-assisted coding, with AI tools supporting code development and documentation.
