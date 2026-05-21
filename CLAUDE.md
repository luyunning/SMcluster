# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Run

```bash
# Build the Docker image
docker build -t smcluster .

# Run with docker-compose (maps port 3838, mounts workspace)
docker compose up -d

# The Shiny app starts on http://localhost:3838
# Entry point: R -e "shiny::runApp('/app', host='0.0.0.0', port=3838)"
```

No lint or test framework is configured in this project.

## Paper reference

Lu Y, Mei Z, Deng H, Zhao Y, Feng C, Liu S. "Benchmarking Spatial Clustering Methods for Mass Spectrometry-Based Spatial Metabolomics." The associated study benchmarks all 30 methods across 12 heterogeneous MSI datasets, proposes the dual-metric evaluation framework (PAS + median-η²), and identifies SSC and DRSC as top-performing methods that balance spatial continuity and inter-cluster metabolic heterogeneity.

## Architecture

SMCluster is a **Shiny dashboard** (R) for spatial metabolomics clustering, orchestrating 30 Python clustering algorithms in a batch-comparison workflow. It implements the dual-metric evaluation framework (PAS + median-η²) described in the associated benchmarking study. The platform is deployed at https://metax.genomics.cn/app/smcluster.

### Data flow

1. **Upload** (`S_Upload.R`) — User uploads a peak intensity CSV (columns: `X, Y, ion_1, ion_2, ...`). The file is copied to `workspace/<project_name>/raw/` and becomes the project input.
2. **Preprocessing** (`S_Preprocess.R`) — Computes Spatial Noise Scores (SNS) per ion, optionally filters low-quality ions, writes a filtered CSV to `workspace/<project_name>/filter_sns_topN/`.
3. **Clustering** (`S_Clustering.R`) — Reads `methods.csv` (30 methods with CLI defaults), builds a run queue, and executes each method asynchronously via `callr::r_bg()`. The worker process runs:
   - `init.py` — loads the CSV, builds an AnnData `.h5ad` file
   - Per-method script (e.g., `Banksy_rpy2.py`) — runs the algorithm, writes `labels.csv` + `metrics.csv` to `Clustering_Results/<method_name>/`
   - R merge step — combines all `labels.csv` files into `merged_vectors.csv`
4. **Evaluation** (`S_Evaluation.R`) — Reads all `metrics.csv` files from `Clustering_Results/`, renders the dual-metric evaluation framework: ranked bar charts for PAS (spatial continuity) and median-η² (inter-cluster metabolic heterogeneity), scatter plots with pass/fail quadrants, spatial clustering maps, and NMI similarity heatmaps. The benchmarking study identified SSC and DRSC as the most robust methods across datasets.

### Key files

| File | Role |
|------|------|
| `app.R` | Shiny entry point: loads all libraries, defines `PYTHON_PATH` and `SCRIPT_DIR` globals, assembles UI shell (`dashboardPage`), and sources all server modules into a shared environment |
| `server/S_Upload.R` | Initializes projects, defines the shared `rv` reactiveValues list consumed by all downstream modules |
| `server/S_Clustering.R` | Run queue management, CLI arg parsing/merging, async worker lifecycle |
| `server/S_Evaluation.R` | All result visualizations and metric collection |
| `scripts/methods.csv` | Registry: `method_name, script_name, default_parameters`. Each row maps a display name to a Python script with CLI defaults |
| `scripts/run_experiment_framework.py` | Shared Python utilities: Optuna study orchestration, memory tracking, CLI parsing. Imported by most method scripts |
| `scripts/init.py` | Converts input CSV to AnnData `.h5ad` (used by every clustering run) |
| `calculate_metrics.py` | Post-hoc metric calculator: PAS (spatial continuity), GeoDetector q / median-η² (inter-cluster heterogeneity), spatial boundary plots. Consumed by the R worker pipeline |
| `collect_results.R` | Standalone R script: merges all `labels.csv` files into `combined_labels_<date>.csv` and `all_runs_metrics_<date>.csv` |

### Reactive state sharing

All server modules are `source()`-d into the **same environment** (not isolated). The shared `rv` reactiveValues list (defined in `S_Upload.R`) is the single source of truth for project state (`rv$project_dir`, `rv$peak_data`, `rv$methods_df`, run queue, metrics, etc.). Modules read and write `rv` freely — there is no module boundary or encapsulation.

### Python integration

R calls Python scripts via `system2(cl_python(), args = c(script_path, cli_args))` inside the `callr::r_bg()` worker. Python scripts use argparse for CLI parameters. The Python interpreter path is hardcoded in `app.R` as `PYTHON_PATH <- "/opt/conda/envs/app/bin/python"`.

### Clustering method scripts

Each Python script in `scripts/` follows a convention:
- Accepts `--input_dir`, `--dataname`, `--runname` (from `run_experiment_framework.py`)
- Reads the `.h5ad` file produced by `init.py`
- Writes output to `Clustering_Results/<runname>/`
- Produces `labels.csv` (columns: `x, y, label`) and `metrics.csv` (columns: `metric, value`)

### Docker image

Based on `continuumio/miniconda3`, adds R via apt, creates a conda env from `env/environment.yml` (Python 3.10 + scientific stack), installs PyTorch/PyG ecosystem via pip, then installs R packages from CRAN. The Banksy R package is installed from a local source in `scripts/Banksy`.

### Global constants (edit for deployment)

Defined in `app.R`:
- `PYTHON_PATH` — absolute path to the Python interpreter (`/opt/conda/envs/app/bin/python`)
- `SCRIPT_DIR` — directory containing `methods.csv` and all Python scripts (`./scripts`)
