# =============================================================================
# run_experiment_framework.py
#
# Shared utilities for the SetSeed spatial clustering benchmark.
# Every method script imports from this module to avoid boilerplate duplication.
#
# Public API
# ----------
# monitor_peak_memory()          -- context manager: RSS peak tracking
# build_arg_parser()             -- project-level CLI (--input_dir, --dataname, --runname)
# build_sqlite_storage(...)      -- build Optuna SQLite URL from input_dir + dataname
# build_manual_parser(...)       -- build argparse parser for trial_manuals keys
# apply_manual_overrides(...)    -- overwrite trial_manuals values from CLI args
# save_trial_results(...)        -- persist labels + timing attrs on an Optuna trial
# create_or_reset_study(...)     -- create (or wipe-and-recreate) an Optuna study
# res_search_fixed_clus_binary() -- binary-search Leiden/Louvain resolution
# run_optuna(...)                -- top-level orchestrator: run study + save h5ad
# check_and_adjust_matrix_memory() -- auto-downcast expression matrix dtype
# =============================================================================

import os
import time
import threading
import warnings
import hashlib
import argparse
from contextlib import contextmanager
from typing import Optional, Union

import numpy as np
import pandas as pd
import scanpy as sc
import optuna
import psutil


# ---------------------------------------------------------------------------
# monitor_peak_memory
# ---------------------------------------------------------------------------

def monitor_peak_memory(interval: float = 0.1, timeout: Optional[float] = None):
    """
    Context manager that tracks the RSS peak memory of the current process
    while the body of the ``with`` block executes.

    Usage::

        with monitor_peak_memory() as peak_memory:
            # ... your code ...
        print(peak_memory[0], "MB")

    ``peak_memory`` is a one-element list so the value can be written from
    inside the context manager and read after the ``with`` block.
    """

    class _MemoryMonitor:
        def __init__(self):
            self.peak_bytes = 0
            self._running = False
            self._thread = None

        def _poll(self):
            proc = psutil.Process(os.getpid())
            while self._running:
                try:
                    rss = proc.memory_info().rss
                    if rss > self.peak_bytes:
                        self.peak_bytes = rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    break
                time.sleep(interval)

        def start(self):
            self._running = True
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()

        def stop(self):
            self._running = False
            if self._thread:
                self._thread.join(timeout=1.0)
            return self.peak_bytes / 1024 / 1024   # bytes → MB

    @contextmanager
    def _ctx():
        monitor = _MemoryMonitor()
        monitor.start()
        peak_memory = [0.0]
        try:
            yield peak_memory
        finally:
            peak_memory[0] = monitor.stop()

    return _ctx()


# ---------------------------------------------------------------------------
# build_arg_parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.Namespace:
    """
    Parse project-level CLI arguments shared by every method script.

    Arguments
    ---------
    --input_dir   : root directory that contains the .h5ad file and will
                    receive the Clustering_Results subfolder (default: './')
    --config_dir  : configuration directory (default: './')
    --dataname    : dataset name, used to locate <input_dir>/<dataname>.h5ad
    --runname     : optional custom Optuna study name; if omitted the study
                    name is derived from method + dataset
    """
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--input_dir',  type=str, default='./')
    parser.add_argument('--config_dir', type=str, default='./')
    parser.add_argument('--dataname',   type=str, default='dataname')
    parser.add_argument('--runname',    type=str, default=None)
    args, _ = parser.parse_known_args()
    return args


# ---------------------------------------------------------------------------
# build_sqlite_storage
# ---------------------------------------------------------------------------

def build_sqlite_storage(input_dir: str, dataname: str) -> str:
    """
    Build an Optuna SQLite storage URL.

    The database filename is an MD5 hash of ``input_dir|dataname`` so that
    different datasets never share the same file, even if their names collide.

    Returns a string of the form ``sqlite:///<hash>.db``.
    """
    safe_key = hashlib.md5(f"{input_dir}|{dataname}".encode("utf-8")).hexdigest()
    return f"sqlite:///{safe_key}.db"


# ---------------------------------------------------------------------------
# build_manual_parser / apply_manual_overrides
# ---------------------------------------------------------------------------

def build_manual_parser(trial_manuals: list) -> argparse.Namespace:
    """
    Build an argparse parser whose arguments mirror the keys in
    ``trial_manuals``.  This allows individual hyperparameter values to be
    overridden from the command line without editing the script.

    The type of each argument is inferred from the first non-None value found
    for that key across all dicts in ``trial_manuals``.

    Returns the parsed ``Namespace`` (unknown args are silently ignored).
    """
    parser = argparse.ArgumentParser(allow_abbrev=False)
    all_keys = set().union(*(d.keys() for d in trial_manuals))
    for key in all_keys:
        sample_val = next(d[key] for d in trial_manuals if key in d)
        parser.add_argument(f'--{key}', type=type(sample_val), default=None)
    args, _ = parser.parse_known_args()
    return args


def apply_manual_overrides(trial_manuals: list, manual_args: argparse.Namespace) -> None:
    """
    Overwrite values in ``trial_manuals`` with any non-None values that were
    supplied on the command line (as parsed by ``build_manual_parser``).

    Modifies ``trial_manuals`` in-place; returns None.
    """
    for manual_dict in trial_manuals:
        for key in manual_dict:
            cli_value = getattr(manual_args, key, None)
            if cli_value is not None:
                manual_dict[key] = cli_value


# ---------------------------------------------------------------------------
# save_trial_results
# ---------------------------------------------------------------------------

def save_trial_results(
        trial,
        methoddir: str,
        labels,
        during_time: float,
        peak_memory_mb: float,
        tracemalloc_mb: float,
) -> None:
    """
    Persist clustering labels and timing/memory metadata on an Optuna trial.

    Labels are saved as a ``.npy`` file at
    ``<methoddir>/trial_<trial.number>.npy`` and the path is stored as a
    trial user attribute so that ``run_optuna`` can retrieve it later.

    Parameters
    ----------
    trial            : optuna.Trial
    methoddir        : directory where temporary trial files are written
    labels           : cluster label array / list (will be passed to np.save)
    during_time      : wall-clock seconds for the trial
    peak_memory_mb   : RSS peak in MB (from monitor_peak_memory)
    tracemalloc_mb   : tracemalloc peak in MB
    """
    os.makedirs(methoddir, exist_ok=True)
    file_path = os.path.join(methoddir, f"trial_{trial.number}.npy")
    np.save(file_path, labels)

    trial.set_user_attr("time",             during_time)
    trial.set_user_attr("memory",           peak_memory_mb)
    trial.set_user_attr("mem_tracemalloc",  tracemalloc_mb)
    trial.set_user_attr("labels_path",      str(file_path))

    print(f"Trial {trial.number}: time={during_time:.2f}s  "
          f"RSS_peak={peak_memory_mb:.1f}MB  "
          f"tracemalloc_peak={tracemalloc_mb:.1f}MB")


# ---------------------------------------------------------------------------
# create_or_reset_study
# ---------------------------------------------------------------------------

def create_or_reset_study(
        study_name: str,
        storage_url: str,
        cover: bool,
) -> optuna.Study:
    """
    Create an Optuna study, optionally deleting any pre-existing study with
    the same name first (when ``cover=True``).

    The study is configured for single-objective maximisation
    (``directions=["maximize"]``), which matches the NMI objective used by
    all method scripts.

    Returns the ``optuna.Study`` object.
    """
    if cover:
        try:
            optuna.delete_study(study_name=study_name, storage=storage_url)
            print(f"Deleted existing study: {study_name}")
        except KeyError:
            print(f"No existing study found: {study_name} — will create a new one.")

    study = optuna.create_study(
        directions=["maximize"],
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
    )
    return study


# ---------------------------------------------------------------------------
# res_search_fixed_clus_binary
# ---------------------------------------------------------------------------

def res_search_fixed_clus_binary(
        cluster_type: str,
        adata,
        fixed_clus_count: int,
        max_res: float = 5.0,
        tolerance: float = 0.01,
) -> float:
    """
    Binary search for the Leiden / Louvain resolution that yields
    ``fixed_clus_count`` clusters.

    Parameters
    ----------
    cluster_type     : 'leiden' or 'louvain'
    adata            : AnnData with a pre-computed neighbour graph
    fixed_clus_count : target number of clusters
    max_res          : upper bound for the resolution search
    tolerance        : accept a result when
                       |found - target| <= tolerance * target

    Returns
    -------
    float : the best resolution found
    """
    if cluster_type not in ('leiden', 'louvain'):
        raise ValueError("cluster_type must be 'leiden' or 'louvain'")

    cluster_func = sc.tl.leiden if cluster_type == 'leiden' else sc.tl.louvain
    cluster_key  = cluster_type

    def get_cluster_count(resolution):
        cluster_func(adata, random_state=0, resolution=resolution)
        return len(adata.obs[cluster_key].unique())

    low, high    = 0.0, max_res
    best_res     = 0.1
    best_diff    = float('inf')

    print("=== Binary resolution search ===")
    for iteration in range(30):
        mid   = (low + high) / 2
        count = get_cluster_count(mid)
        diff  = count - fixed_clus_count

        print(f"  Iter {iteration + 1}: res={mid:.4f}, clusters={count}, diff={diff}")

        if abs(diff) <= tolerance * fixed_clus_count:
            best_res = mid
            print(f"  Target reached: res={best_res:.4f}, clusters={count}")
            break

        if abs(diff) < abs(best_diff):
            best_res  = mid
            best_diff = diff

        if count < fixed_clus_count:
            low = mid
        else:
            high = mid

        if high - low < 0.001:
            break

    final_count = get_cluster_count(best_res)
    print(f"  Final: res={best_res:.4f}, clusters={final_count}")
    return best_res


# ---------------------------------------------------------------------------
# check_and_adjust_matrix_memory  (unchanged from original)
# ---------------------------------------------------------------------------

def check_and_adjust_matrix_memory(adata, max_gb: float = 16):
    """
    Inspect the expression matrix memory footprint and automatically downcast
    the dtype if the estimated n_samples × n_samples distance matrix would
    exceed ``max_gb`` GB.

    Returns
    -------
    (adjusted_adata, dtype_str, warning_msg)
    """
    n_samples    = adata.X.shape[0]
    n_features   = adata.X.shape[1]
    original_dtype = str(adata.X.dtype)

    print(f"Data shape: {adata.X.shape}  dtype: {original_dtype}")

    dtype_size_map = {
        "float64": 8, "float32": 4, "float16": 2,
        "int64":   8, "int32":   4, "int16":   2,
        "int8": 1, "uint8": 1, "complex128": 16, "complex64": 8,
    }
    dtype_path = {
        "float64": "float32", "float32": "float16",
        "complex128": "complex64",
        "int64": "int32", "int32": "int16",
    }

    element_size    = dtype_size_map.get(original_dtype, 4)
    target_mem_gb   = (n_samples * n_samples * element_size) / (1024 ** 3)
    current_dtype   = original_dtype
    adjusted_adata  = adata.copy()
    warning_msg     = ""

    while target_mem_gb > max_gb:
        if current_dtype not in dtype_path:
            warning_msg = (
                f"Warning: cannot reduce precision below {current_dtype}; "
                f"estimated memory {target_mem_gb:.2f} GB exceeds {max_gb} GB limit."
            )
            warnings.warn(warning_msg, ResourceWarning)
            break

        new_dtype    = dtype_path[current_dtype]
        new_elem_sz  = dtype_size_map.get(new_dtype, 2)
        new_mem_gb   = (n_samples * n_samples * new_elem_sz) / (1024 ** 3)
        print(f"  Trying {new_dtype}: {new_mem_gb:.2f} GB")

        adjusted_adata.X = adjusted_adata.X.astype(new_dtype)
        current_dtype    = new_dtype
        target_mem_gb    = new_mem_gb

        if new_mem_gb <= max_gb:
            warning_msg = f"Auto-downcast dtype from {original_dtype} to {current_dtype}."
            break

    return adjusted_adata.copy(), str(current_dtype), warning_msg


# ---------------------------------------------------------------------------
# run_optuna  (top-level orchestrator)
# ---------------------------------------------------------------------------

def run_optuna(
        method_name: str,
        run_optuna_for_method,
        cover: bool,
        storage_url: str,
        metrics_keys: list,
        study_name: str,
        args,
) -> None:
    """
    Top-level orchestrator called at the bottom of every method script.

    Workflow
    --------
    1. Build the output directory ``<result_path>/<study_name>/``.
    2. Load or initialise the result AnnData (``<methoddir>.h5ad``).
    3. Define ``run_my_preprocess`` and ``dimensionality_reduction`` helpers.
    4. Call ``run_optuna_for_method`` to execute the Optuna study.
    5. Collect trial labels, params, timing, and metrics from the study.
    6. Write the updated result AnnData back to disk.

    Parameters
    ----------
    method_name           : human-readable method name (for logging)
    run_optuna_for_method : the method-specific function defined in each script
    cover                 : if True, delete any pre-existing study before running
    storage_url           : Optuna SQLite storage URL
    metrics_keys          : list of metric names (e.g. ['NMI'])
    study_name            : Optuna study name
    args                  : namespace with .dr_method, .datadir, .result_path, .name
    """
    dr_method   = args.dr_method
    datadir     = args.datadir
    result_path = args.result_path
    name        = args.name

    methoddir   = f"{result_path}/{study_name}"
    os.makedirs(methoddir, exist_ok=True)

    result_file = f"{methoddir}.h5ad"

    # Load existing result file or initialise from raw data
    if os.path.exists(result_file):
        result_data = sc.read_h5ad(result_file)
    else:
        result_data = sc.read_h5ad(f'{datadir}/{name}.h5ad')
        result_data.uns['time']    = np.array([])
        result_data.uns['memory']  = np.array([])
        result_data.uns['params_'] = pd.DataFrame()

    # ------------------------------------------------------------------
    # Preprocessing helper (log1p → scale → optional dtype downcast)
    # ------------------------------------------------------------------
    def run_my_preprocess(adata):
        sc.pp.log1p(adata)
        sc.pp.scale(adata)
        print(adata.X[1:5, 1:5])

        adjusted_adata, dtype_str, warning_msg = check_and_adjust_matrix_memory(
            adata, max_gb=16
        )
        if warning_msg:
            print(f"Warning: {warning_msg}")
        print(f"dtype after adjustment: {adjusted_adata.X.dtype}")

        adjusted_adata.obsm['spatial'] = adjusted_adata.obsm['spatial'].astype("int16")
        return adjusted_adata.copy()

    # ------------------------------------------------------------------
    # Dimensionality reduction helper (PCA / t-SNE / UMAP / none)
    # ------------------------------------------------------------------
    def dimensionality_reduction(X, n_components=3, method='none', **kwargs):
        """
        Unified interface for PCA, t-SNE, UMAP, or pass-through ('none').
        Automatically clamps n_components to valid range for each method.
        """
        method = (method or "none").lower()
        if method == "none":
            return X

        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        elif X.ndim != 2:
            raise ValueError(f"X must be 1-D or 2-D, got ndim={X.ndim}")

        n_samples, n_features = X.shape
        if n_components is None:
            n_components = min(3, n_features)

        # Clamp to method-specific upper bound
        if method == "pca":
            n_components = min(n_components, n_samples, n_features)
        elif method == "tsne":
            n_components = min(n_components, 3, n_features)
        else:
            n_components = min(n_components, n_features)

        if method == 'pca':
            from sklearn.decomposition import PCA
            model = PCA(n_components=n_components, **kwargs)
        elif method == 'tsne':
            from sklearn.manifold import TSNE
            model = TSNE(n_components=n_components, **kwargs)
        elif method == 'umap':
            try:
                from umap import UMAP
            except ImportError:
                raise ImportError("Install umap-learn: pip install umap-learn")
            model = UMAP(n_components=n_components, **kwargs)
        else:
            raise ValueError(f"Unsupported DR method: {method}. "
                             "Choose from 'pca', 'tsne', 'umap', 'none'.")

        try:
            return model.fit_transform(X)
        except AttributeError:
            return model.fit(X).transform(X)

    # ------------------------------------------------------------------
    # Run the method-specific Optuna study
    # ------------------------------------------------------------------
    run_optuna_for_method(
        method_name, methoddir,
        name, datadir,
        dimensionality_reduction, run_my_preprocess,
        cover, storage_url, study_name,
        dr_method,
    )

    # ------------------------------------------------------------------
    # Collect results from completed trials
    # ------------------------------------------------------------------
    study = optuna.load_study(study_name=study_name, storage=storage_url)

    def _collect_results(study, metrics_keys):
        from pathlib import Path
        trial_labels = {}
        params_list  = []
        time_list    = []
        memory_list  = []
        metrics_dict = {k: [] for k in metrics_keys}

        for trial in study.trials:
            if trial.state != optuna.trial.TrialState.COMPLETE:
                continue
            path = Path(trial.user_attrs.get("labels_path", ""))
            if not path.exists():
                continue
            labels = np.load(path, allow_pickle=True)
            trial_labels[trial.number] = labels.tolist()
            params_list.append(trial.params)
            time_list.append(trial.user_attrs['time'])
            memory_list.append(trial.user_attrs['memory'])
            for idx, k in enumerate(metrics_keys):
                metrics_dict[k].append(trial.values[idx])

        return trial_labels, params_list, time_list, memory_list, metrics_dict

    trial_labels, params_list, time_list, memory_list, metrics_dict = \
        _collect_results(study, metrics_keys)

    # ------------------------------------------------------------------
    # Write updated result AnnData
    # ------------------------------------------------------------------
    preds_df = pd.DataFrame(
        {f"pred_{k + 1}": v for k, v in trial_labels.items()}
    )
    result_data.obs = preds_df
    result_data.uns['trial_number'] = np.array(list(trial_labels.keys()))

    params_df = pd.DataFrame(params_list)
    for c in params_df.columns:
        if params_df[c].dtype == 'object':
            params_df[c] = params_df[c].astype(str)
    result_data.uns['params_'] = params_df

    result_data.uns['time']   = np.array(time_list)
    result_data.uns['memory'] = np.array(memory_list)
    for k, v in metrics_dict.items():
        result_data.uns[k] = np.array(v)

    result_data.write(result_file)
    print(f"Results written to {result_file}")
