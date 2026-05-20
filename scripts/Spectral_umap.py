# =============================================================================
# Spectral_umap.py
#
# Spatial clustering benchmark wrapper for Spectral clustering with UMAP reduction.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - n_clusters   : number of clusters
#   - n_components : number of UMAP components (2–10)
#   - n_neighbors  : number of neighbours for spectral affinity graph
# =============================================================================

import os
import random
import tracemalloc
import time
import warnings
import numpy as np
import scanpy as sc
import optuna
import torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from run_experiment_framework import (
    monitor_peak_memory,
    build_arg_parser,
    build_sqlite_storage,
    build_manual_parser,
    apply_manual_overrides,
    save_trial_results,
    create_or_reset_study,
    res_search_fixed_clus_binary,
    run_optuna,
)

# ---------------------------------------------------------------------------
# Project-level CLI arguments
# ---------------------------------------------------------------------------
args_proj = build_arg_parser()

# ---------------------------------------------------------------------------
# Method configuration
# ---------------------------------------------------------------------------
class args:
    dr_method   = "umap"
    name        = args_proj.dataname
    datadir     = args_proj.input_dir
    result_path = args_proj.input_dir + "/Clustering_Results"

method_name  = "Spectral"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'n_clusters': 10, 'n_components': 3, 'n_neighbors': 10}]

# Apply any CLI overrides to trial_manuals
manual_args = build_manual_parser(trial_manuals)
apply_manual_overrides(trial_manuals, manual_args)

# Optuna study name
if args_proj.runname is None:
    study_name = (
        f"{method_name}_{args.name}"
        if args.dr_method == "none"
        else f"{args.dr_method}_{method_name}_{args.name}"
    )
else:
    study_name = args_proj.runname


# ---------------------------------------------------------------------------
# Method-specific Optuna objective
# ---------------------------------------------------------------------------
def run_optuna_for_method(
        methodname, methoddir,
        name, datadir,
        dimensionality_reduction, run_my_preprocess,
        cover, storage_url, study_name,
        dr_method,
):
    def objective(trial):
        with monitor_peak_memory() as peak_memory:
            import scipy.sparse as sp
            from sklearn.cluster import SpectralClustering

            # --- suggest hyperparameters ---
            n_clusters   = trial.suggest_int('n_clusters', 2, 30, step=1)
            n_components = trial.suggest_int('n_components', 2, 10, step=1)
            n_neighbors  = trial.suggest_int('n_neighbors', 5, 60, step=5)

            # --- setup ---
            trial_id = trial.number
            rundir   = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            tracemalloc.start()
            start_time = time.time()

            # --- load and preprocess data ---
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)

            if sp.issparse(adata.X):
                X = adata.X.toarray()
            else:
                X = adata.X

            # --- dimensionality reduction ---
            X_dr = dimensionality_reduction(X, method=dr_method, n_components=n_components,
                                            random_state=42)

            # --- Spectral clustering ---
            model = SpectralClustering(
                n_clusters=n_clusters,
                n_neighbors=n_neighbors,
                affinity='nearest_neighbors',
                assign_labels='kmeans',
                random_state=42,
            )
            labels = model.fit_predict(X_dr)

            # --- timing ---
            end_time = time.time()
            during   = end_time - start_time
            _, peak_tm = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        # --- save results ---
        memory_i      = peak_tm / 1024 / 1024
        during_time_i = during
        save_trial_results(trial, methoddir, labels, during_time_i, peak_memory[0], memory_i)
        return 0

    # --- create study and run ---
    study = create_or_reset_study(study_name, storage_url, cover)
    for tm in trial_manuals:
        study.enqueue_trial(tm)
    if n_trials > 0:
        study.optimize(objective, n_trials=n_trials)
    return study


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
run_optuna(method_name, run_optuna_for_method, cover, storage_url,
           metrics_keys, study_name, args)
