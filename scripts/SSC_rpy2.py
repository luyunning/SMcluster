# =============================================================================
# SSC_rpy2.py
#
# Spatial clustering benchmark wrapper for SSC (Cardinal spatialShrunkenCentroids).
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - r          : spatial radius parameter for SSC
#   - s          : sparsity parameter for SSC
#   - n_clusters : target number of clusters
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
    dr_method   = "none"
    name        = args_proj.dataname
    datadir     = args_proj.input_dir
    result_path = args_proj.input_dir + "/Clustering_Results"

method_name  = "SSC"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'r': 2, 's': 2, 'n_clusters': 10}]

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
            import pandas as pd
            from rpy2 import robjects
            from rpy2.robjects import pandas2ri
            pandas2ri.activate()

            # --- suggest hyperparameters ---
            r          = trial.suggest_int('r', 1, 5, step=1)
            s          = trial.suggest_int('s', 1, 5, step=1)
            n_clusters = trial.suggest_int('n_clusters', 2, 30, step=1)

            # --- setup ---
            trial_id = trial.number
            rundir   = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            tracemalloc.start()
            start_time = time.time()

            # --- load and preprocess data ---
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)

            # Convert expression matrix to dense DataFrame for R
            if sp.issparse(adata.X):
                X = adata.X.toarray()
            else:
                X = adata.X
            py_df_X  = pd.DataFrame(X)
            position = pd.DataFrame(adata.obsm['spatial'].astype(int), columns=['x', 'y'])

            # Pass data to R environment
            robjects.globalenv['counts']     = py_df_X
            robjects.globalenv['spatial']    = position
            robjects.globalenv['r']          = r
            robjects.globalenv['s']          = s
            robjects.globalenv['n_clusters'] = n_clusters
            robjects.globalenv['rundir']     = rundir

            # Run Cardinal SSC clustering in R with binary search for target cluster count
            robjects.r("""
                set.seed(42)
                library(Cardinal)
                row.names(spatial) <- NULL
                row.names(counts)  <- NULL
                colnames(counts)   <- NULL

                MSIobj <- MSImagingExperiment(
                    spectraData = SimpleList(t(counts)),
                    pixelData   = PositionDataFrame(spatial)
                )

                binary_search_clusters <- function(MSIobj, r, s, target_n_clusters,
                                                   max_k = 100, min_k = 1,
                                                   max_iterations = 20) {
                    best_result <- NULL
                    best_k      <- NULL
                    best_diff   <- Inf
                    for (iter in 1:max_iterations) {
                        k_test <- floor((min_k + max_k) / 2)
                        ssc    <- spatialShrunkenCentroids(
                            x       = MSIobj,
                            weights = "adaptive",
                            r       = as.numeric(r),
                            k       = k_test,
                            s       = as.numeric(s)
                        )
                        actual_clusters <- length(unique(ssc@model$class))
                        current_diff    <- abs(actual_clusters - target_n_clusters)
                        if (current_diff < best_diff) {
                            best_result <- ssc
                            best_k      <- k_test
                            best_diff   <- current_diff
                            if (current_diff == 0) break
                        }
                        if (actual_clusters < target_n_clusters) {
                            min_k <- k_test + 1
                        } else {
                            max_k <- k_test - 1
                        }
                        if (min_k > max_k) break
                    }
                    list(
                        ssc              = best_result,
                        k                = best_k,
                        clusters         = as.character(best_result@model$class),
                        actual_n_clusters = length(unique(best_result@model$class))
                    )
                }

                result   <- binary_search_clusters(MSIobj, r, s, n_clusters,
                                                   min_k = n_clusters,
                                                   max_k = n_clusters + 20)
                clusters <- result$clusters
            """)

            labels = list(robjects.globalenv['clusters'])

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
