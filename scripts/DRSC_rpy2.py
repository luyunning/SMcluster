# =============================================================================
# DRSC_rpy2.py
#
# Spatial clustering benchmark wrapper for DR.SC (via rpy2).
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - n_clusters : target number of spatial domains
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

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False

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

method_name  = "DRSC"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'n_clusters': 10}]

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
            import pandas as pd
            import scipy.sparse as sp
            import rpy2.robjects as robjects
            from rpy2.robjects import pandas2ri
            pandas2ri.activate()

            # --- suggest hyperparameters ---
            n_clusters = trial.suggest_int('n_clusters', 5, 30, step=1)

            # --- setup ---
            trial_id = trial.number
            rundir   = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            tracemalloc.start()
            start_time = time.time()

            # --- load and preprocess data ---
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)

            # --- convert expression matrix to dense DataFrame ---
            if sp.issparse(adata.X):
                X_dense = adata.X.toarray()
            else:
                X_dense = adata.X
            counts_df  = pd.DataFrame(X_dense)
            spatial_df = pd.DataFrame(adata.obsm['spatial'])

            # --- pass data to R and run DR.SC ---
            robjects.globalenv['counts']     = counts_df
            robjects.globalenv['spatial']    = spatial_df
            robjects.globalenv['n_clusters'] = n_clusters
            robjects.globalenv['rundir']     = rundir

            robjects.r("""
                set.seed(42)
                library(Seurat)
                library(DR.SC)
                nfeatures <- ncol(counts)
                counts <- as(as.matrix(t(counts)), "dgCMatrix")
                colnames(spatial) <- c('row', 'col')
                suobj <- CreateSeuratObject(counts, meta.data=spatial)
                suobj@assays$RNA$data <- suobj@assays$RNA$counts
                VariableFeatures(suobj) <- rownames(suobj)
                suobj <- DR.SC(suobj, K=n_clusters, platform='Other_SRT', verbose=T)
                saveRDS(suobj, paste0(rundir, "/DRSC_results.Rdata"))
                clusters <- suobj@meta.data$spatial.drsc.cluster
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
