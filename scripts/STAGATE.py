# =============================================================================
# STAGATE.py
#
# Spatial clustering benchmark wrapper for STAGATE.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - k_cutoff   : number of KNN neighbours for spatial network construction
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

method_name  = "STAGATE"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'k_cutoff': 20, 'n_clusters': 10}]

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
        """
        Spatial transcriptomics analysis using STAGATE (STAGATE_pyG).
        This script builds a spatial graph, trains a STAGATE model to learn embeddings,
        performs clustering with mclust (via R), and optionally evaluates against ground truth.
        """

        import sys
        import os
        import time
        import logging
        import warnings
        import tracemalloc
        import scanpy as sc
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        from sklearn.metrics.cluster import adjusted_rand_score

        # Add STAGATE source directory
        sys.path.append(r'PyScript/STAGATE_pyG-main')
        import STAGATE_pyG

        # R interface setup
        import rpy2.robjects as robjects
        from rpy2.rinterface_lib.callbacks import logger as rpy2_logger

        # Suppress warnings for clean output
        warnings.filterwarnings("ignore")

        def set_r_seed(seed=42):
            """
            Set the random seed in R for reproducible results.

            Parameters
            ----------
            seed : int, optional
                Random seed value (default=42).
            """
            robjects.r(f'set.seed({seed})')

        def setup_r_environment():
            """
            Configure R environment for UTF-8 encoding and cleaner mode.
            Also suppress rpy2 logging.
            """
            robjects.r('Sys.setlocale("LC_ALL", "en_US.UTF-8")')
            robjects.r('options(rpy2.cleaner.mode = TRUE)')
            rpy2_logger.setLevel(logging.ERROR)

        # =============================================================================
        # Main execution (inside memory monitoring context)
        # =============================================================================
        with monitor_peak_memory() as peak_memory:
            # Hyperparameter tuning via Optuna
            k_cutoff = trial.suggest_int('k_cutoff', 5, 60, step=5, log=False)
            n_clusters = trial.suggest_int('n_clusters', 5, 30, step=5, log=False)

            # Early stopping parameters for STAGATE training
            early_stopping = False
            patience = 15

            # Create trial directory
            trial_id = trial.number
            rundir = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            # Start memory and time monitoring
            tracemalloc.start()
            start_time = time.time()

            # Load and preprocess data
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)
            print(adata)

            # Optional: perform normalization and HVG selection (commented out)
            # sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
            # sc.pp.normalize_total(adata, target_sum=1e4)
            # sc.pp.log1p(adata)

            # Build spatial KNN graph
            STAGATE_pyG.Cal_Spatial_Net(adata, k_cutoff=k_cutoff, model='KNN')
            STAGATE_pyG.Stats_Spatial_Net(adata)

            # Train STAGATE model and obtain embeddings
            adata = STAGATE_pyG.train_STAGATE(
                adata,
                patience=patience,
                early_stopping=early_stopping,
                save_path=rundir
            )

            # Compute neighbors and UMAP for visualization (optional)
            sc.pp.neighbors(adata, use_rep='STAGATE')
            sc.tl.umap(adata)

            # Save embeddings for future use
            adata.write_h5ad(f'{rundir}/STAGATE_embedding.h5ad')

            # Configure R environment and set seed for reproducible clustering
            setup_r_environment()
            set_r_seed(42)  # Fixed seed for reproducibility

            # Perform mclust clustering on STAGATE embeddings
            adata = STAGATE_pyG.mclust_R(adata, used_obsm='STAGATE', num_cluster=n_clusters)

            # Extract cluster labels
            labels = adata.obs['mclust']

            # Optional: evaluate against ground truth (commented)
            # obs_df = adata.obs.dropna()
            # if 'Region' in obs_df.columns:
            #     ari = adjusted_rand_score(obs_df['mclust'], obs_df['Region'])
            #     print(f'Adjusted Rand Index: {ari:.4f}')

            # --- timing ---
            end_time = time.time()
            during = end_time - start_time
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
