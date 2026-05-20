# =============================================================================
# SCAN-IT.py
#
# Spatial clustering benchmark wrapper for SCAN-IT.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - knn_n_neighbors : number of KNN neighbours for spatial graph
#   - Dim_PCA         : number of PCA components for input representation
#   - n_clusters      : target number of spatial domains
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

method_name  = "SCAN-IT"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'knn_n_neighbors': 15, 'Dim_PCA': 300, 'n_clusters': 10}]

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
            import sys
            import scipy.sparse as sp
            import torch
            sys.path.append("PyScript/SCAN-IT-main")
            sys.path.append("PyScript/somoclu-1.7.6")
            import scanit

            # --- suggest hyperparameters ---
            knn_n_neighbors = trial.suggest_int('knn_n_neighbors', 5, 60, step=5)
            Dim_PCA         = trial.suggest_int('Dim_PCA', 5, 305, step=5)
            n_clusters      = trial.suggest_int('n_clusters', 2, 30, step=1)

            # --- setup ---
            trial_id = trial.number
            rundir   = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            tracemalloc.start()
            start_time = time.time()

            # --- load and preprocess data ---
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)

            # Clamp PCA dims to valid range
            Dim_PCA = min(Dim_PCA, adata.X.shape[0] - 1, adata.X.shape[1] - 1)

            # --- SCAN-IT pipeline ---
            sc.pp.pca(adata, n_comps=Dim_PCA, svd_solver='arpack')

            device = 'cuda' if torch.cuda.is_available() else 'cpu'

            # Build spatial graph using alpha-shape method
            scanit.tl.spatial_graph(
                adata,
                method='alpha shape',
                alpha_n_layer=2,
                knn_n_neighbors=knn_n_neighbors,
            )

            # Learn spatial representation via SCAN-IT.
            # python_seed/torch_seed/numpy_seed=0 are LOCAL seeds that ensure
            # the SCAN-IT internal SOM is deterministic; kept in both versions.
            scanit.tl.spatial_representation(
                adata,
                n_h=10,
                n_epoch=2000,
                lr=0.001,
                device=device,
                n_consensus=1,
                projection='mds',
                data_slot="X_pca",
                python_seed=0,
                torch_seed=0,
                numpy_seed=0,
                patience=15,
                early_stopping=False,
                save_path=rundir,
            )

            # Build neighbour graph on SCAN-IT embedding
            sc.pp.neighbors(adata, use_rep='X_scanit', n_neighbors=15)

            # Binary resolution search for target cluster count
            eval_resolution = res_search_fixed_clus_binary('leiden', adata, n_clusters)

            sc.tl.leiden(adata, key_added="scanit_leiden", resolution=eval_resolution, random_state=0)
            labels = adata.obs['scanit_leiden'].tolist()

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
