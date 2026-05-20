# =============================================================================
# DeepST.py
#
# Spatial clustering benchmark wrapper for DeepST.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - n_clusters   : target number of spatial domains
#   - k_neighbors  : number of nearest neighbours for graph construction
#   - pca_n_comps  : number of PCA components for augmented gene data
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

method_name  = "DeepST"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'k_neighbors': 15, 'pca_n_comps': 200, 'n_clusters': 10}]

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
            sys.path.append("PyScript/DeepST-main")
            import deepstkit as dt

            # --- suggest hyperparameters ---
            n_clusters   = trial.suggest_int('n_clusters', 2, 30, step=1)
            k            = trial.suggest_int('k_neighbors', 5, 60, step=5)
            pca_n_comps  = trial.suggest_int('pca_n_comps', 5, 305, step=5)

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
            pca_n_comps = min(pca_n_comps, adata.X.shape[0] - 1, adata.X.shape[1] - 1)

            # --- DeepST pipeline ---
            deepst = dt.main.run(
                save_path=rundir,
                task="Identify_Domain",
                pre_epochs=500,
                epochs=500,
                use_gpu=torch.cuda.is_available(),
                early_stopping=False,
                patience=15,
            )

            # Augment gene expression with spatial neighbours
            adata = deepst._get_augment(adata, spatial_type="BallTree", use_morphological=False)

            # Build spatial graph
            graph_dict = deepst._get_graph(adata.obsm["spatial"], k=k, distType="KDTree")

            # PCA on augmented gene data
            data = sc.pp.pca(
                adata.obsm["augment_gene_data"].astype(np.float64),
                n_comps=pca_n_comps,
            )

            # Train DeepST embedding
            deepst_embed = deepst._fit(data=data, graph_dict=graph_dict)
            adata.obsm[f"DeepST_embed_{trial_id}"] = deepst_embed

            # Remove large intermediate obsm key before clustering
            del adata.obsm['weights_matrix_all']

            # Cluster using DeepST refinement
            adata = deepst._get_cluster_data(
                adata,
                use_obsm=f"DeepST_embed_{trial_id}",
                shape='square',
                n_domains=n_clusters,
                priori=True,
            )
            labels = adata.obs['DeepST_refine_domain'].tolist()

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
