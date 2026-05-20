# =============================================================================
# SpaGCN_run.py
#
# Spatial clustering benchmark wrapper for SpaGCN.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - n_clusters : target number of spatial domains
#   - p          : parameter controlling the l search for SpaGCN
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

method_name  = "SpaGCN"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'n_clusters': 10, 'p': 0.5}]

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
            import random
            import torch
            sys.path.append('PyScript/SpaGCN-master/SpaGCN_package')
            import SpaGCN as spg

            # --- suggest hyperparameters ---
            n_clusters = trial.suggest_int('n_clusters', 2, 30, step=1)
            p          = trial.suggest_float('p', 0.1, 1.0)

            # --- setup ---
            trial_id = trial.number
            rundir   = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            # Local per-trial seeds for SpaGCN (kept in both versions)
            r_seed = 42#trial_id
            t_seed = 42#trial_id
            n_seed = 42#trial_id

            tracemalloc.start()
            start_time = time.time()

            # --- load and preprocess data ---
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)

            adata.var_names = adata.var.index.astype("str")
            adata.var_names_make_unique()

            # Extract pixel coordinates
            x_pixel = adata.obsm['spatial'][:, 0].astype(int).tolist()
            y_pixel = adata.obsm['spatial'][:, 1].astype(int).tolist()

            # Build adjacency matrix (no histology image)
            adj = spg.calculate_adj_matrix(x=x_pixel, y=y_pixel, histology=False)

            # Search for l parameter given p
            l = spg.search_l(p, adj, start=0.01, end=1000, tol=0.01, max_run=100)

            # Search for suitable resolution
            res = spg.search_res(
                adata, adj, l, n_clusters,
                start=0.7, step=0.1, tol=5e-3, lr=0.05, max_epochs=20,
                r_seed=r_seed, t_seed=t_seed, n_seed=n_seed,
            )

            # Set local seeds before training
            random.seed(r_seed)
            torch.manual_seed(t_seed)
            np.random.seed(n_seed)

            # Train SpaGCN and predict domains
            clf = spg.SpaGCN()
            clf.set_l(l)
            clf.train(
                adata, adj,
                num_pcs=50, n_neighbors=10,
                init_spa=True, init="louvain",
                res=res, tol=5e-3, lr=0.05, max_epochs=200
            )
            y_pred, _ = clf.predict()
            labels = y_pred.tolist()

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
