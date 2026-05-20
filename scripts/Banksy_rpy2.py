# =============================================================================
# Banksy_rpy2.py
#
# Spatial clustering benchmark wrapper for Banksy (via rpy2).
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - lambda     : spatial weighting factor (0 = expression only, 1 = spatial only)
#   - k_geom     : number of neighbours for spatial graph construction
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
# Project-level CLI arguments (dataset path, run name, etc.)
# ---------------------------------------------------------------------------
args_proj = build_arg_parser()

# ---------------------------------------------------------------------------
# Method configuration
# ---------------------------------------------------------------------------
class args:
    dr_method   = "none"   # dimensionality reduction: "none"
    name        = args_proj.dataname
    datadir     = args_proj.input_dir
    result_path = args_proj.input_dir + "/Clustering_Results"

method_name  = "Banksy"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'lambda': 0.8, 'k_geom': 15, 'n_clusters': 10}]

# Apply any CLI overrides to trial_manuals
manual_args = build_manual_parser(trial_manuals)
apply_manual_overrides(trial_manuals, manual_args)

# Optuna study name: "<method>_<dataset>" or custom via --runname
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
            lambda_ = trial.suggest_float('lambda', 0, 1)
            k_geom  = trial.suggest_int('k_geom', 5, 60, step=5)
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

            # --- convert expression matrix to dense DataFrame ---
            if sp.issparse(adata.X):
                X_dense = adata.X.toarray()
            else:
                X_dense = adata.X
            counts_df  = pd.DataFrame(X_dense)
            spatial_df = pd.DataFrame(adata.obsm['spatial'], columns=['sdimx', 'sdimy'])

            # --- pass data to R and run Banksy preprocessing ---
            robjects.globalenv['counts']  = counts_df
            robjects.globalenv['spatial'] = spatial_df
            robjects.globalenv['lambda']  = lambda_
            robjects.globalenv['k_geom']  = k_geom
            robjects.globalenv['rundir']  = rundir

            robjects.r("""
                set.seed(42)
                library(Banksy)
                counts <- t(as.matrix(counts))
                colnames(counts) <- 1:ncol(counts)
                spatial <- data.frame(spatial)
                colnames(spatial) <- c("sdimx", "sdimy")
                row.names(spatial) <- 1:nrow(spatial)
                bank <- BanksyObject(own.expr = counts, cell.locs = spatial)
                bank <- ComputeBanksy(bank, k_geom = k_geom)
                bank <- RunBanksyPCA(bank, lambda = lambda)
                saveRDS(bank, file=paste0(rundir, "/Banksy.Rdata"))
            """)

            # --- binary resolution search using R-based Banksy clustering ---
            def banksy_res_search(fixed_clus_count, max_res=5, tolerance=0.01):
                """
                Binary search for the Leiden resolution that yields
                fixed_clus_count clusters in Banksy.
                """
                def get_cluster_count(resolution):
                    robjects.globalenv['eval_resolution'] = resolution
                    robjects.r("""
                        bank <- readRDS(paste0(rundir, "/Banksy.Rdata"))
                        set.seed(42)
                        bank <- ClusterBanksy(bank, lambda=lambda, pca=TRUE, npcs=20,
                                              k.neighbors=50, method='leiden',
                                              resolution=eval_resolution)
                        clstername <- clust.names(bank)
                        clusters <- bank@meta.data[[clstername]]
                    """)
                    return len(
                        pd.DataFrame(robjects.globalenv['clusters']).iloc[:, 0].unique()
                    )

                low, high = 0.0, max_res
                best_res  = 0.1
                best_diff = float('inf')

                print("=== Binary resolution search (Banksy) ===")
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

                # Final validation
                final_count = get_cluster_count(best_res)
                print(f"  Final: res={best_res:.4f}, clusters={final_count}")
                return best_res

            eval_resolution = banksy_res_search(n_clusters)

            # --- final clustering call with the found resolution ---
            robjects.globalenv['eval_resolution'] = eval_resolution
            robjects.r("""
                bank <- readRDS(paste0(rundir, "/Banksy.Rdata"))
                set.seed(42)
                bank <- ClusterBanksy(bank, lambda=lambda, pca=TRUE, npcs=20,
                                      k.neighbors=50, method='leiden',
                                      resolution=eval_resolution)
                clstername <- clust.names(bank)
                clusters <- bank@meta.data[[clstername]]
            """)
            labels = list(
                pd.DataFrame(robjects.globalenv['clusters']).iloc[:, 0]
            )

            # --- timing ---
            end_time = time.time()
            during   = end_time - start_time
            _, peak_tm = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        # --- save results ---
        memory_i      = peak_tm / 1024 / 1024
        during_time_i = during
        save_trial_results(trial, methoddir, labels, during_time_i, peak_memory[0], memory_i)
        return 0   # NMI placeholder (computed externally)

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
