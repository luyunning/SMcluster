# =============================================================================
# SpaceFlow.py
#
# Spatial clustering benchmark wrapper for SpaceFlow.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - spatial_regularization_strength : weight of spatial regularisation loss
#   - n_neighbors                     : number of neighbours for Leiden graph
#   - n_clusters                      : target number of spatial domains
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

method_name  = "SpaceFlow"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'spatial_regularization_strength': 1, 'n_neighbors': 10, 'n_clusters': 10}]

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
        Spatial transcriptomics analysis using SpaceFlow.
        This script trains a SpaceFlow model on spatial transcriptomics data,
        performs clustering by searching for a resolution that yields a target
        number of clusters, and saves the segmentation results.
        """

        import sys
        import os
        import time
        import warnings
        import pickle
        import tracemalloc

        import torch
        import numpy as np
        import pandas as pd
        import scanpy as sc
        import anndata as ad
        from sklearn import metrics

        # Add SpaceFlow source directory
        sys.path = ["PyScript/SpaceFlow-master"] + sys.path
        from SpaceFlow.SpaceFlow import SpaceFlow

        warnings.filterwarnings('ignore')

        def res_search_fixed_clus(rundir, fixed_clus_count, max_res=5, tolerance=0.01):
            """
            Binary search for resolution parameter that yields a given number of clusters.

            Parameters
            ----------
            rundir : str
                Directory where the SpaceFlow object is saved.
            fixed_clus_count : int
                Desired number of clusters.
            max_res : float, optional
                Maximum resolution to search (default=5).
            tolerance : float, optional
                Relative tolerance for cluster count matching (default=0.01).

            Returns
            -------
            best_res : float
                Resolution achieving (or closest to) the desired cluster count.
            """

            def get_cluster_count(res):
                # Reload SpaceFlow object from disk
                with open(f'{rundir}/sf_obj.pkl', 'rb') as f:
                    sf = pickle.load(f)

                sf.segmentation(
                    domain_label_save_filepath=f"{rundir}/domains_searchres_temp.csv",
                    n_neighbors=50,
                    resolution=res
                )
                pred = pd.read_csv(f'{rundir}/domains_searchres_temp.csv', header=None)
                pred_list = pred.iloc[:, 0].to_list()
                return len(pd.DataFrame({"pred": pred_list}).pred.unique())

            low, high = 0.0, max_res
            best_res = 0.1
            best_diff = float('inf')

            print("=== Starting binary search for resolution ===")

            for iteration in range(30):  # Max iterations
                mid = (low + high) / 2
                count = get_cluster_count(mid)
                diff = count - fixed_clus_count

                print(f"Iter {iteration + 1}: resolution={mid:.4f}, n_clusters={count}, diff={diff}")

                if abs(diff) <= tolerance * fixed_clus_count:
                    best_res = mid
                    print(f"Ideal resolution found: {best_res:.4f}, n_clusters={count}")
                    break

                if abs(diff) < abs(best_diff):
                    best_res = mid
                    best_diff = diff

                if count < fixed_clus_count:
                    low = mid
                else:
                    high = mid

                if high - low < 0.001:
                    break

            final_count = get_cluster_count(best_res)
            print(f"\nFinal resolution: {best_res:.4f}, n_clusters={final_count}")

            if abs(final_count - fixed_clus_count) > tolerance * fixed_clus_count:
                print(f"Note: Could not exactly reach {fixed_clus_count} clusters; got {final_count}")

            return best_res

        # =============================================================================
        # Main execution (inside memory monitoring context)
        # =============================================================================
        with monitor_peak_memory() as peak_memory:
            # Hyperparameter tuning via Optuna
            n_neighbors = trial.suggest_int('n_neighbors', 5, 60, step=5)
            spatial_regularization_strength = trial.suggest_float(
                "spatial_regularization_strength", 0, 10, log=False
            )
            n_clusters = trial.suggest_int('n_clusters', 5, 30, step=5)

            # Fixed training parameters
            early_stop = False
            max_patience = 50

            # Setup trial directory
            trial_id = trial.number
            rundir = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            # Start memory and time monitoring
            tracemalloc.start()
            start_time = time.time()

            # Load and preprocess data
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)

            # Ensure unique variable names for SpaceFlow
            adata.var_names = adata.var.index.astype("str")
            adata.var_names_make_unique()

            print(adata)

            # Initialize SpaceFlow model
            sf = SpaceFlow(adata=adata)

            # Preprocess data (PCA only; other preprocessing done earlier)
            sf.preprocessing_data(n_top_genes=None, n_neighbors=n_neighbors)

            # Train the model
            sf.train(
                spatial_regularization_strength=spatial_regularization_strength,
                embedding_save_filepath=f"{rundir}/embedding.tsv",
                z_dim=50,
                lr=1e-3,
                epochs=1000,
                max_patience=max_patience,
                min_stop=100,
                random_seed=42,  # Fixed seed for reproducibility
                gpu=0 ,
                regularization_acceleration=True,
                edge_subset_sz=1000000,
                early_stop=early_stop
            )

            # Save the trained SpaceFlow object for later use
            with open(f'{rundir}/sf_obj.pkl', 'wb') as f:
                pickle.dump(sf, f)

            # Find resolution that yields the desired number of clusters
            eval_resolution = res_search_fixed_clus(rundir, n_clusters)

            # Perform final segmentation with the optimal resolution
            sf.segmentation(
                domain_label_save_filepath=f"{rundir}/domains_{trial_id}.csv",
                n_neighbors=50,
                resolution=eval_resolution
            )

            # Generate segmentation plot
            sf.plot_segmentation(
                segmentation_figure_save_filepath=f"{rundir}/domain_segmentation_{trial_id}.pdf",
                colormap="tab20",
                scatter_sz=1.,
                rsz=4.,
                csz=4.,
                wspace=.4,
                hspace=.5,
                left=0.125,
                right=0.9,
                bottom=0.1,
                top=0.9
            )

            # Load and store cluster assignments
            pred = pd.read_csv(f'{rundir}/domains_{trial_id}.csv', header=None)
            pred_list = pred.iloc[:, 0].to_list()
            labels = np.array(pred_list)
            adata.obs[f'pred_{trial_id}'] = labels

            # Optional: evaluate against ground truth (commented)
            # obs_df = adata.obs.dropna()
            # if 'Region' in obs_df.columns:
            #     ari = metrics.adjusted_rand_score(obs_df['Region'], obs_df[f'pred_{trial_id}'])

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
