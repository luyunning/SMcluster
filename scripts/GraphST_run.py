# =============================================================================
# GraphST_run.py
#
# Spatial clustering benchmark wrapper for GraphST.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - n_clusters  : target number of spatial domains
#   - n_neighbors : number of KNN neighbours for spatial graph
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

method_name  = "GraphST"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'n_neighbors': 5, 'n_clusters': 10}]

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
        Spatial transcriptomics analysis using GraphST.
        This script builds a spatial graph from coordinates, trains a GraphST model
        to learn embeddings, and performs clustering (mclust, leiden, or louvain)
        on the resulting embeddings.
        """

        import sys
        import os
        import time
        import tracemalloc
        import scanpy as sc
        import scipy.sparse as sp
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        import torch

        # Add GraphST source directory
        sys.path = ['PyScript/GraphST-main'] + sys.path
        from GraphST import clustering
        import GraphST.GraphST

        def construct_interaction_KNN(adata, n_neighbors=3):
            """
            Build a k-nearest neighbor graph from spatial coordinates.

            Parameters
            ----------
            adata : anndata.AnnData
                AnnData object containing spatial coordinates in adata.obsm['spatial'].
            n_neighbors : int, optional
                Number of neighbors (excluding self) for each spot (default=3).

            Returns
            -------
            None
                Adds adjacency matrix (adj) and neighbor graph (graph_neigh) to adata.obsm.
            """
            from sklearn.neighbors import NearestNeighbors

            position = adata.obsm['spatial']
            n_spot = position.shape[0]

            # Find k+1 neighbors (including self)
            nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(position)
            _, indices = nbrs.kneighbors(position)

            # Construct sparse interaction matrix (non-symmetric)
            x = indices[:, 0].repeat(n_neighbors)
            y = indices[:, 1:].flatten()
            interaction = np.zeros([n_spot, n_spot])
            interaction[x, y] = 1
            adata.obsm['graph_neigh'] = interaction

            # Make symmetric adjacency
            adj = interaction + interaction.T
            adj = np.where(adj > 1, 1, adj)
            adata.obsm['adj'] = adj

            print('Graph constructed!')

        # =============================================================================
        # Main execution (inside memory monitoring context)
        # =============================================================================
        with monitor_peak_memory() as peak_memory:
            # Hyperparameter tuning via Optuna
            n_clusters = trial.suggest_int('n_clusters', 5, 30, step=5, log=False)
            n_neighbors = trial.suggest_int('n_neighbors', 5, 60, step=5, log=False)

            # Setup trial directory and logging
            trial_id = trial.number
            rundir = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            tracemalloc.start()
            start_time = time.time()

            # Load and preprocess data
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)

            # Convert to dense if needed (GraphST expects dense)
            if sp.issparse(adata.X):
                X = adata.X.toarray()
            else:
                X = adata.X

            device = 'cuda' if torch.cuda.is_available() else 'cpu'

            # Mark all genes as highly variable to bypass internal filtering (GraphST requirement)
            adata.var["highly_variable"] = [True] * len(adata.var_names)

            # Build spatial graph
            construct_interaction_KNN(adata, n_neighbors=n_neighbors)

            # Initialize and train GraphST model
            model = GraphST.GraphST.GraphST(adata, device=device)
            ad = model.train()  # trained embeddings are stored in ad

            # Clean up temporary structures before saving
            del ad.obsm['adj']
            del ad.obsm['graph_neigh']
            ad.write_h5ad(f'{rundir}/GraphST_embedding.h5ad')

            # Clustering parameters
            radius = 50  # Number of neighbors considered during refinement
            tool = 'mclust'  # Choose clustering method: 'mclust', 'leiden', 'louvain'

            # Perform clustering
            if tool == 'mclust':
                clustering(ad, n_clusters, radius=radius, method=tool,
                           refinement=True)  # Optional refinement for DLPFC
            elif tool in ['leiden', 'louvain']:
                clustering(ad, n_clusters, radius=radius, method=tool,
                           start=0.1, end=2.0, increment=0.01, refinement=False)

            # Remove rows with missing domain labels (from refinement)
            ad = ad[~pd.isnull(ad.obs['domain'])]

            labels = ad.obs['domain']  # Final cluster assignments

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
