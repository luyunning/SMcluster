# =============================================================================
# CCST_run.py
#
# Spatial clustering benchmark wrapper for CCST.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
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
import anndata
import scipy.sparse as sp
import sys
import pickle
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data, DataLoader

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False

# Import framework utilities (assumed to be provided by run_experiment_framework)
from run_experiment_framework import (
    monitor_peak_memory,
    build_arg_parser,
    build_sqlite_storage,
    build_manual_parser,
    apply_manual_overrides,
    save_trial_results,
    create_or_reset_study,
    run_optuna,
)

# Add CCST source path
sys.path.append("PyScript/CCST-main")
from CCST import get_graph, train_DGI, PCA_process, Kmeans_cluster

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

method_name  = "CCST"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'Dim_PCA': 200, 'lambda_I': 0.3, 'k_neighbors': 20, 'n_clusters': 10}]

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
            """
            Spatial transcriptomics analysis using graph neural networks (CCST).
            This script performs preprocessing, graph construction, deep graph infomax (DGI)
            embedding learning, and clustering on spatial transcriptomics data.
            """
            import os
            import sys
            import time
            import argparse
            import pickle
            import tracemalloc
            from datetime import datetime

            import numpy as np
            import pandas as pd
            import scanpy as sc
            import anndata as ad
            import matplotlib
            import matplotlib.pyplot as plt
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            import torch.optim as optim
            from scipy import sparse
            from sklearn import metrics
            from sklearn.metrics.cluster import adjusted_rand_score
            from sklearn.metrics.pairwise import euclidean_distances
            from sklearn.neighbors import NearestNeighbors
            from torch_geometric.nn import GCNConv, ChebConv, GATConv, DeepGraphInfomax, global_mean_pool, \
                global_max_pool
            from torch_geometric.data import Data, DataLoader

            # Add custom module path
            sys.path.append(r"PyScript/CCST-main")
            from CCST import get_graph, train_DGI, PCA_process, Kmeans_cluster

            matplotlib.use('Agg')  # Use non-interactive backend for plotting

            def get_adj(generated_data_fold, method='knn', threshold=300, k=20):
                """
                Generate adjacency matrix from spatial coordinates.

                Parameters
                ----------
                generated_data_fold : str
                    Path to store the generated data.
                method : str, optional
                    Graph construction method: 'threshold' or 'knn' (default='knn').
                threshold : int, optional
                    Distance threshold for 'threshold' method (default=300).
                k : int, optional
                    Number of neighbors for 'knn' method (default=20).

                Returns
                -------
                adj_sparse : scipy.sparse.csr_matrix
                    Sparse weighted adjacency matrix.
                """
                os.makedirs(generated_data_fold, exist_ok=True)

                # Load coordinates
                coordinates = np.load(os.path.join(generated_data_fold, 'coordinates.npy'))
                cell_num = len(coordinates)

                # Precompute distance matrix
                distance_matrix = euclidean_distances(coordinates, coordinates)
                np.fill_diagonal(distance_matrix, np.inf)  # Exclude self-loops

                # Build adjacency mask based on chosen method
                if method == 'threshold':
                    adj_mask = (distance_matrix <= threshold) & (distance_matrix > 0)
                elif method == 'knn':
                    knn = NearestNeighbors(n_neighbors=k + 1).fit(coordinates)
                    knn_graph = knn.kneighbors_graph(mode='connectivity')
                    adj_mask = (knn_graph + knn_graph.T).astype(bool).toarray()
                    np.fill_diagonal(adj_mask, False)  # Remove self-loops
                else:
                    raise ValueError("Invalid method. Choose 'threshold' or 'knn'")

                # Build weighted adjacency matrix
                adj_weighted = np.where(adj_mask, distance_matrix, 0)
                adj_sparse = sparse.csr_matrix(adj_weighted)

                # Save adjacency matrix
                with open(os.path.join(generated_data_fold, 'Adjacent'), 'wb') as fp:
                    pickle.dump(adj_sparse, fp)

                return adj_sparse

            def get_data(args):
                """
                Load adjacency matrix and features, and apply self-loop regularization.

                Parameters
                ----------
                args : argparse.Namespace
                    Arguments containing lambda_I and data path.

                Returns
                -------
                adj_0 : scipy.sparse.csr_matrix
                    Original adjacency matrix.
                adj : scipy.sparse.csr_matrix
                    Regularized adjacency matrix with self-loops.
                X_data : np.ndarray
                    Feature matrix.
                """
                data_file = args.data_path
                with open(data_file + '/' + 'Adjacent', 'rb') as fp:
                    adj_0 = pickle.load(fp)

                X_data = np.load(data_file + 'features.npy')

                num_points = X_data.shape[0]
                adj_I = sparse.eye(num_points, format='csr')
                adj = (1 - args.lambda_I) * adj_0 + args.lambda_I * adj_I

                return adj_0, adj, X_data

            def res_search_fixed_clus(cluster_type, adata, fixed_clus_count, max_res=5, tolerance=0.01):
                """
                Binary search for resolution parameter that yields a given number of clusters.

                Parameters
                ----------
                cluster_type : str
                    'leiden' or 'louvain'.
                adata : anndata.AnnData
                    AnnData object containing PCA and neighbor graphs.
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
                if cluster_type not in ['leiden', 'louvain']:
                    raise ValueError("cluster_type must be 'leiden' or 'louvain'")

                cluster_func = sc.tl.leiden if cluster_type == 'leiden' else sc.tl.louvain
                cluster_key = 'leiden' if cluster_type == 'leiden' else 'louvain'

                def get_cluster_count(resolution):
                    cluster_func(adata, random_state=0, resolution=resolution)
                    return len(adata.obs[cluster_key].unique())

                low, high = 0.0, max_res
                best_res = 0.1
                best_diff = float('inf')

                print("=== Starting binary search for resolution ===")
                for iteration in range(30):  # Max iterations
                    mid = (low + high) / 2
                    count = get_cluster_count(mid)
                    diff = count - fixed_clus_count

                    print(f"Iter {iteration + 1}: res={mid:.4f}, n_clusters={count}, diff={diff}")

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
            # Main execution block (assumes Optuna trial context)
            # =============================================================================

            trial_id = trial.number
            rundir = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            # Start memory and time monitoring
            tracemalloc.start()
            start_time = time.time()

            # Load and preprocess data
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)  # user-defined preprocessing

            print("#====== adata.X.dtype ======")
            print(adata.X.dtype)
            print("#====== adata.obsm['spatial'].dtype ======")
            print(adata.obsm['spatial'].dtype)
            print(adata)

            rootPath = rundir

            # Argument parsing
            parser = argparse.ArgumentParser(allow_abbrev=False)
            parser.add_argument('--min_cells', type=float, default=5,
                                help='Lowly expressed genes appearing in fewer cells filtered out')
            parser.add_argument('--Dim_PCA', type=int, default=200,
                                help='Output dimension of PCA')
            parser.add_argument('--generated_data_path', type=str, default='generated_data/',
                                help='Folder to store generated data')
            parser.add_argument('--data_name', type=str, default=f'{name}',
                                help='Dataset name')
            parser.add_argument('--lambda_I', type=float, default=0.3,
                                help='Self-loop regularization weight')
            parser.add_argument('--data_path', type=str, default='generated_data/',
                                help='Data path')
            parser.add_argument('--model_path', type=str, default='model')
            parser.add_argument('--embedding_data_path', type=str, default='Embedding_data')
            parser.add_argument('--result_path', type=str, default='results')
            parser.add_argument('--DGI', type=int, default=1,
                                help='Run Deep Graph Infomax (1) or load precomputed embeddings (0)')
            parser.add_argument('--load', type=int, default=0,
                                help='Load pretrained DGI model')
            parser.add_argument('--num_epoch', type=int, default=5000,
                                help='Number of training epochs for DGI')
            parser.add_argument('--hidden', type=int, default=256,
                                help='Hidden channels in DGI')
            parser.add_argument('--PCA', type=int, default=1,
                                help='Run PCA (1) or not (0)')
            parser.add_argument('--cluster', type=int, default=1,
                                help='Run clustering (1) or not (0)')
            parser.add_argument('--n_clusters', type=int, default=7,
                                help='Number of clusters for K-means when ground truth absent')
            parser.add_argument('--draw_map', type=int, default=1,
                                help='Run drawing map')
            parser.add_argument('--diff_gene', type=int, default=0,
                                help='Run differential gene expression analysis')
            args, _ = parser.parse_known_args()

            # Override arguments with Optuna suggestions
            args.Dim_PCA = trial.suggest_int('Dim_PCA', 5, 305, step=5, log=False)
            args.Dim_PCA = min([args.Dim_PCA, adata.X.shape[0] - 1, adata.X.shape[1] - 1])
            args.lambda_I = trial.suggest_float('lambda_I', 0.1, 0.9, log=False)
            k_neighbors = trial.suggest_int('k_neighbors', 5, 60, step=5, log=False)
            n_clusters = trial.suggest_int("n_clusters", 5, 30, log=False, step=1)

            early_stopping = False
            patience = 15

            # Create data directories
            data_fold = rundir + '/' + args.data_path + '/'
            generated_data_fold = rundir + '/' + args.generated_data_path + '/'
            os.makedirs(generated_data_fold, exist_ok=True)

            # PCA preprocessing
            sc.pp.pca(adata, n_comps=args.Dim_PCA)
            features = adata.obsm['X_pca']
            coordinates = adata.obsm['spatial']

            # Save features and coordinates
            np.save(generated_data_fold + 'features.npy', features)
            np.save(generated_data_fold + 'coordinates.npy', np.array(coordinates))

            # Build adjacency matrix
            get_adj(generated_data_fold, k=k_neighbors)

            # Update output paths
            args.embedding_data_path = rundir + '/' + "Embedding_data" + '/'
            args.model_path = rundir + '/' + "model" + '/'
            args.result_path = rundir + '/' + "results" + '/'
            os.makedirs(args.embedding_data_path, exist_ok=True)
            os.makedirs(args.model_path, exist_ok=True)
            args.result_path = args.result_path + 'lambdaI' + str(args.lambda_I) + '/'
            os.makedirs(args.result_path, exist_ok=True)

            print('------------------------ Model and Training Details --------------------------')
            print(args)

            # Device configuration
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

            # Load data and adjacency
            args.data_path = data_fold  # Ensure data_path points to correct folder
            adj_0, adj, X_data = get_data(args)

            num_cell = X_data.shape[0]
            num_feature = X_data.shape[1]
            print('Adj:', adj.shape, 'Edges:', len(adj.data))
            print('X:', X_data.shape)

            # Run Deep Graph Infomax if enabled
            if args.DGI and args.lambda_I >= 0:
                print("----------- Deep Graph Infomax -------------")
                data_list = get_graph(adj, X_data)
                data_loader = DataLoader(data_list, batch_size=1)  # batch_size = 1 for single graph
                DGI_model = train_DGI(args, data_loader=data_loader, in_channels=num_feature,
                                      early_stopping=early_stopping, patience=patience)

                for data in data_loader:
                    data.to(device)
                    X_embedding, _, _ = DGI_model(data)
                    X_embedding = X_embedding.cpu().detach().numpy()
                    X_embedding_filename = args.embedding_data_path + 'lambdaI' + str(args.lambda_I) + '_epoch' + str(
                        args.num_epoch) + '_Embed_X.npy'
                    np.save(X_embedding_filename, X_embedding)

            cluster_type = 'leiden'

            print("----------- Clustering -------------")
            X_embedding_filename = args.embedding_data_path + 'lambdaI' + str(args.lambda_I) + '_epoch' + str(
                args.num_epoch) + '_Embed_X.npy'
            X_embedding = np.load(X_embedding_filename)

            # Create AnnData object with embeddings and spatial information
            adata = ad.AnnData(X_embedding)
            adata_spatial = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata.obsm['spatial'] = adata_spatial.obsm['spatial']

            # Optional: copy ground truth if available
            # if 'Region' in adata_spatial.obs:
            #     adata.obs['Region'] = adata_spatial.obs['Region'].astype('category')

            # Neighbors and clustering
            sc.tl.pca(adata, n_comps=50, svd_solver='arpack')
            sc.pp.neighbors(adata, n_neighbors=20, n_pcs=50)

            # Find resolution that yields desired number of clusters
            eval_resolution = res_search_fixed_clus(cluster_type, adata, n_clusters)
            sc.tl.leiden(adata, key_added="CCST_leiden", resolution=eval_resolution,random_state=0)

            # Save embedding results
            adata.write_h5ad(f'{rundir}/{name}_embedding.h5ad')
            labels = adata.obs['CCST_leiden'].tolist()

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

    # Create or reset study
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