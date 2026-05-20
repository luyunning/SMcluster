# =============================================================================
# ConST.py
#
# Spatial clustering benchmark wrapper for conST.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - cell_feat_dim : number of PCA components for feature extraction
#   - k             : number of nearest neighbours for graph construction
#   - n_clusters    : target number of spatial domains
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
import argparse
import anndata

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

method_name  = "conST"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'cell_feat_dim': 300, 'k': 10, 'n_clusters': 10}]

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
# Helper to set random seeds for reproducibility
# ---------------------------------------------------------------------------
def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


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
        Spatial transcriptomics analysis using the conST framework.
        This script performs contrastive learning on spatial transcriptomics data,
        including graph construction, model training, and clustering.
        """

        import os
        import sys
        import time
        import random
        import argparse
        import warnings
        import tracemalloc

        import numpy as np
        import pandas as pd
        import scanpy as sc
        import anndata
        import torch
        from sklearn import metrics
        import matplotlib.pyplot as plt

        # Add custom module path
        sys.path.append(r"PyScript/conST-main")

        from src.graph_func import graph_construction
        from src.utils_func import mk_dir, adata_preprocess, load_ST_file, plot_clustering
        from src.training import conST_training

        warnings.filterwarnings('ignore')

        def seed_torch(seed):
            """
            Set random seeds for reproducibility across Python, NumPy, and PyTorch.

            Parameters
            ----------
            seed : int
                Random seed value.
            """
            random.seed(seed)
            os.environ['PYTHONHASHSEED'] = str(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.backends.cudnn.benchmark = False
                #torch.backends.cudnn.deterministic = True

        # =============================================================================
        # Main execution (within memory monitoring context)
        # =============================================================================
        with monitor_peak_memory() as peak_memory:
            # Setup trial directory and logging
            trial_id = trial.number
            rundir = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            tracemalloc.start()
            start_time = time.time()

            # Load and preprocess data
            adata_h5 = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata_h5 = run_my_preprocess(adata_h5)

            # Argument parser for model hyperparameters
            parser = argparse.ArgumentParser(allow_abbrev=False)

            # Graph construction parameters
            parser.add_argument('--k', type=int, default=20,
                                help='Number of neighbors in spatial graph')
            parser.add_argument('--knn_distanceType', type=str, default='euclidean',
                                help='Distance metric for KNN: euclidean/cosine/correlation')

            # Training parameters
            parser.add_argument('--epochs', type=int, default=200,
                                help='Number of training epochs')
            parser.add_argument('--cell_feat_dim', type=int, default=32,
                                help='PCA dimension for cell features')
            parser.add_argument('--feat_hidden1', type=int, default=100,
                                help='First hidden layer dimension of DNN')
            parser.add_argument('--feat_hidden2', type=int, default=20,
                                help='Second hidden layer dimension of DNN')
            parser.add_argument('--gcn_hidden1', type=int, default=32,
                                help='First hidden layer dimension of GCN')
            parser.add_argument('--gcn_hidden2', type=int, default=8,
                                help='Second hidden layer dimension of GCN')
            parser.add_argument('--p_drop', type=float, default=0.2,
                                help='Dropout rate')

            # Image integration (optional)
            parser.add_argument('--use_img', type=bool, default=False,
                                help='Whether to use histology images')
            parser.add_argument('--img_w', type=float, default=0.1,
                                help='Weight of image features')

            # Model weights
            parser.add_argument('--use_pretrained', type=bool, default=False,
                                help='Load pretrained weights')
            parser.add_argument('--using_mask', type=bool, default=False,
                                help='Use mask for multi-dataset')
            parser.add_argument('--feat_w', type=float, default=10,
                                help='Weight of DNN loss')
            parser.add_argument('--gcn_w', type=float, default=0.1,
                                help='Weight of GCN loss')
            parser.add_argument('--dec_kl_w', type=float, default=10,
                                help='Weight of DEC loss')

            # Optimizer parameters
            parser.add_argument('--gcn_lr', type=float, default=0.01,
                                help='Learning rate for GCN')
            parser.add_argument('--gcn_decay', type=float, default=0.01,
                                help='Weight decay for GCN')

            # DEC (Deep Embedded Clustering) parameters
            parser.add_argument('--dec_cluster_n', type=int, default=10,
                                help='Number of clusters for DEC')
            parser.add_argument('--dec_interval', type=int, default=20,
                                help='Interval for DEC updates')
            parser.add_argument('--dec_tol', type=float, default=0.00,
                                help='Tolerance for DEC convergence')

            # Contrastive learning parameters
            parser.add_argument('--seed', type=int, default=0,
                                help='Random seed')
            parser.add_argument('--beta', type=float, default=100,
                                help='Beta for L2C loss')
            parser.add_argument('--cont_l2l', type=float, default=0.3,
                                help='Weight of local contrastive loss')
            parser.add_argument('--cont_l2c', type=float, default=0.1,
                                help='Weight of context contrastive loss')
            parser.add_argument('--cont_l2g', type=float, default=0.1,
                                help='Weight of global contrastive loss')

            # Data augmentation parameters
            parser.add_argument('--edge_drop_p1', type=float, default=0.1,
                                help='Edge drop rate for first view')
            parser.add_argument('--edge_drop_p2', type=float, default=0.1,
                                help='Edge drop rate for second view')
            parser.add_argument('--node_drop_p1', type=float, default=0.2,
                                help='Node feature drop rate for first view')
            parser.add_argument('--node_drop_p2', type=float, default=0.3,
                                help='Node feature drop rate for second view')

            # Evaluation parameters
            parser.add_argument('--eval_resolution', type=int, default=1,
                                help='Resolution for clustering evaluation')
            parser.add_argument('--eval_graph_n', type=int, default=20,
                                help='Number of neighbors for evaluation graph')

            params, _ = parser.parse_known_args()

            # Set random seed for this trial
            params.seed = trial_id
            seed_torch(params.seed)

            # Device configuration
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            print(f'Using device: {device}')
            params.device = device

            # Hyperparameter tuning with Optuna
            params.cell_feat_dim = trial.suggest_int('cell_feat_dim', 5, 305, step=5, log=False)
            params.cell_feat_dim = min([params.cell_feat_dim,
                                        adata_h5.X.shape[0] - 1,
                                        adata_h5.X.shape[1] - 1])
            params.k = trial.suggest_int('k', 5, 60, step=5)
            resolution = trial.suggest_float('resolution', 0.1, 5, step=0.1)
            n_clusters = trial.suggest_int('n_clusters', 2, 30, step=1, log=False)

            # PCA preprocessing
            sc.pp.pca(adata_h5, n_comps=params.cell_feat_dim)
            adata_X = adata_h5.obsm['X_pca']

            # Build spatial graph
            graph_dict = graph_construction(adata_h5.obsm['spatial'],
                                            adata_h5.shape[0],
                                            params)

            # Set output directory
            params.save_path = mk_dir(rundir)
            params.cell_num = adata_h5.shape[0]

            # Initialize and train conST model
            if params.use_img:
                img_transformed = np.load('./MAE-pytorch/extracted_feature.npy')
                img_transformed = (
                                              img_transformed - img_transformed.mean()) / img_transformed.std() * adata_X.std() + adata_X.mean()
                conST_net = conST_training(adata_X, graph_dict, params, n_clusters, img_transformed)
            else:
                conST_net = conST_training(adata_X, graph_dict, params, n_clusters)

            if params.use_pretrained:
                conST_net.load_model('conST_151673.pth')
            else:
                conST_net.pretraining()
                conST_net.major_training()

            # Extract learned embeddings
            conST_embedding = conST_net.get_embedding()

            # Clustering using Leiden algorithm
            adata_conST = anndata.AnnData(conST_embedding)
            adata_conST.obsm['spatial'] = adata_h5.obsm['spatial']

            sc.pp.neighbors(adata_conST, n_neighbors=params.eval_graph_n)

            # Find resolution that yields desired number of clusters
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
            eval_resolution = res_search_fixed_clus('leiden', adata_conST, n_clusters)
            adata_conST.write_h5ad(f'{rundir}/adata_conST_embedding.h5ad')

            cluster_key = "conST_leiden"
            sc.tl.leiden(adata_conST, key_added=cluster_key, resolution=eval_resolution,random_state=0)

            # Save clustering results to original AnnData object
            domain = adata_conST.obs[cluster_key].tolist()
            adata_h5.obs[f'pred_{trial_id}'] = domain
            labels = adata_h5.obs[f'pred_{trial_id}'] = adata_h5.obs[f'pred_{trial_id}'].astype('category')

            # --- timing ---
            end_time = time.time()
            during   = end_time - start_time
            _, peak_tm = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        # --- Save results ---
        memory_i = peak_tm / 1024 / 1024
        save_trial_results(trial, methoddir, labels, during, peak_memory[0], memory_i)

        # --- Return optimization metric (placeholder) ---
        return 0
    # --- Create or reset study and run trials ---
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