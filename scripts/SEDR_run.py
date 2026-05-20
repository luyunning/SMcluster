# =============================================================================
# SEDR_run.py
#
# Spatial clustering benchmark wrapper for SEDR.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - k             : number of nearest neighbours for spatial graph
#   - cell_feat_dim : number of PCA components for input features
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

method_name  = "SEDR"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'k': 20, 'cell_feat_dim': 200, 'n_clusters': 10}]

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
            import anndata
            import torch
            sys.path.append('PyScript/SEDR-master')
            import SEDR
            from SEDR.graph_func import graph_construction

            # --- suggest hyperparameters ---
            k             = trial.suggest_int('k', 5, 60, step=5)
            cell_feat_dim = trial.suggest_int('cell_feat_dim', 5, 305, step=5)
            n_clusters    = trial.suggest_int('n_clusters', 2, 30, step=1)

            # --- setup ---
            trial_id = trial.number
            rundir   = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            # Local per-trial seeds for SEDR (kept in both versions)
            np.random.seed(trial_id)
            torch.manual_seed(trial_id)
            torch.cuda.manual_seed(trial_id)

            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            print('===== Using device: ' + device)

            tracemalloc.start()
            start_time = time.time()

            # --- load and preprocess data ---
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)

            # Clamp PCA dims to valid range
            cell_feat_dim = min(cell_feat_dim, adata.X.shape[0] - 1, adata.X.shape[1] - 1)

            adata.var_names_make_unique()

            # PCA on expression data
            sc.pp.pca(adata, n_comps=cell_feat_dim)
            adata_X = adata.obsm['X_pca']


            import argparse
            parser = argparse.ArgumentParser(allow_abbrev=False)
            parser.add_argument('--k', type=int, default=10, help='parameter k in spatial graph')
            parser.add_argument('--knn_distanceType', type=str, default='euclidean',
                                help='graph distance type: euclidean/cosine/correlation')
            parser.add_argument('--epochs', type=int, default=200, help='Number of epochs to train.')
            parser.add_argument('--cell_feat_dim', type=int, default=200, help='Dim of PCA')  # 151673的200变为32
            parser.add_argument('--feat_hidden1', type=int, default=100, help='Dim of DNN hidden 1-layer.')
            parser.add_argument('--feat_hidden2', type=int, default=20, help='Dim of DNN hidden 2-layer.')
            parser.add_argument('--gcn_hidden1', type=int, default=32, help='Dim of GCN hidden 1-layer.')
            parser.add_argument('--gcn_hidden2', type=int, default=8, help='Dim of GCN hidden 2-layer.')
            parser.add_argument('--p_drop', type=float, default=0.2, help='Dropout rate.')
            parser.add_argument('--using_dec', type=bool, default=True, help='Using DEC loss.')
            parser.add_argument('--using_mask', type=bool, default=False, help='Using mask for multi-dataset.')
            parser.add_argument('--feat_w', type=float, default=10, help='Weight of DNN loss.')
            parser.add_argument('--gcn_w', type=float, default=0.1, help='Weight of GCN loss.')
            parser.add_argument('--dec_kl_w', type=float, default=10, help='Weight of DEC loss.')
            parser.add_argument('--gcn_lr', type=float, default=0.01, help='Initial GNN learning rate.')
            parser.add_argument('--gcn_decay', type=float, default=0.01, help='Initial decay rate.')
            parser.add_argument('--dec_cluster_n', type=int, default=10, help='DEC cluster number.')
            parser.add_argument('--dec_interval', type=int, default=20, help='DEC interval nnumber.')
            parser.add_argument('--dec_tol', type=float, default=0.00, help='DEC tol.')
            # ______________ Eval clustering Setting ______________
            parser.add_argument('--eval_resolution', type=int, default=1, help='Eval cluster number.')
            parser.add_argument('--eval_graph_n', type=int, default=20, help='Eval graph kN tol.')
            parser.add_argument('--name', type=str)
            parser.add_argument('--n_cluster', type=int)
            parser.add_argument('--input_dir', type=str)
            parser.add_argument('--output_dir', type=str)
            params, _ = parser.parse_known_args()
            params.device = device

            # Build spatial KNN graph
            graph_dict = graph_construction(adata, k, params)

            # Train SEDR with DEC
            sedr_net = SEDR.Sedr(adata_X, graph_dict, mode='clustering', device=device)
            if params.using_dec:
                sedr_net.train_with_dec(save_path=rundir, patience=15, early_stopping=False)
            else:
                sedr_net.train_without_dec(save_path=rundir, patience=15, early_stopping=False)
            sedr_feat, _, _, _ = sedr_net.process()


            # Build neighbour graph on SEDR embedding
            adata_sedr = anndata.AnnData(sedr_feat)
            adata_sedr.obsm['spatial'] = adata.obsm['spatial']
            sc.pp.neighbors(adata_sedr, n_neighbors=params.eval_graph_n)

            # Binary resolution search for target cluster count
            eval_resolution = res_search_fixed_clus_binary('leiden', adata_sedr, n_clusters)
            sc.tl.leiden(adata_sedr, key_added="leiden", resolution=eval_resolution,random_state=0)
            labels = adata_sedr.obs['leiden'].tolist()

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
