# =============================================================================
# sagMSI.py
#
# Spatial clustering benchmark wrapper for sagMSI.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - sim_threshold : similarity threshold for spatial-aware graph construction
#   - n_clusters    : target number of clusters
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

method_name  = "sagMSI"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'n_clusters': 20, 'sim_threshold': 0.84}]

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
            import pandas as pd
            import scipy.sparse as sp
            import torch
            import torch.optim as optim
            script_dir = r"PyScript/SagMSI-main"
            sys.path = [script_dir] + sys.path
            # Execute sagMSI config and library setup scripts
            exec(open(f"{script_dir}/config.py").read(), globals())
            exec(open(f"{script_dir}/used_libs.py").read(), globals())
            from utilis import load_data, load_high_dim_data
            from models import Autoencoder, GCN
            from training import train_AE_model, train_GCN_model
            from construct_graph import spatial_aware_graph
            from losses import custom_loss
            from config import get_arguments

            # --- suggest hyperparameters ---
            sim_threshold = trial.suggest_float('sim_threshold', 0.1, 1.0)
            n_clusters    = trial.suggest_int('n_clusters', 2, 50, step=1)

            # --- setup ---
            trial_id    = trial.number
            rundir      = f"{methoddir}/temp{trial_id}"
            pixel_count = 2
            os.makedirs(rundir, exist_ok=True)

            tracemalloc.start()
            start_time = time.time()

            # --- load and preprocess data ---
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)
            adata.var_names_make_unique()

            # Extract integer pixel coordinates
            xy       = adata.obsm['spatial'].astype("int")
            position = pd.DataFrame(xy, columns=['x', 'y'])

            # Convert expression matrix to integer array
            if sp.issparse(adata.X):
                X = adata.X.toarray()
            else:
                X = adata.X
            X = X.astype("int")
            metab_wideTable = pd.DataFrame(X)

            # Zero-index coordinates
            xindex = position["x"] - position["x"].min()
            yindex = position["y"] - position["y"].min()

            # Build 3-D MSI array and record flat indices for each pixel
            Metabarray = np.zeros(
                (xindex.max() + 1, yindex.max() + 1, metab_wideTable.shape[1]), dtype="int"
            )
            mark    = np.zeros((xindex.max() + 1, yindex.max() + 1), dtype="int")
            indices = []
            for idx, ((x, y), (_, row)) in enumerate(
                zip(zip(xindex, yindex), metab_wideTable.iterrows())
            ):
                Metabarray[x, y, :] = row
                mark[x, y] = 1
                flat_index = x * mark.shape[1] + y
                indices.append(flat_index)

            # Save transposed 2-D array for sagMSI autoencoder input
            np.save(
                f"{rundir}/Array2d.npy",
                np.transpose(
                    Metabarray.reshape(
                        Metabarray.shape[0] * Metabarray.shape[1], Metabarray.shape[2]
                    )
                ),
            )

            # Build sagMSI argument namespace
            parser = get_arguments()
            parser.add_argument('--input_H_data',     default=f'{script_dir}/datasets/data.txt', required=False)
            parser.add_argument('--save_latent_space', default=f'{rundir}/AE_low_dimensional_learned_data.npy', required=False)
            parser.add_argument('--input_L_data',     default=f'{rundir}/AE_low_dimensional_learned_data.npy', required=False)
            parser.add_argument('--mode',             default=True)
            parser.add_argument('--output_file',      default=f'{rundir}/segmenation_map.npy', required=False)
            parser.add_argument('--output_sagmap',    default=f'{rundir}/segmenation_map.png', required=False)
            parser.add_argument('--patience',         default=15, type=int, required=False)
            parser.add_argument('--early_stopping',   default=False,
                                type=lambda x: x.lower() == 'true', required=False)
            sag_args, _ = parser.parse_known_args()
            sag_args.input_H_data      = f"{rundir}/Array2d.npy"
            sag_args.save_latent_space = f"{rundir}/AE_low_dimensional_learned_data.npy"
            sag_args.input_L_data      = f"{rundir}/AE_low_dimensional_learned_data.npy"
            sag_args.mode              = True
            sag_args.num_classes       = n_clusters *2   # over-provision classes
            sag_args.sim_threshold     = sim_threshold
            sag_args.pixel_count       = pixel_count
            sag_args.height            = Metabarray.shape[0]
            sag_args.width             = Metabarray.shape[1]
            sag_args.early_stopping    = False
            sag_args.patience          = 15
            sag_args.output_sagmap     = f"{rundir}/segmenation_map.png"
            sag_args.output_file       = f"{rundir}/segmenation_map.npy"
            sag_args.save_AE_loss      = f"{rundir}/AE_low_dimensional_learned_loss.npy"

            # Run sagMSI: autoencoder + spatial-aware GCN
            def run_sagmsi(args_sag):
                high_dimensional_data, data_dim = load_high_dim_data(args_sag.input_H_data)
                model     = Autoencoder(data_dim, args_sag.latent_dim, args=args_sag)
                optimizer = optim.Adam(model.parameters(), lr=0.01)
                deep_embedding = train_AE_model(
                    model, high_dimensional_data, args_sag.AE_epochs, optimizer,
                    early_stopping=args_sag.early_stopping, patience=args_sag.patience,
                    save_path=os.path.dirname(args_sag.output_file), args=args_sag,
                )
                latent_representation = deep_embedding.detach().numpy()
                np.save(args_sag.save_latent_space, latent_representation)

                msi_data, num_features, x = load_data(
                    args_sag.input_L_data, args_sag.height, args_sag.width
                )
                graph, edge_index, edge_weight, adj_matrix = spatial_aware_graph(
                    msi_data, args_sag.pixel_count, args_sag.sim_threshold, num_features
                )
                num_nodes = graph.number_of_nodes()
                edge_num  = graph.number_of_edges()

                model_G    = GCN(num_features, args_sag.num_classes, args=args_sag)
                optimizer_G = torch.optim.SGD(model_G.parameters(), lr=0.007, momentum=0.9)
                get_segmented_map = train_GCN_model(
                    model_G, args_sag.gcn_epochs, optimizer_G, x, edge_index, edge_weight,
                    custom_loss, num_nodes, edge_num,
                    args_sag.output_file, args_sag.output_sagmap,
                    early_stopping=args_sag.early_stopping, patience=args_sag.patience,
                    save_path=os.path.dirname(args_sag.output_file), args=args_sag,
                )
                return get_segmented_map

            prediction = run_sagmsi(sag_args)
            np.save(sag_args.output_file, prediction)

            # Extract labels for valid pixels
            array         = prediction[mark == 1, :]
            rows          = [tuple(row) for row in array]
            unique_rows   = sorted(set(rows))
            row_to_code   = {row: idx for idx, row in enumerate(unique_rows)}
            encoded_array = np.array([row_to_code[tuple(row)] for row in array])

            # Re-sort labels to match original pixel order
            sortidx    = np.lexsort((xy[:, 1], xy[:, 0]))
            xysort_set = [tuple(row) for row in xy[sortidx]]
            xy_set     = [tuple(row) for row in xy]
            sortdict   = {k: v for k, v in zip(xysort_set, encoded_array)}
            labels     = [sortdict[xy_i] for xy_i in xy_set]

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
