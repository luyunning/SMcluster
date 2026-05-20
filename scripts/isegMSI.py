# =============================================================================
# isegMSI.py
#
# Spatial clustering benchmark wrapper for isegMSI.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - stepsize_sim : similarity step size for iSegMSI
#   - stepsize_con : continuity step size for iSegMSI
#   - n_clusters   : target number of clusters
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

method_name  = "isegMSI"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'stepsize_sim': 1, 'stepsize_con': 1, 'n_clusters': 30}]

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
            sys.path = ["PyScript/iSegMSI-main"] + sys.path
            from config import get_arguments
            from Module import Dimension_Reduction, Feature_Clustering

            # --- suggest hyperparameters ---
            stepsize_sim = trial.suggest_float('stepsize_sim', 0.1, 5.0)
            stepsize_con = trial.suggest_float('stepsize_con', 0.1, 5.0)
            n_clusters   = trial.suggest_int('n_clusters', 2, 50, step=1)

            # --- setup ---
            trial_id = trial.number
            rundir   = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            tracemalloc.start()
            start_time = time.time()

            # --- load and preprocess data ---
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)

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

            # Flatten 3-D array to 2-D for iSegMSI
            input_data = Metabarray.reshape(
                Metabarray.shape[0] * Metabarray.shape[1], Metabarray.shape[2]
            )

            # Build iSegMSI argument namespace
            parser = get_arguments()
            parser.add_argument('--input_file',    required=False)
            parser.add_argument('--input_shape',   type=int, nargs='+', required=False)
            parser.add_argument('--DR_mode',       default='umap')
            parser.add_argument('--n_components',  type=int, default=3)
            parser.add_argument('--use_scribble',  default=0, type=int)
            parser.add_argument('--input_scribble')
            parser.add_argument('--output_file',   required=False)
            parser.add_argument('--patience',      default=15, type=int)
            parser.add_argument('--early_stopping', default=False,
                                type=lambda x: x.lower() == 'true')
            iseg_args, _ = parser.parse_known_args()
            iseg_args.input_file    = f"{rundir}/Array2d.txt"
            iseg_args.output_file   = f"{rundir}/output"
            iseg_args.input_shape   = Metabarray.shape
            iseg_args.use_scribble  = 0
            iseg_args.visualize     = False
            iseg_args.patience      = 15
            iseg_args.early_stopping = False
            iseg_args.stepsize_sim  = stepsize_sim
            iseg_args.stepsize_con  = stepsize_con
            iseg_args.nChannel      = n_clusters *2   # over-provision channels
            iseg_args.minLabels     = int(n_clusters *0.8)
            iseg_args.maxIter       = 2000

            # Run iSegMSI dimensionality reduction and feature clustering
            Embedding_data = Dimension_Reduction(input_data, iseg_args)
            im_target      = Feature_Clustering(Embedding_data, iseg_args)
            np.save(iseg_args.output_file + '.npy', im_target)

            # Extract labels for valid pixels
            prediction    = im_target
            array         = prediction[mark.flatten() == 1]
            unique_rows   = sorted(set(array))
            row_to_code   = {row: idx for idx, row in enumerate(unique_rows)}
            encoded_array = np.array([row_to_code[row] for row in array])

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
