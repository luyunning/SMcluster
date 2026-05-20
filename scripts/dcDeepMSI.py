# =============================================================================
# dcDeepMSI.py
#
# Spatial clustering benchmark wrapper for dcDeepMSI.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - n_clusters  : target number of clusters
#   - mode        : 'spat-contig' or 'spat-spor'
#   - stepsize_tv : total variation step size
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

method_name  = "dcDeepMSI"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'stepsize_tv': 1, 'mode': 'spat-contig', 'n_clusters': 30}]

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
            sys.path.append(r"PyScript/dc-DeepMSI-main")
            from config import get_arguments
            from trainer import Dimension_Reduction, Feature_Clustering

            # --- suggest hyperparameters ---
            n_clusters   = trial.suggest_int('n_clusters', 2, 50, step=1)
            mode         = trial.suggest_categorical('mode', ['spat-contig', 'spat-spor'])
            stepsize_tv  = trial.suggest_float('stepsize_tv', 0.2, 10.0)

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

            # Build dcDeepMSI argument namespace
            parser = get_arguments()
            parser.add_argument('--input_file',  default=f"{rundir}/Array2d.txt")
            parser.add_argument('--input_shape', default=tuple(Metabarray.shape))
            parser.add_argument('--mode',        default='spat-contig')
            parser.add_argument('--output_file', default=f'{rundir}/output')
            dc_args, _ = parser.parse_known_args()
            dc_args.use_gpu     = torch.cuda.is_available()
            dc_args.nChannel    = n_clusters *2   # over-provision channels
            dc_args.mode        = mode
            dc_args.stepsize_tv = stepsize_tv

            # Flatten 3-D array to 2-D for dcDeepMSI
            data_image = Metabarray.reshape(
                Metabarray.shape[0] * Metabarray.shape[1], Metabarray.shape[2]
            )

            # Run dimensionality reduction and feature clustering
            Dimension_Reduction(data_image, dc_args, early_stopping=False)
            im_Average2target = Feature_Clustering(data_image, dc_args, early_stopping=False)

            np.savetxt(dc_args.output_file + '.txt', im_Average2target, delimiter="\t")

            # Extract labels for valid pixels using recorded flat indices
            labels = im_Average2target[indices].tolist()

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
