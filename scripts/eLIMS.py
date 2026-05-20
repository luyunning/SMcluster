# =============================================================================
# eLIMS.py
#
# Spatial clustering benchmark wrapper for eLIMS.
# Hyperparameter search is managed by Optuna; shared utilities are imported
# from run_experiment_framework.py.
#
# Hyperparameters searched:
#   - n_chunks   : number of feature-subset chunks for ensemble clustering
#   - n_clusters : target number of clusters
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

method_name  = "eLIMS"
cover        = False
storage_url  = build_sqlite_storage(args_proj.input_dir, args_proj.dataname)
n_trials     = 1
metrics_keys = ['NMI']

# Default hyperparameter values (can be overridden via CLI)
trial_manuals = [{'n_chunks': 5, 'n_clusters': 30}]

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
        Spatial transcriptomics segmentation using eLIMS (ensemble clustering).
        This script transforms spatial transcriptomics data into a 2D grid,
        applies dimensionality reduction on random data chunks, and performs
        ensemble clustering to obtain final segmentation maps.
        """

        import sys
        import os
        import time
        import warnings
        import argparse
        import pickle
        import tracemalloc
        import numpy as np
        import pandas as pd
        import scanpy as sc
        import scipy.sparse as sp
        from matplotlib import pyplot as plt
        from sklearn.cluster import KMeans, Birch
        from sklearn.decomposition import TruncatedSVD
        from sklearn.metrics import silhouette_score
        import scipy.cluster.hierarchy as sch
        from scipy.stats.mstats import spearmanr

        # Add eLIMS source directory to Python path
        sys.path = [r'PyScript/eLIMS-main'] + sys.path
        from utilis import Dimensionality_reduction, f_ensemble_clustering, coo_mat, find_nearest, discrete_cmap

        warnings.filterwarnings("ignore")

        # =============================================================================
        # Main execution (inside memory monitoring context)
        # =============================================================================
        with monitor_peak_memory() as peak_memory:
            # Hyperparameter suggestions from Optuna
            n_chunks = trial.suggest_int('n_chunks', 1, 20)
            n_clusters = trial.suggest_int('n_clusters', 10, 30, log=False, step=1)

            trial_id = trial.number
            rundir = f"{methoddir}/temp{trial_id}"
            os.makedirs(rundir, exist_ok=True)

            # Start timing and memory tracking
            tracemalloc.start()
            start_time = time.time()

            # Load and preprocess data
            adata = sc.read_h5ad(f'{datadir}/{name}.h5ad')
            adata = run_my_preprocess(adata)
            print(adata)

            # Extract spatial coordinates
            xy = adata.obsm['spatial'].astype("int")
            position = pd.DataFrame(xy, columns=['x', 'y'])

            # Extract expression matrix (convert to dense if necessary)
            if sp.issparse(adata.X):
                X = adata.X.toarray()
            else:
                X = adata.X
            print(X[:, :])
            print(X.dtype)

            metab_wideTable = pd.DataFrame(X)

            # Normalize coordinates to start from zero
            xindex = position["x"] - position["x"].min()
            yindex = position["y"] - position["y"].min()

            # Build a 2D grid array for the data
            Metabarray = np.zeros((xindex.max() + 1, yindex.max() + 1, metab_wideTable.shape[1]),
                                  dtype="int")
            mark = np.zeros((xindex.max() + 1, yindex.max() + 1), dtype="int")
            indices = []  # flattened indices of original points

            for idx, ((x, y), (_, row)) in enumerate(zip(zip(xindex, yindex),
                                                         metab_wideTable.iterrows())):
                Metabarray[x, y, :] = row
                mark[x, y] = 1
                flat_index = x * mark.shape[1] + y
                indices.append(flat_index)

            # Reshape the 3D array to 2D (cells × features)
            data = Metabarray.reshape(Metabarray.shape[0] * Metabarray.shape[1],
                                      Metabarray.shape[2])
            print("Reshaped data shape:", data.shape)

            # --- eLIMS processing begins ---
            # Simulate command-line arguments for eLIMS
            parser = argparse.ArgumentParser(allow_abbrev=False)
            parser.add_argument('--input_file', help='input file name', required=False)
            parser.add_argument('--input_shape', help='input file shape', type=int, nargs='+', required=False)
            parser.add_argument('--output_file', default='output.txt', type=str,
                                help='The response of eLIMS')
            parser.add_argument('--n_chunks', type=int, default=5)
            args, _ = parser.parse_known_args()

            # Override arguments with our values
            args.input_shape = [Metabarray.shape[0], Metabarray.shape[1]]
            args.n_chunks = n_chunks
            args.output_file = f"{rundir}/output.txt"

            image_shape = tuple(args.input_shape)

            # Generate random chunks from the original data
            chunk_size = int(data.shape[1] * 0.80)
            chunks = []
            for _ in range(args.n_chunks):
                subset_indices = np.random.choice(data.shape[1], size=chunk_size,replace=False)
                chunk = data[:, subset_indices]
                chunks.append(chunk)

            # Reduce dimensionality of each chunk to 3 components
            DR_chunks = Dimensionality_reduction(chunks, n_components=3)

            # Save DR result for potential debugging
            with open(f'{rundir}/eLIMS_DR_chunks_obj.pkl', 'wb') as f:
                pickle.dump(DR_chunks, f)

            # Ensemble clustering
            e_clusterings, k_clustersss = f_ensemble_clustering(
                DR_chunks,
                np.arange( int(n_clusters *0.8), n_clusters *2),
                default_n_clusters=n_clusters,
                save_path=rundir
            )
            print(f"k-clusters: {k_clustersss}")
            print(f"Ensemble Clustering: {e_clusterings}")
            print(f"Length of ensemble_clusterings: {len(e_clusterings)}")

            labels_arrayA = np.array(e_clusterings)
            print("Output shape:", labels_arrayA.shape)

            # Compute co‑occurrence matrix and reduce dimensionality via SVD
            co_matrix = coo_mat(e_clusterings)
            SVD_threshold = 0.99
            svd = TruncatedSVD(n_components=51, n_iter=50)
            pcs_all = svd.fit_transform(co_matrix)
            evr = svd.explained_variance_ratio_
            evr_cumsum = np.cumsum(evr)
            cut_evr = find_nearest(evr_cumsum, SVD_threshold)
            nPCs = np.where(evr_cumsum == cut_evr)[0][0] + 1
            if nPCs >= 50:
                nPCs = 50
            new_pc = pcs_all[:, :nPCs]
            print(f"New PC shape: {new_pc.shape}")

            # Hierarchical clustering on reduced co‑occurrence matrix
            p_clus = sch.linkage(pcs_all[:, :nPCs], method='complete', metric='cosine')
            predict_clustering = sch.fcluster(p_clus, t=k_clustersss, criterion='maxclust') - 1

            # Save final clustering to file
            np.savetxt(args.output_file, predict_clustering)
            print(f"Final clustering shape: {predict_clustering.shape}")

            # Visualize the segmentation map
            cmap = discrete_cmap(18, 'jet')
            plt.imshow(predict_clustering.reshape(image_shape), cmap)
            plt.title('Seg-Map')
            plt.savefig(f'{rundir}/voting-eLIMS.png')
            plt.close()

            # Map cluster labels back to the original points (only where data exists)
            prediction = predict_clustering
            array = prediction[mark.flatten() == 1]

            # Encode unique clusters to consecutive integers
            unique_rows = sorted(set(array))
            row_to_code = {row: idx for idx, row in enumerate(unique_rows)}
            encoded_array = np.array([row_to_code[row] for row in array])

            # Reorder labels to match original spatial order
            sortidx = np.lexsort((xy[:, 1], xy[:, 0]))
            xysort_set = [tuple(row) for row in xy[sortidx]]
            xy_set = [tuple(row) for row in xy]
            sortdict = {k: v for k, v in zip(xysort_set, encoded_array)}
            sortlabels = [sortdict[xy_i] for xy_i in xy_set]

            labels = sortlabels

            # Optional: evaluate against ground truth (commented)
            # obs_df = adata.obs.dropna()
            # ari = adjusted_rand_score(obs_df['mclust'], obs_df['Region'])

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
