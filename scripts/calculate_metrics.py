import argparse
import os
import sys
import numpy as np
import pandas as pd

try:
    import anndata as ad
except Exception as e:
    print("ERROR: anndata not available:", e, file=sys.stderr)
    sys.exit(1)

try:
    import scipy
    from scipy import sparse
    from scipy.stats import f as f_dist
except Exception:
    sparse = None
    f_dist = None

try:
    from sklearn.neighbors import NearestNeighbors
except Exception as e:
    print("ERROR: scikit-learn not available:", e, file=sys.stderr)
    sys.exit(1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection

# -------------------------
# PAS
# -------------------------
def compute_PAS(cluster_labels, location, k=8):
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto")
    nn.fit(location)
    _, idx = nn.kneighbors(location, return_distance=True)
    nn_indices = idx[:, 1:]  # drop self
    labels = np.asarray(cluster_labels)
    results = [np.sum(labels[nn_indices[i]] != labels[i]) > k / 2
               for i in range(len(labels))]
    return float(np.mean(results))

# -------------------------
# GeoDetector q
# -------------------------
def compute_geodetector_q(y, labels):
    y = np.asarray(y, dtype=float)
    labels = np.asarray(labels)
    mask = np.isfinite(y)
    y, labels = y[mask], labels[mask]
    n = len(y)
    if n < 2:
        return np.nan, np.nan, np.nan
    var_total = np.var(y, ddof=1)
    if not np.isfinite(var_total) or var_total == 0:
        return 0.0, np.nan, np.nan
    unique_labels = pd.unique(labels)
    L = len(unique_labels)
    if L < 2:
        return 0.0, np.nan, np.nan
    ssw = sum(
        len(y[labels == lab]) * (np.var(y[labels == lab], ddof=1) if len(y[labels == lab]) >= 2 else 0.0)
        for lab in unique_labels
    )
    q = 1.0 - (ssw / (n * var_total))
    F_stat = p_value = np.nan
    if f_dist is not None and (1 - q) > 0 and L > 1 and (n - L) > 0:
        F_stat = (n - L) * q / ((L - 1) * (1 - q))
        p_value = 1.0 - f_dist.cdf(F_stat, L - 1, n - L)
    return float(q), float(F_stat), float(p_value)

def iter_features(X):
    if sparse is not None and sparse.issparse(X):
        X = X.tocsc()
        for i in range(X.shape[1]):
            yield X.getcol(i).toarray().ravel()
    else:
        X = np.asarray(X)
        for i in range(X.shape[1]):
            yield X[:, i]

# -------------------------
# Spatial plot helpers
# -------------------------
def rgb_to_lab(rgb):
    def inv_gamma(u):
        return ((u + 0.055) / 1.055) ** 2.4 if u > 0.04045 else u / 12.92
    r, g, b = [inv_gamma(c) for c in rgb]
    X = r * 0.4124 + g * 0.3576 + b * 0.1805
    Y = r * 0.2126 + g * 0.7152 + b * 0.0722
    Z = r * 0.0193 + g * 0.1192 + b * 0.9505
    Xn, Yn, Zn = 0.95047, 1.0, 1.08883
    def f(t): return t ** (1/3) if t > 0.008856 else (7.787 * t + 16/116)
    fx, fy, fz = f(X/Xn), f(Y/Yn), f(Z/Zn)
    return np.array([116*fy - 16, 500*(fx - fy), 200*(fy - fz)])

def hex_to_rgb01(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

def assign_color(default_colors, cluster_labels, theedge, deltaE=5.0):
    lab_colors = {c: rgb_to_lab(hex_to_rgb01(c)) for c in default_colors}
    adj = {lab: set() for lab in cluster_labels}
    for _, row in theedge.iterrows():
        l1, l2 = str(row["label1"]), str(row["label2"])
        if l1 in adj and l2 in adj:
            adj[l1].add(l2); adj[l2].add(l1)
    assigned  = {lab: None for lab in cluster_labels}
    available = list(default_colors)
    order = sorted(cluster_labels, key=lambda x: len(adj[x]), reverse=True)
    assigned[order[0]] = available.pop(0)
    for cl in order[1:]:
        neighbors = [assigned[n] for n in adj[cl] if assigned[n] is not None]
        if not neighbors:
            assigned[cl] = available.pop(0); continue
        best, best_dE = None, -np.inf
        for cand in available:
            dE = min(np.linalg.norm(lab_colors[cand] - lab_colors[nc]) for nc in neighbors)
            if dE > best_dE: best_dE, best = dE, cand
        if best is not None and best_dE >= deltaE:
            assigned[cl] = best; available.remove(best)
        else:
            assigned[cl] = available.pop(0)
    return assigned

def find_boundaries_points(coords_df):
    coord_map = {(r["x"], r["y"]): r["label"] for _, r in coords_df.iterrows()}
    rows = []
    for (x, y), lab in coord_map.items():
        for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            nb = (x+dx, y+dy)
            if nb in coord_map and coord_map[nb] != lab:
                rows.append({"x": (x+nb[0])/2, "y": (y+nb[1])/2,
                              "label1": lab, "label2": coord_map[nb]})
    return pd.DataFrame(rows).drop_duplicates() if rows else \
           pd.DataFrame(columns=["x","y","label1","label2"])

def find_boundaries_segments(coords_df):
    coord_map = {(r["x"], r["y"]): r["label"] for _, r in coords_df.iterrows()}
    segs = []
    for (x, y), lab in coord_map.items():
        for dx, dy, direction in [(1,0,"x"),(-1,0,"x"),(0,1,"y"),(0,-1,"y")]:
            nb = (x+dx, y+dy)
            if nb in coord_map and coord_map[nb] != lab:
                if direction == "x":
                    segs.append({"x":(x+nb[0])/2,"y":y-0.5,
                                 "xend":(x+nb[0])/2,"yend":y+0.5})
                else:
                    segs.append({"x":x-0.5,"y":(y+nb[1])/2,
                                 "xend":x+0.5,"yend":(y+nb[1])/2})
    return pd.DataFrame(segs).drop_duplicates() if segs else \
           pd.DataFrame(columns=["x","y","xend","yend"])

def plot_clustering_spatial(xy, labels, out_png, title="clustering_spatial_plot"):
    coords = pd.DataFrame({"x": xy[:,0], "y": xy[:,1], "label": labels})
    theedge      = find_boundaries_points(coords)
    edge_segs    = find_boundaries_segments(coords)
    labels_cat   = pd.Categorical(coords["label"])
    n_clusters   = len(labels_cat.categories)
    cmap         = plt.get_cmap("tab20")
    default_cols = [matplotlib.colors.rgb2hex(cmap(i % 20)) for i in range(n_clusters)]
    assigned     = assign_color(default_cols, list(labels_cat.categories), theedge)

    fig, ax = plt.subplots(figsize=(6, 6))
    patches, colors = [], []
    for xi, yi, lab in zip(coords["x"], coords["y"], labels_cat):
        patches.append(Rectangle((xi-0.5, yi-0.5), 1, 1))
        colors.append(assigned[str(lab)])
    ax.add_collection(PatchCollection(patches, facecolor=colors, edgecolor="none"))
    for _, s in edge_segs.iterrows():
        ax.plot([s["x"], s["xend"]], [s["y"], s["yend"]], color="black", linewidth=0.3)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(""); ax.set_ylabel("")
    for spine in ax.spines.values(): spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Calculate metrics for a clustering run.")
    parser.add_argument("--rundir", required=True, help="Run output directory")
    parser.add_argument("--k_pas",  type=int, default=8, help="k for PAS (default: 8)")
    args, _ = parser.parse_known_args()

    rundir   = os.path.abspath(args.rundir)
    run_name = os.path.basename(rundir)
    h5ad_path = os.path.join(os.path.dirname(rundir), f"{run_name}.h5ad")

    if not os.path.exists(h5ad_path):
        print(f"ERROR: h5ad not found: {h5ad_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading: {h5ad_path}")
    adata = ad.read_h5ad(h5ad_path)

    # ── cluster labels ────────────────────────────────────────────────────────
    if adata.obs.shape[1] < 1:
        print("ERROR: adata.obs has no columns", file=sys.stderr)
        sys.exit(1)
    labels = adata.obs.iloc[:, 0].astype(str).values

    # ── spatial coordinates ───────────────────────────────────────────────────
    if "spatial" not in adata.obsm:
        print("ERROR: adata.obsm['spatial'] not found", file=sys.stderr)
        sys.exit(1)
    xy = np.asarray(adata.obsm["spatial"])

    # ── expression matrix ─────────────────────────────────────────────────────
    X = adata.X

    # ── PAS ───────────────────────────────────────────────────────────────────
    print("Computing PAS...")
    pas_value = compute_PAS(labels, xy, k=args.k_pas)

    # ── median ETA² (GeoDetector q) ───────────────────────────────────────────
    print("Computing GeoDetector q per feature...")
    q_values = [compute_geodetector_q(np.log1p(col), labels)[0] for col in iter_features(X)]
    median_eta2 = float(np.nanmedian(q_values)) if q_values else np.nan

    # ── runtime stats from adata.uns ─────────────────────────────────────────
    memory = adata.uns.get("memory", np.nan)[-1]
    time   = adata.uns.get("time",   np.nan)[-1]

    # ── Output 1: metrics.csv ─────────────────────────────────────────────────
    metrics = pd.DataFrame({
        "metric": ["PAS", "median_ETA2", "memory", "time"],
        "value":  [pas_value, median_eta2, memory, time]
    })
    out_metrics = os.path.join(rundir, "metrics.csv")
    metrics.to_csv(out_metrics, index=False)
    print(f"Saved: {out_metrics}")

    # ── Output 2: labels.csv ──────────────────────────────────────────────────
    # Replaces trial_N.npy as the R-readable per-pixel result file.
    # Columns: x (int), y (int), label (str)
    # This file is consumed by the R post-processing step (cl_worker Stage 3)
    # to build merged_vectors.csv across all runs.
    labels_df = pd.DataFrame({
        "x":     xy[:, 0].astype(int),
        "y":     xy[:, 1].astype(int),
        "label": labels
    })
    out_labels = os.path.join(rundir, "labels.csv")
    labels_df.to_csv(out_labels, index=False)
    print(f"Saved: {out_labels}")

    # ── Output 3: clustering_spatial_plot.png ─────────────────────────────────
    out_png = os.path.join(rundir, "clustering_spatial_plot.png")
    print(f"Drawing spatial plot: {out_png}")
    plot_clustering_spatial(xy, labels, out_png, title=run_name)
    print(f"Saved: {out_png}")

    print("Done.")

if __name__ == "__main__":
    main()
