import argparse
Parser_Proj_Info=argparse.ArgumentParser()
Parser_Proj_Info.add_argument('--input_dir',type=str,default='./')
Parser_Proj_Info.add_argument('--config_dir',type=str,default='./')
Parser_Proj_Info.add_argument('--dataname',type=str,default='dataname')
args_Proj_Info,_=Parser_Proj_Info.parse_known_args()
print("init:")
print(args_Proj_Info.input_dir)
print(args_Proj_Info.config_dir)
print(args_Proj_Info.dataname)
print("init")

import pandas as pd
import scanpy as sc
import re
import os
def get_input(file_path=r"./example.csv"):
    if re.search(".csv", file_path):
        input_file = pd.read_csv(file_path)
    elif re.search(".txt", file_path):
        input_file = pd.read_table(file_path)
    if "Y" in input_file.columns:
        xy = input_file[["X", "Y"]]
    elif "y" in input_file.columns:
        xy = input_file[["x", "y"]]
        xy.rename(columns={"x": "X", "y": "Y"}, inplace=True)
    xy=xy.to_numpy()
    X = input_file.iloc[:, 2:]
    X.fillna(0,inplace=True)
    adata = sc.AnnData(X)
    adata.obsm['spatial'] = xy
    """
    # 计算每行总和是否为 0
    if isinstance(adata.X, np.ndarray):
        nonzero_rows = adata.X.sum(axis=1) > 0
        nonzero_cols = adata.X.sum(axis=0) > 0
    else:  # 处理稀疏矩阵
        nonzero_rows = adata.X.sum(axis=1).A1 > 0
        nonzero_cols = adata.X.sum(axis=0).A1 > 0
    adata_filtered = adata[nonzero_rows, nonzero_cols].copy()
    adata_filtered.uns['spatial'] = adata_filtered.obsm['spatial']
    """
    return xy, X, adata.copy()#adata_filtered

if not os.path.exists(f"{args_Proj_Info.input_dir}/{args_Proj_Info.dataname}.h5ad"):
    xy, X, adata = get_input(file_path=args_Proj_Info.input_dir+"/"+args_Proj_Info.dataname+".csv")
    adata.write_h5ad(f"{args_Proj_Info.input_dir}/{args_Proj_Info.dataname}.h5ad")

