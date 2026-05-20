import argparse
Parser=argparse.ArgumentParser()
Parser.add_argument('--input_dir',type=str,default='./data/')
Parser.add_argument('--config_dir',type=str,default='./data/')
Parser.add_argument('--dataname',type=str,default='dataname')
args,_=Parser.parse_known_args()
print("post:")
print(args.input_dir)
print(args.config_dir)
print("post")

import os
import numpy as np
import pandas as pd


def merge_npy_vectors(input_dir):
    """
    读取指定目录下各一级子目录中的trial_0.npy文件，合并为pandas数据框

    参数:
        input_dir: 根目录路径

    返回:
        pd.DataFrame: 列名为子目录名，行为向量元素的DataFrame
    """
    # 存储所有有效数据的字典 {子目录名: 向量数据}
    data_dict = {}

    # 检查输入目录是否存在
    if not os.path.isdir(input_dir):
        raise ValueError(f"输入目录 {input_dir} 不存在，请检查路径是否正确")

    # 遍历一级子目录
    for subdir_name in os.listdir(input_dir):
        subdir_path = os.path.join(input_dir, subdir_name)

        # 只处理一级子目录（跳过文件）
        if os.path.isdir(subdir_path):
            # 构建npy文件路径
            import glob
            import os

            # 查找所有匹配 trial_数字.npy 的文件
            npy_files = glob.glob(os.path.join(subdir_path, "trial_[0-9].npy"))
            # 或者更精确的模式（支持多位数字）
            # npy_files = glob.glob(os.path.join(subdir_path, "trial_[0-9]*.npy"))

            if npy_files:
                npy_file_path = npy_files[0]  # 取第一个
                print(f"找到文件: {npy_file_path}")
            else:
                print("未找到匹配的 trial_数字.npy 文件")
                npy_file_path = None

            # 检查文件是否存在
            if os.path.exists(npy_file_path):
                try:
                    # 读取npy文件
                    vector = np.load(npy_file_path)

                    # 验证是否为一维向量
                    if vector.ndim != 1:
                        print(f"警告: {subdir_name} 下的trial_0.npy不是一维向量，已跳过")
                        continue

                    # 将向量存入字典
                    data_dict[subdir_name] = vector
                    print(f"成功读取: {subdir_name}/trial_0.npy (长度: {len(vector)})")

                except Exception as e:
                    print(f"错误: 读取 {subdir_name}/trial_0.npy 失败 - {str(e)}")
            else:
                print(f"提示: {subdir_name} 下未找到trial_0.npy文件")

    # 如果没有找到任何有效数据，返回空DataFrame
    if not data_dict:
        print("警告: 未找到任何包含trial_0.npy的子目录")
        return pd.DataFrame()

    # 验证所有向量长度是否一致
    vector_lengths = [len(v) for v in data_dict.values()]
    if len(set(vector_lengths)) > 1:
        raise ValueError(f"错误: 各子目录下的向量长度不一致 - {dict(zip(data_dict.keys(), vector_lengths))}")

    # 将字典转换为DataFrame（列名为子目录名，行是向量元素）
    df = pd.DataFrame(data_dict)

    return df




INPUT_DIR = args.input_dir

try:
    # 执行合并操作
    result_df = merge_npy_vectors(INPUT_DIR)

    # 打印结果预览
    print("\n合并后的数据框预览:")
    print(result_df.head())

    # 可选：将结果保存为CSV文件
    result_df.to_csv(f"{INPUT_DIR}/merged_vectors.csv", index=False)
    print("\n结果已保存到 merged_vectors.csv")

except Exception as e:
    print(f"程序执行失败: {str(e)}")