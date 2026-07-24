import xarray as xr
import numpy as np
import gc
import torch
from torch.utils.data import Dataset, DataLoader
import os

# ===================== 全局归一化极值 =====================
WIND_MIN = -30.0
WIND_MAX = 30.0
SWH_MIN = 0.0
SWH_MAX = 15.0

def load_single_nc_slice(nc_path, mask_nc_path):
    """
    读取单月ERA5 nc，掩膜处理 + NaN填充 + 极值截断 + MinMax归一化
    return: x (T,2,H,W) 归一化风场, y (T,1,H,W) 归一化波高
    """
    # 加载海陆掩膜
    with xr.open_dataset(mask_nc_path, cache=False) as mask_ds:
        lsm = mask_ds["lsm"].values.astype(np.float32)
        land_mask = lsm == 1.0  # True=陆地

    with xr.open_dataset(nc_path, engine="netcdf4", cache=False) as ds:
        # 1. 风场读取、截断、归一化
        u10 = ds["u10"].values.astype(np.float32)
        v10 = ds["v10"].values.astype(np.float32)
        u10 = np.clip(u10, WIND_MIN, WIND_MAX)
        v10 = np.clip(v10, WIND_MIN, WIND_MAX)
        # MinMax归一化 [0,1]
        u10 = (u10 - WIND_MIN) / (WIND_MAX - WIND_MIN)
        v10 = (v10 - WIND_MIN) / (WIND_MAX - WIND_MIN)
        x = np.stack([u10, v10], axis=1)  # (T,2,H,W)

        # 2. 波高处理：陆地置0 → NaN填0 → 截断 → 归一化
        swh = ds["swh"].values.astype(np.float32)
        T, H, W = swh.shape
        # 扩展mask到三维 (1, H, W) 广播匹配(T,H,W)
        mask_3d = np.broadcast_to(land_mask, swh.shape)
        # 陆地全部置0
        swh = np.where(mask_3d, 0.0, swh)
        swh = np.nan_to_num(swh, nan=0.0)
        swh = np.clip(swh, SWH_MIN, SWH_MAX)
        # 波高归一化
        swh = (swh - SWH_MIN) / (SWH_MAX - SWH_MIN)
        y = np.expand_dims(swh, axis=1)  # (T,1,H,W)

    # 释放内存
    del u10, v10, swh, land_mask, lsm
    gc.collect()
    return x, y

def load_year_folder_batch(root_data_dir, target_years, mask_nc_path):
    """
    批量读取多年文件夹下所有月度nc，同一年份按月拼接完整时序
    :param root_data_dir: 根目录 r"D:\study\wave_height\DATA"
    :param target_years: 需要读取的年份列表 [2014,2015,2024]
    :param mask_nc_path: 海陆掩膜nc路径
    :return: data_cache = [(x_year, y_year), ...] 每个元素是一整年拼接好的时序
    """
    data_cache = []
    for year in target_years:
        year_folder = os.path.join(root_data_dir, str(year))
        if not os.path.exists(year_folder):
            print(f"警告：不存在年份文件夹 {year_folder}，跳过")
            continue

        # 按月排序 01~12
        month_nc_list = []
        for month in range(1, 13):
            nc_name = f"{year}{month:02d}.nc"
            nc_full_path = os.path.join(year_folder, nc_name)
            if os.path.exists(nc_full_path):
                month_nc_list.append(nc_full_path)
            else:
                print(f"警告：缺失文件 {nc_full_path}")

        if len(month_nc_list) == 0:
            print(f"年份{year}无有效nc文件，跳过")
            continue

        # 按月依次读取、拼接全年时序
        x_year_list = []
        y_year_list = []
        for nc_p in month_nc_list:
            x_month, y_month = load_single_nc_slice(nc_p, mask_nc_path)
            x_year_list.append(x_month)
            y_year_list.append(y_month)
            print(f"已加载月度文件：{nc_p} | x shape {x_month.shape}")

        # 拼接全年 (T_total,2,H,W) / (T_total,1,H,W)
        x_full_year = np.concatenate(x_year_list, axis=0)
        y_full_year = np.concatenate(y_year_list, axis=0)
        data_cache.append((x_full_year, y_full_year))
        print(f"==== 年份{year}加载完成，全年总时序长度 T={x_full_year.shape[0]} ====\n")

    return data_cache

class WaveDataset(Dataset):
    def __init__(self, data_list, seq_len=120):
        self.seq_len = seq_len
        self.all_x = []
        self.all_y = []
        self.sample_index_map = []

        total_sample = 0
        for file_idx, (x_arr, y_arr) in enumerate(data_list):
            T = x_arr.shape[0]
            max_start = T - seq_len
            if max_start <= 0:
                print(f"警告：文件{file_idx}时序不足{seq_len}，跳过")
                continue
            self.all_x.append(x_arr)
            self.all_y.append(y_arr)
            for t_start in range(max_start):
                self.sample_index_map.append((file_idx, t_start))
            total_sample += max_start

        self.total_samples = len(self.sample_index_map)
        print(f"数据集初始化完成，总训练样本：{self.total_samples}")

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        file_id, t_start = self.sample_index_map[idx]
        x_full = self.all_x[file_id]
        y_full = self.all_y[file_id]

        # 截取小时时序 (,2,H,W)
        x_seq = x_full[t_start: t_start + self.seq_len]
        # 转换维度 (C, T, H, W) 适配ConvLSTM
        x_seq = np.transpose(x_seq, (1, 0, 2, 3))

        # 预测目标
        target_y = y_full[t_start + self.seq_len].squeeze(0)

        x_tensor = torch.from_numpy(x_seq).float()
        y_tensor = torch.from_numpy(target_y).float()
        return x_tensor, y_tensor


# ------------------- 数据加载验证---------
# if __name__ == "__main__":
#     mask_path = r"D:\study\wave_height\data\lsm_land_seaice_merge.nc"
#     nc_file_paths = [
#         r"D:\study\wave_height\data\era5_0.5_202401.nc",
#         r"D:\study\wave_height\data\era5_0.5_202402.nc"
#     ]

#     data_cache = []
#     for nc_p in nc_file_paths:
#         x_data, y_data = load_single_nc_slice(nc_p, mask_path)
#         data_cache.append((x_data, y_data))
#         print(f"加载完成：{nc_p} | x shape {x_data.shape}")

#     train_dataset = WaveSeqDataset(data_cache, seq_len=24)
#     train_loader = DataLoader(
#         train_dataset,
#         batch_size=4,
#         shuffle=True,
#         num_workers=0,
#         drop_last=True
#     )

#     for batch_x, batch_y in train_loader:
#         print("输入 [B, C=2, T=24, H, W]:", batch_x.shape)
#         print("标签 [B, H, W]:", batch_y.shape)
#         print("输入数值范围：", batch_x.min().item(), "~", batch_x.max().item())
#         print("标签数值范围：", batch_y.min().item(), "~", batch_y.max().item())
#         break