import os
import xarray as xr
import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm
from data_load import load_single_nc_slice, load_year_folder_batch
from model import TemporalSpatialSeparateUNet

# ===================== 全局参数 和训练完全对齐 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pred_time = 720
WIND_MIN = -30.0
WIND_MAX = 30.0
SWH_MIN = 0.0
SWH_MAX = 15.0
SEQ_LEN = 120          # 回看120小时真实风场窗口
PRED_TOTAL_H = 14 * 24# 原自回归最大预报时长，本脚本不使用
MASK_PATH = r"/root/autodl-tmp/wave_height/lsm_land_seaice_merge.nc"
ROOT_DATA = r"/root/autodl-tmp/wave_height/data"
CHECKPOINT_PATH = r"/root/autodl-tmp/wave_height_2.0/checkpoints/wave_height.pth"
SAVE_ROOT = r"/root/autodl-tmp/wave_height_2.0/Result/infer1"
os.makedirs(SAVE_ROOT, exist_ok=True)

# 逆归一化函数
def inv_norm_wind(norm_wind):
    return norm_wind * (WIND_MAX - WIND_MIN) + WIND_MIN

def inv_norm_swh(norm_swh):
    return norm_swh * (SWH_MAX - SWH_MIN) + SWH_MIN

# 绘图函数复用
def matplotlib_imshow(img, one_channel=True, vmin=0, vmax=20):
    if one_channel:
        npimg = img.detach().cpu().numpy() if torch.is_tensor(img) else img
        plt.imshow(npimg, cmap="turbo", vmin=vmin, vmax=vmax)
        plt.gca().invert_yaxis()
        plt.colorbar()
    else:
        npimg = img.detach().cpu().numpy() if torch.is_tensor(img) else img
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.gca().invert_yaxis()
    return plt.gcf()

def sliding_window_single_step_infer(model, x_all, y_all, mask_2d, lat_coords, lon_coords):
    """
    非自回归单步滑动窗口推理：
    输入：SEQ_LEN=120h历史真实风场(u,v)，预测未来1h SWH；窗口逐小时滑动，全程使用真实风场，不回灌预测浪高
    :param model: TemporalSpatialSeparateUNet
    :param x_all: 全局风场数组 [T, 2, lat, lon] 归一化后
    :param y_all: 全局浪高标签 [T, 1, lat, lon] 归一化后
    :param mask_2d: 海陆mask [lat,lon], 1=陆地 0=海洋
    :param lat_coords: 纬度坐标数组
    :param lon_coords: 经度坐标数组
    :return: rmse_figure, relative_rmse_figure, correlation_coefficients, bias, pred_seq, true_seq
    """
    mask_2d = np.squeeze(mask_2d)
    ocean_mask = 1.0 - mask_2d 
    lat, lon = mask_2d.shape

    total_time = x_all.shape[0]
    window_len = SEQ_LEN
    pred_total_steps = total_time - window_len

    # 存储全部预测、真值场 [0=pred,1=true, time, lat, lon]
    full_data_stack = np.zeros([2, pred_total_steps, lat, lon], dtype=np.float32)
    pred_seq = []
    true_seq = []
    frame_images = []

    count = 0
    model.eval()
    with torch.no_grad():
        for t_start in tqdm(range(pred_total_steps), desc="滑动窗口单步预测"):
            # 截取120h滑动窗口风场 [120,2,lat,lon]
            wind_window_np = x_all[t_start : t_start + window_len, :, :, :]
            target_t = t_start + window_len
            swh_true_np = y_all[target_t, 0, :, :]

            # 构造模型输入 [B, C, T, lat, lon] B=1
            wind_tensor = torch.from_numpy(wind_window_np).float().permute(1,0,2,3).unsqueeze(0).to(device)
            # 直接传入双通道风场，只传一个参数
            pred_norm = model(wind_tensor)
            pred_norm = torch.unsqueeze(pred_norm, 0)

            # 逆归一化到真实米级
            pred_meter = inv_norm_swh(pred_norm.detach().cpu()).numpy()
            true_meter = inv_norm_swh(torch.from_numpy(swh_true_np)).numpy()

            # 陆地置0屏蔽
            pred_meter = pred_meter * ocean_mask
            true_meter = true_meter * ocean_mask

            pred_2d = np.squeeze(pred_meter)
            true_2d = np.squeeze(true_meter)

            full_data_stack[0, count, :, :] = pred_2d
            full_data_stack[1, count, :, :] = true_2d
            pred_seq.append(pred_2d)
            true_seq.append(true_2d)

            pred_2d = np.squeeze(pred_meter)
            true_2d = np.squeeze(true_meter)

            full_data_stack[0, count, :, :] = pred_2d
            full_data_stack[1, count, :, :] = true_2d
            pred_seq.append(pred_2d)
            true_seq.append(true_2d)

            # ===================== 自适应色标绘图（核心修改） =====================
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            curr_pred = pred_2d
            curr_true = true_2d
            err_2d = np.abs(pred_2d - true_2d)

            # 1. 预测浪高：自适应极值
            vmin_p = curr_pred.min()
            vmax_p = curr_pred.max()
            im0 = axes[0].imshow(curr_pred, cmap="turbo", vmin=vmin_p, vmax=vmax_p)
            axes[0].invert_yaxis()
            axes[0].set_title(f"单步预测 | 第{count+1}预报小时\nSWH [{vmin_p:.2f}, {vmax_p:.2f}] m")
            plt.colorbar(im0, ax=axes[0])

            # 2. 真实浪高：自适应极值
            vmin_t = curr_true.min()
            vmax_t = curr_true.max()
            im1 = axes[1].imshow(curr_true, cmap="turbo", vmin=vmin_t, vmax=vmax_t)
            axes[1].invert_yaxis()
            axes[1].set_title(f"真实SWH | 时序t={target_t}\nSWH [{vmin_t:.2f}, {vmax_t:.2f}] m")
            plt.colorbar(im1, ax=axes[1])

            # 3. 绝对误差：下限固定0，上限自适应
            vmax_e = err_2d.max()
            im2 = axes[2].imshow(err_2d, cmap="plasma", vmin=0, vmax=vmax_e)
            axes[2].invert_yaxis()
            axes[2].set_title(f"逐格绝对误差 MAE(m)\nMax Err = {vmax_e:.2f} m")
            plt.colorbar(im2, ax=axes[2])

            plt.tight_layout()
            # 画布转opencv图像
            fig.canvas.draw()
            # 改用 tostring_argb，通道顺序 A R G B
            raw_buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
            w, h = fig.canvas.get_width_height()
            raw_buf = raw_buf.reshape((h, w, 4))
            # 丢弃透明通道A，取出 R G B
            img_rgb = raw_buf[..., 1:]
            # 转opencv BGR
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            frame_images.append(img_bgr)
            plt.close(fig)

            count += 1

    # ===================== 计算空间评价指标 =====================
    rmse_figure = np.sqrt(np.mean(np.square(full_data_stack[0] - full_data_stack[1]), axis=0))
    label_mean = np.mean(true_seq, axis=0)
    relative_rmse_figure = rmse_figure / np.where(label_mean == 0, 1.0, label_mean)
    bias = np.mean(full_data_stack[0] - full_data_stack[1], axis=0)

    # 逐网格皮尔逊相关系数
    correlation_coefficients = np.zeros([lat, lon], dtype=np.float32)
    for i in range(lat):
        for j in range(lon):
            pred_ts = full_data_stack[0, :, i, j]
            true_ts = full_data_stack[1, :, i, j]
            if np.all(true_ts == 0):
                correlation_coefficients[i, j] = 1.0
                continue
            corr = np.corrcoef(pred_ts, true_ts)[0, 1]
            correlation_coefficients[i, j] = corr

    # ===================== 合成预测真值对比视频 =====================
    video_save_path = os.path.join(SAVE_ROOT, "single_step_swh_compare_first_month.mp4")
    h, w, c = frame_images[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(video_save_path, fourcc, 8, (w, h))

    max_video_frames = min(pred_time, len(frame_images))
    for i in range(max_video_frames):
        video_writer.write(frame_images[i])

    video_writer.release()
    print(f"\n前1个月视频已保存：{video_save_path}")
    print(f"视频帧数：{max_video_frames}")

    # 保存全局空间指标NC文件
    metric_ds = xr.Dataset(
        {
            "rmse_field": (["latitude", "longitude"], rmse_figure),
            "relative_rmse_field": (["latitude", "longitude"], relative_rmse_figure),
            "correlation_coeff": (["latitude", "longitude"], correlation_coefficients),
            "bias_field": (["latitude", "longitude"], bias)
        },
        coords={
            "latitude": lat_coords,
            "longitude": lon_coords
        }
    )
    metric_ds.to_netcdf(os.path.join(SAVE_ROOT, "spatial_metrics.nc"))
    print(f"空间误差指标文件已保存 spatial_metrics.nc")

    # 保存完整时序预测与真值NC
    pred_arr = np.stack(pred_seq, axis=0)
    true_arr = np.stack(true_seq, axis=0)
    seq_ds = xr.Dataset(
        {
            "swh_pred": (["time", "latitude", "longitude"], pred_arr),
            "swh_true": (["time", "latitude", "longitude"], true_arr)
        },
        coords={
            "time": np.arange(pred_total_steps),
            "latitude": lat_coords,
            "longitude": lon_coords
        }
    )
    seq_ds.to_netcdf(os.path.join(SAVE_ROOT, "full_single_step_sequence.nc"))
    print(f"全年连续单步预测序列已保存 full_single_step_sequence.nc")

    return rmse_figure, relative_rmse_figure, correlation_coefficients, bias, pred_seq, true_seq

def run_batch_inference():
    # 1. 加载2025全年数据
    print("加载2025年推理原始数据...")
    infer_data_cache = load_year_folder_batch(ROOT_DATA, [2025], MASK_PATH)
    x_all, y_all = infer_data_cache[0]  # (T,2,H,W) / (T,1,H,W)
    x_all = x_all[:pred_time + SEQ_LEN]
    y_all = y_all[:pred_time + SEQ_LEN]
    total_time = x_all.shape[0]
    print(f"2025总时序长度: {total_time}")

    # 加载海陆掩膜
    mask_ds = xr.open_dataset(MASK_PATH)
    mask_2d = mask_ds["lsm"].values
    mask_2d = np.squeeze(mask_2d)
    lat_coords = mask_ds.latitude.values
    lon_coords = mask_ds.longitude.values
    lat, lon = mask_2d.shape
    print(f"网格尺寸 lat={lat}, lon={lon}")

    # 2. 加载模型
    model = TemporalSpatialSeparateUNet(history_frames=SEQ_LEN).to(device)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"模型加载完成 | 最优epoch:{ckpt['epoch']}, best_loss:{ckpt['best_loss']:.6f}")

    # 3. 执行全年无自回归滑动窗口单步推理
    print(f"\n开始连续单步预测，输入窗口长度{SEQ_LEN}h，全程使用真实风场不回灌预测浪高")
    rmse_fig, rrmse_fig, cc_fig, bias_fig, pred_list, true_list = sliding_window_single_step_infer(
        model, x_all, y_all, mask_2d, lat_coords, lon_coords
    )

    # 4. 打印全局统计信息
    all_mae = np.mean(np.abs(np.stack(pred_list, axis=0) - np.stack(true_list, axis=0)), axis=(1,2))
    print("\n===== 全局推理统计 =====")
    print(f"总有效预测时长：{len(pred_list)} 小时")
    print(f"全程平均MAE：{all_mae.mean():.3f} m")
    print(f"最大单小时MAE：{all_mae.max():.3f} m")
    print(f"最小单小时MAE：{all_mae.min():.3f} m")

if __name__ == "__main__":
    run_batch_inference()