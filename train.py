import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import xarray as xr
import numpy as np
from data_load import load_single_nc_slice, WaveDataset, load_year_folder_batch
from torch.utils.data import Dataset, DataLoader
from model import TemporalSpatialSeparateUNet
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import time
import shutil
import random

os.system("rm -rf /root/tf-logs/ && mkdir -p /root/tf-logs/")

# ===================== 超参数配置区 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#权重路径
WEIGHT_NC_PATH = r"/root/autodl-tmp/wave_height/lat_cos_weight.nc"


# ===================== 可视化绘图函数 =================
def matplotlib_imshow(img, one_channel=True, vmin=0, vmax=0.4):
    """
    img: tensor [H,W] / [C,H,W] 归一化0~1浪高
    one_channel: 单通道海浪场固定True
    """
    if one_channel:
        # 单通道：[H,W]
        npimg = img.detach().cpu().numpy()
        plt.imshow(npimg, cmap="turbo", vmin=vmin, vmax=vmax)
        plt.colorbar()
    else:
        # 多通道风场可视化
        npimg = img.detach().cpu().numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
    return plt.gcf()

# =======================================================

lat_ds = xr.open_dataset(r"/root/autodl-tmp/wave_height/lat_cos_weight.nc")
lat_weight_np = lat_ds["lat_weight"].values  # 2D numpy (H,W)


# 海陆掩膜同样提前加载到GPU
mask = xr.open_dataset(r"/root/autodl-tmp/wave_height/lsm_land_seaice_merge.nc")
land_mask_np = mask["lsm"].values  #给损失函数用的
land_mask = torch.from_numpy(mask["lsm"].values).float().to(device)#给画图用的

#定义球面加权损失函数
class SphericalWeightedMSELoss(nn.Module):
    def __init__(self,land_mask_np, lat_weight_np, device):
        super().__init__()
        # 提前转为张量，扩展维度 [1,1,H,W] 适配batch、通道
        self.register_buffer("land_mask_np", torch.from_numpy(land_mask_np).float().unsqueeze(0).unsqueeze(0).to(device))
        self.register_buffer("lat_weight_np", torch.from_numpy(lat_weight_np).float().unsqueeze(0).unsqueeze(0).to(device))

    def forward(self, pred, target):
        # ocean_mask=1代表海洋，陆地=0
        ocean_mask = 1.0 - self.land_mask_np
        total_weight = ocean_mask * self.lat_weight_np
        
        pixel_mse = torch.square(pred - target)
        weighted_error = pixel_mse * total_weight

        # 只统计海洋有效像素，避免除以0
        valid_pixel_sum = total_weight.sum() + 1e-8
        loss = weighted_error.sum() / valid_pixel_sum
        
        # 陆地惩罚，强制陆地预测值接近0
        land_penalty = torch.sum(torch.square(pred * self.land_mask_np)) / (self.land_mask_np.sum() + 1e-8)
        total_loss = loss + 0.1 * land_penalty
        
        return total_loss
    
criterion = SphericalWeightedMSELoss(land_mask_np, lat_weight_np, device)

#定义球面加权损失函数
# def spherical_weighted_mse(pred, target):
#     pixel_mse = torch.square(pred - target)
#     ocean_mask = 1.0 - land_mask
#     # 球面权重 + 陆地屏蔽
#     total_weight = ocean_mask * lat_weight
#     weighted_error = pixel_mse * total_weight
#     valid_num = total_weight.sum() + 1e-8
#     loss = weighted_error.sum() / valid_num
#     return loss

# criterion = spherical_weighted_mse

# ===================== 训练/验证函数 =====================
def train_one_epoch(model, loader, optimizer, writer, epoch):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Train Epoch {epoch}", leave=False)
    for batch_x, batch_y in pbar:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        pred = model(batch_x)
        loss = criterion(pred, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_loss = loss.item()
        total_loss += loss.item() * batch_x.size(0)
        pbar.set_postfix({"batch_loss": f"{batch_loss:.6f}"})
    avg_loss = total_loss / len(loader.dataset)
    writer.add_scalar("Loss/Train_Loss", avg_loss, epoch)
    # 写入权重直方图，每10轮一次减少日志量
    # if epoch % 10 == 0:
    #     for name, param in model.named_parameters():
    #         writer.add_histogram(f"Model_Weight/{name}", param, epoch)
    return avg_loss

def val_one_epoch(model, loader, writer, epoch, land_mask_np, device):
    model.eval()
    vis_count = 0
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Val Epoch {epoch}", leave=False)
    mask_tensor = torch.from_numpy(land_mask_np).float().unsqueeze(0).unsqueeze(0).to(device)
    ocean_mask_tensor = 1.0 - mask_tensor
    # 随机生成10个不重复batch序号
    total_batches = len(loader)
    draw_batch_list = random.sample(range(total_batches), min(10, total_batches))
    current_batch = 0
    with torch.no_grad():
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            batch_loss = loss.item()
            total_loss += loss.item() * batch_x.size(0)
            pbar.set_postfix({"batch_loss": f"{batch_loss:.6f}"})
            
            if current_batch in draw_batch_list:
                pred_single = pred[0:1]
                target_single = batch_y[0:1]
                pred_masked = pred_single * ocean_mask_tensor
                target_masked = target_single * ocean_mask_tensor
                pred_2d = pred_masked.squeeze().detach().cpu()
                target_2d = target_masked.squeeze().detach().cpu()
                err_single = torch.abs(pred_2d - target_2d)

                fig_pred = matplotlib_imshow(pred_2d, one_channel=True, vmin=0, vmax=0.4)
                writer.add_figure(f"Val/Pred_SWH_rand{vis_count}", fig_pred, global_step=epoch)
                plt.close(fig_pred)

                fig_target = matplotlib_imshow(target_2d, one_channel=True, vmin=0, vmax=0.4)
                writer.add_figure(f"Val/True_SWH_rand{vis_count}", fig_target, global_step=epoch)
                plt.close(fig_target)

                fig_err = matplotlib_imshow(err_single, one_channel=True, vmin=0, vmax=0.4)
                writer.add_figure(f"Val/Abs_Error_rand{vis_count}", fig_err, global_step=epoch)
                plt.close(fig_err)

                wind_u_mean = batch_x[0, 0, :, :, :].mean(dim=0)
                wind_np = wind_u_mean.detach().cpu().numpy()
                vmin_w = float(np.percentile(wind_np, 2))
                vmax_w = float(np.percentile(wind_np, 98))
                fig_wind = matplotlib_imshow(wind_u_mean, vmin=vmin_w, vmax=vmax_w)
                writer.add_figure(f"Val/Wind_U_Mean_rand{vis_count}", fig_wind, global_step=epoch)
                plt.close(fig_wind)
                vis_count += 1
            
            current_batch += 1

    avg_loss = total_loss / len(loader.dataset)
    writer.add_scalar("Loss/Val_Loss", avg_loss, epoch)
    return avg_loss


# ===================== 完整训练主函数 =====================
# loss_step = 0 批次损失
def run_train(model, train_loader, val_loader, epochs=100,lr=1e-4, save_path="./best_wave.pth"):
    log_dir = "/root/tf-logs/"
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    
    writer = SummaryWriter(log_dir=log_dir)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    best_loss = float("inf")
    early_stop_patience = 10
    stop_count = 0
    epoch_pbar = tqdm(range(1, epochs+1), desc="Total Training Progress")

    for epoch in epoch_pbar:
        # loss_step += 1
        start_time = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, writer, epoch)
        val_loss = val_one_epoch(model, val_loader, writer, epoch, land_mask_np, device)
        # train_batch_loss = train_loss.item()
        # val_batch_loss = train_loss.item()
        scheduler.step(val_loss)
        cost_time = time.time() - start_time

        lr_now = optimizer.param_groups[0]["lr"]

        writer.add_scalar("LR/Learning_Rate", lr_now, epoch)
        print(f"Epoch {epoch:3d} | TrainLoss:{train_loss:.6f} | ValLoss:{val_loss:.6f} | LR:{lr_now:.6f}")
        
         # 更新总进度条右侧信息
        epoch_pbar.set_postfix({
            "TrainLoss": f"{train_loss:.6f}",
            "ValLoss": f"{val_loss:.6f}",
            "LR": f"{lr_now:.6f}",
            "EpochTime(s)": f"{cost_time:.1f}"
        })
        
        # 保存最优模型
        if val_loss < best_loss:
            best_loss = val_loss
            stop_count = 0
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": optimizer.state_dict(),
                "best_loss": best_loss
            }, save_path)
            print(f"✅ 保存最优模型，最优val loss={best_loss:.6f}")
        else:
            stop_count += 1
            if stop_count >= early_stop_patience:
                print(f"早停触发，连续{early_stop_patience}轮无提升，训练结束")
                break
    print(f"训练全部完成，最优验证损失：{best_loss:.6f}")
    writer.close() # 关闭日志写入

# ===================== 主入口运行 =====================
if __name__ == "__main__":
    # 1. 数据路径
    ROOT_DATA = r"/root/autodl-tmp/wave_height/data"
    mask_path = r"/root/autodl-tmp/wave_height/lsm_land_seaice_merge.nc"
    
    # 划分规则
    train_years = list(range(2014, 2024))   # 2014~2023 训练集
    val_years = [2024]                      # 2024 验证集
    infer_years = [2025]                    # 2025 纯推理数据，不参与训练
    
    print("===== 加载训练集 2014-2023 =====")
    train_data = load_year_folder_batch(ROOT_DATA, train_years, mask_path)
    print("===== 加载验证集 2024 =====")
    val_data = load_year_folder_batch(ROOT_DATA, val_years, mask_path)
    print("===== 加载推理备用集 2025（训练不使用） =====")
    infer_full_data = load_year_folder_batch(ROOT_DATA, infer_years, mask_path)
    
    # 2. 构建DataLoader
    train_ds = WaveDataset(train_data, seq_len=120)
    val_ds = WaveDataset(val_data, seq_len=120)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=2, pin_memory=True, drop_last=True,  persistent_workers=True)


    # 3. 模型初始化
    model = TemporalSpatialSeparateUNet(history_frames=120).to(device)

    # 4. 启动训练
    run_train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=100,
        lr=1e-4,
        save_path=r"/root/autodl-tmp/wave_height_2.0/checkpoints/wave_height.pth"
    )