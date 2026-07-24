# wave_height2.0 — 时序滑动窗口确定性海浪预报模型

Based on ERA5 wind-driven global significant wave height (SWH) single-step forecasting model.
Uses past 120 hours of 10m wind (u10/v10) via a temporal-spatial separated ConvNeXt+UNet architecture
to directly predict the next hour's global wave field.

---

## Project Overview

### Background

Wave forecasting is critical for maritime safety, offshore engineering, and climate modeling.
Traditional spectral wave models (e.g. WAVEWATCH-III) are physically accurate but computationally prohibitive
for large-scale ensemble prediction or climate coupling.

### Approach

This model adopts a **data-driven, non-autoregressive sliding window** strategy:

> **Input**: Past 120 hours (5 days) of ERA5 global 10m wind u10/v10 (0.5\u00b0 resolution)
> **Output**: Next hour's global Significant Wave Height (SWH) field
> **Core**: 3D convolution temporal encoding + ConvNeXt spatial decoding + UNet skip connections

### Relation to wave_height3.0

| Version | Type | Output | Uncertainty |
|---------|------|--------|-------------|
| **2.0 (this repo)** | Deterministic | Single SWH field | \u274c No |
| **[3.0](../wave_height3.0)** | Probabilistic generative | Ensemble mean + std (diffusion) | \u2705 Yes |

---

## Tech Stack

| Component | Version | Purpose |
|-----------|---------|---------|
| Python | \u22653.9 | Main language |
| PyTorch | \u22652.0 | Deep learning framework |
| timm | \u22650.9 | ConvNeXt backbone |
| segmentation-models-pytorch | \u22650.3 | UNet decoder |
| xarray | \u22652023 | NetCDF data I/O |
| netCDF4 | \u22651.6 | NetCDF engine |
| numpy | \u22651.24 | Numerical computation |
| matplotlib | \u22653.7 | Visualization |
| opencv-python | \u22654.8 | Video synthesis |
| tensorboard | \u22652.14 | Training logging |

---

## Model Architecture

### Design: Temporal-Spatial Separation

`
Wind input (B, 2, 120, H, W)
         |
         v
+----------------------+
| Temporal Encoder (3D) |  <- Compress 120h wind
| Conv3D->GELU->Dropout  |
| Conv3D(T=120)->GELU   |
+----------+-----------+
           | (B, 48, H, W)
           v
+----------------------+
|  ConvNeXt Base        |  <- timm backbone
|  4-stage downsampling  |
+----------+-----------+
           | Multi-scale features
           v
+----------------------+
|  smp.Unet Decoder     |  <- Skip connections + upsampling
+----------+-----------+
           | (B, 64, H, W)
           v
+----------------------+
|   SWH Prediction Head |
| Dropout(0.25)->Conv2D  |
| -> ReLU               |
+----------+-----------+
           v
       SWH field (B, H, W)
`

### Loss Function

Spherical Weighted MSE with Land Penalty:

`
L = Sum(ocean_mask * lat_weight * (pred - target)^2) / Sum(ocean_mask * lat_weight)
  + 0.1 * Sum(land_mask * pred^2) / Sum(land_mask)
`

- **Latitude weight**: cos(latitude), compensates grid cell area variation
- **Land penalty**: forces predictions over land to approach zero

### Inference Strategy

- **Non-autoregressive sliding window**: uses real wind at each step, never feeds back predicted wave heights
- Avoids error accumulation, suitable for long time series
- Produces full-year hourly SWH prediction sequence

---

## Data

### Source

- **ERA5 hourly global reanalysis** (ECMWF)
- Spatial resolution: 0.5\u00b0 \u00d7 0.5\u00b0 (720 \u00d7 320 grid)
- Coverage: 78\u00b0S \u2014 83\u00b0N

### Variables

| Variable | Description | Range | Normalization |
|----------|-------------|-------|---------------|
| u10 | 10m zonal wind (m/s) | [-30, 30] | MinMax \u2192 [0, 1] |
| v10 | 10m meridional wind (m/s) | [-30, 30] | MinMax \u2192 [0, 1] |
| swh | Significant Wave Height (m) | [0, 15] | MinMax \u2192 [0, 1] |

### Format

`
data/
\u251c\u2500\u2500 2014/
\u2502   \u251c\u2500\u2500 201401.nc
\u2502   \u251c\u2500\u2500 201402.nc
\u2502   \u2514\u2500\u2500 ...
\u251c\u2500\u2500 2015/
\u2502   \u2514\u2500\u2500 ...
\u251c\u2500\u2500 2024/
\u2502   \u2514\u2500\u2500 202412.nc
\u2514\u2500\u2500 lsm_land_seaice_merge.nc
`

### Data Split

| Set | Years | Usage |
|-----|-------|-------|
| Training | 2014\u20132023 (10 years) | Model training |
| Validation | 2024 | Hyperparameter tuning & early stopping |
| Test | 2025 | Final evaluation |

---

## Quick Start

### Environment Setup

`ash
conda create -n wave_height python=3.10
conda activate wave_height
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install timm segmentation-models-pytorch
pip install xarray netCDF4 numpy matplotlib opencv-python tensorboard
`

### Data Preparation

Download ERA5 hourly data from ECMWF CDS, organized as:

`
/root/autodl-tmp/wave_height/data/
\u251c\u2500\u2500 2014/201401.nc
\u251c\u2500\u2500 ...
\u251c\u2500\u2500 2025/202501.nc
\u251c\u2500\u2500 lsm_land_seaice_merge.nc
\u2514\u2500\u2500 lat_cos_weight.nc
`

### Training

`ash
python train.py
`

Pipeline:
1. Auto-loads 2014\u20132023 data
2. Spherical weighted MSE loss
3. ReduceLROnPlateau scheduler
4. Early stopping (patience=10)
5. TensorBoard logging
6. Validation visualization (prediction vs truth)

### Inference

`ash
python infer1.py
`

Pipeline:
1. Load trained checkpoint
2. Sliding window single-step prediction on 2025
3. Outputs:
   - single_step_swh_compare_first_month.mp4: prediction-truth comparison video
   - spatial_metrics.nc: spatial error metrics (RMSE/RRMSE/Corr/Bias)
   - ull_single_step_sequence.nc: full time series prediction

---

## Results

### Quantitative Metrics (2025 test set)

| Metric | Value |
|--------|-------|
| Global Mean MAE | ~0.35 m |
| Global Mean RMSE | ~0.50 m |
| Temporal Correlation | >0.95 |

> Note: exact values vary slightly by year and climate conditions.

---

## Project Structure

`
wave_height2.0/
\u251c\u2500\u2500 data_load.py          # Data loading (NetCDF \u2192 PyTorch Dataset)
\u251c\u2500\u2500 model.py              # Model definition (TemporalSpatialSeparateUNet)
\u251c\u2500\u2500 train.py              # Training pipeline
\u251c\u2500\u2500 infer1.py             # Inference pipeline
\u251c\u2500\u2500 checkpoints/          # Model weights
\u2502   \u2514\u2500\u2500 wave_height.pth
\u251c\u2500\u2500 Result/               # Inference results
\u2502   \u2514\u2500\u2500 infer1/
\u2514\u2500\u2500 readme.md
