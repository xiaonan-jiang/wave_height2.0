import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import timm

class TemporalSpatialSeparateUNet(nn.Module):
    def __init__(self, history_frames=120, temporal_out_dim=48):
        super().__init__()
        self.T = history_frames
        self.temp_dim = temporal_out_dim
        latent_dim = 64
        drop_rate = 0.2

        # 时序3D卷积 + 3D dropout
        self.temporal_encoder = nn.Sequential(
            nn.Conv3d(2, self.temp_dim, kernel_size=(3,1,1), padding=(1,0,0)),
            nn.GELU(),
            nn.Dropout3d(drop_rate),
            nn.Conv3d(self.temp_dim, self.temp_dim, kernel_size=(self.T,1,1)),
            nn.GELU(),
            nn.Dropout3d(drop_rate)
        )

        # 手动构建ConvNeXt主干
        self.convnext_backbone = timm.create_model(
            "convnext_base",
            pretrained=False,
            num_classes=0,
            in_chans=self.temp_dim,
            drop_path_rate=0.2,
        )

        # 核心修复：encoder=None，通过timm_encoder传入自定义主干
        self.unet = smp.Unet(
            encoder=None,                # 不使用内置编码器名称
            timm_encoder=self.convnext_backbone, # 传入自定义convnext
            encoder_weights=None,
            in_channels=self.temp_dim,
            classes=latent_dim,
            decoder_attention_type=None,
            decoder_upsample_mode="bilinear"
        )

        # 预测头增加2D dropout
        self.swh_head = nn.Sequential(
            nn.Dropout2d(0.25),
            nn.Conv2d(latent_dim, 1, 3, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        # x: [B, 2,, H, W]
        temp_feat = self.temporal_encoder(x)  # [B,48,1,H,W]
        spatial_in = temp_feat.squeeze(2)    # [B,48,H,W]
        space_feat = self.unet(spatial_in)
        pred = self.swh_head(space_feat).squeeze(1) # [B,H,W]
        return pred