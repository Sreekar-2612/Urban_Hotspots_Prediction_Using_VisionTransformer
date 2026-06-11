"""
model.py
========
Vision Transformer (TransUNet) Architecture for Urban Hot Spot Segmentation.

Architecture (CNN Stem + ViT Bottleneck + CNN Decoder)
------------------------------------------------------
This model combines the local feature-extraction power of a Convolutional Neural Network
with the global context-awareness of a Vision Transformer.

1. CNN Encoder Stem:
   Downsamples the 64x64 multi-channel input to an 8x8 feature map, extracting
   rich local textures and generating high-resolution skip connections.
   
2. Vision Transformer Bottleneck:
   The 8x8 feature map is flattened into 64 tokens. We apply Learned Positional
   Embeddings and process them through multiple Transformer blocks (Self-Attention).
   This allows the model to see the entire city patch globally.
   
3. CNN Decoder:
   The tokens are reshaped back to an 8x8 grid and progressively upsampled using
   Convolutional blocks. At each stage, the high-resolution skip connections from
   the encoder are concatenated to reconstruct pixel-perfect hotspot boundaries.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


# ─────────────────────────────────────────────
#  1. Convolutional Building Blocks
# ─────────────────────────────────────────────

class ConvBlock(nn.Module):
    """
    Double convolution block:
        Conv2d -> BatchNorm2d -> ReLU -> Conv2d -> BatchNorm2d -> ReLU
    """
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.block(x))


class UpBlock(nn.Module):
    """
    Decoder upsampling block:
        ConvTranspose2d -> BatchNorm2d -> ReLU -> Concat(skip) -> ConvBlock
    """
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2),
            nn.BatchNorm2d(in_ch // 2),
            nn.ReLU(inplace=True),
        )
        self.conv = ConvBlock(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial dimensions differ (handles non-power-of-2 inputs gracefully)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────
#  2. Vision Transformer Blocks
# ─────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    Standard Vision Transformer Block:
        LayerNorm -> Multi-Head Self Attention -> LayerNorm -> MLP
    """
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # batch_first=True means input shape is (Batch, SeqLen, EmbedDim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-Attention with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        return x


# ─────────────────────────────────────────────
#  3. Main TransUNet Model
# ─────────────────────────────────────────────

class VisionTransformerUNet(nn.Module):
    """
    TransUNet-style architecture tailored for 64x64 pixel-wise segmentation.
    """
    def __init__(
        self,
        in_channels:  int   = config.NUM_CHANNELS,
        base_filters: int   = config.MODEL_BASE_FILTERS,
        embed_dim:    int   = getattr(config, "EMBED_DIM", 128),
        num_heads:    int   = getattr(config, "NUM_HEADS", 4),
        num_layers:   int   = getattr(config, "NUM_LAYERS", 4),
        dropout_p:    float = getattr(config, "DROPOUT_RATE", 0.3),
        img_size:     int   = getattr(config, "PATCH_SIZE", 64)
    ) -> None:
        super().__init__()
        f = base_filters
        
        # ─── Encoder (CNN Stem) ─────────────────────────────────────────
        # Progressively downsamples 64x64 -> 32x32 -> 16x16 -> 8x8
        self.enc1 = ConvBlock(in_channels, f,     dropout_p=0.0)
        self.enc2 = ConvBlock(f,           f * 2, dropout_p=dropout_p)
        self.enc3 = ConvBlock(f * 2,       f * 4, dropout_p=dropout_p)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ─── Vision Transformer Bottleneck ──────────────────────────────
        # The 8x8 grid yields 64 tokens. We project f*4 channels to embed_dim.
        self.grid_size = img_size // 8
        self.num_tokens = self.grid_size * self.grid_size
        
        self.proj_in = nn.Conv2d(f * 4, embed_dim, kernel_size=1)
        
        # Learned Positional Embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout_p)
        
        # Transformer Blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout=dropout_p)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        
        self.proj_out = nn.Conv2d(embed_dim, f * 8, kernel_size=1)
        
        # ─── Decoder (CNN Upsampling) ───────────────────────────────────
        # Upsamples 8x8 -> 16x16 -> 32x32 -> 64x64, concatenating skip connections
        self.dec3 = UpBlock(f * 8, f * 4, f * 4)
        self.dec2 = UpBlock(f * 4, f * 2, f * 2)
        self.dec1 = UpBlock(f * 2, f,     f)

        # ─── Output Head ────────────────────────────────────────────────
        out_channels = 2 if getattr(config, "PINN_MODE", False) else 1
        self.out_conv = nn.Conv2d(f, out_channels, kernel_size=1)

        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        
        # 1. CNN Encoder (Extract local features and real skip connections)
        s1 = self.enc1(x)               # (B, f, 64, 64)
        s2 = self.enc2(self.pool(s1))   # (B, f*2, 32, 32)
        s3 = self.enc3(self.pool(s2))   # (B, f*4, 16, 16)
        
        # Base of bottleneck
        b_base = self.pool(s3)          # (B, f*4, 8, 8)
        
        # 2. Vision Transformer Bottleneck
        # Project to embed_dim
        v = self.proj_in(b_base)        # (B, embed_dim, 8, 8)
        
        # Flatten spatial dimensions: (B, embed_dim, 8, 8) -> (B, embed_dim, 64) -> (B, 64, embed_dim)
        v_flat = v.flatten(2).transpose(1, 2)
        
        # Add Positional Embeddings
        v_flat = v_flat + self.pos_embed
        v_flat = self.pos_drop(v_flat)
        
        # Apply Transformer Blocks
        for block in self.transformer_blocks:
            v_flat = block(v_flat)
        v_flat = self.norm(v_flat)
        
        # Reshape back to 2D grid: (B, 64, embed_dim) -> (B, embed_dim, 8, 8)
        v_2d = v_flat.transpose(1, 2).view(B, -1, self.grid_size, self.grid_size)
        
        # Project up to expected decoder channels
        b_trans = self.proj_out(v_2d)   # (B, f*8, 8, 8)

        # 3. CNN Decoder (Upsample and combine with skip connections)
        d = self.dec3(b_trans, s3)      # (B, f*4, 16, 16)
        d = self.dec2(d,       s2)      # (B, f*2, 32, 32)
        d = self.dec1(d,       s1)      # (B, f, 64, 64)

        return self.out_conv(d)         # (B, out_channels, 64, 64)

    def _init_weights(self) -> None:
        """Kaiming normal for conv layers, constant for BN, trunc_normal for embeddings."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    
        # Truncated normal for positional embeddings (standard ViT practice)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)


# ─────────────────────────────────────────────
#  4. Factory Helper
# ─────────────────────────────────────────────

def build_model(
    in_channels:  int   = config.NUM_CHANNELS,
    base_filters: int   = config.MODEL_BASE_FILTERS,
    dropout_p:    float = getattr(config, "DROPOUT_RATE", 0.3),
    device:       torch.device = config.DEVICE,
) -> nn.Module:
    """
    Instantiate the VisionTransformerUNet and move it to the target device.

    Parameters
    ----------
    in_channels  : number of input feature channels
    base_filters : first encoder stage filter count
    dropout_p    : Dropout2d rate
    device       : torch device

    Returns
    -------
    model : Neural network on the specified device
    """
    model = VisionTransformerUNet(
        in_channels=in_channels,
        base_filters=base_filters,
        embed_dim=getattr(config, "EMBED_DIM", 128),
        num_heads=getattr(config, "NUM_HEADS", 4),
        num_layers=getattr(config, "NUM_LAYERS", 4),
        dropout_p=dropout_p,
        img_size=config.PATCH_SIZE
    )

    model = model.to(device)

    # Calculate parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [model] VisionTransformerUNet Built  |  Params: {n_params:,}  |  Device: {device}")
    return model


if __name__ == "__main__":
    dev   = config.DEVICE
    model = build_model(device=dev)

    dummy = torch.randn(2, config.NUM_CHANNELS, config.PATCH_SIZE, config.PATCH_SIZE).to(dev)
    out   = model(dummy)
    print(f"  Input  : {tuple(dummy.shape)}")
    print(f"  Output : {tuple(out.shape)}")
    expected_channels = 2 if getattr(config, "PINN_MODE", False) else 1
    assert out.shape == (2, expected_channels, config.PATCH_SIZE, config.PATCH_SIZE), \
        "Output shape mismatch!"
    print("    Forward pass OK")
