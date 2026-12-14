import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class HaarDWT2D(nn.Module):
    def forward(self, x):
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh


class WT_HLFD_Inject(nn.Module):
    """创新点1: 语义引导的无损小波高频抗噪注入（补偿现代底座 4x4 Patchify 的高频细缝丢失）"""
    def __init__(self, prev_ch, sem_ch):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.freq_gate = nn.Sequential(
            nn.Conv2d(sem_ch, prev_ch * 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(prev_ch * 3),
            nn.Sigmoid(),
        )
        self.high_proj = nn.Sequential(
            nn.Conv2d(prev_ch * 3, sem_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(sem_ch),
            nn.GELU(),
            nn.Conv2d(sem_ch, sem_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(sem_ch),
        )
        nn.init.constant_(self.high_proj[-1].weight, 0.1)

    def forward(self, prev_feat, sem_feat):
        _, lh, hl, hh = self.dwt(prev_feat)
        high = torch.cat([lh, hl, hh], dim=1)
        if high.shape[2:] != sem_feat.shape[2:]:
            high = F.interpolate(high, size=sem_feat.shape[2:], mode="bilinear", align_corners=False)
        high_clean = high * self.freq_gate(sem_feat)
        return sem_feat + self.high_proj(high_clean)


class CG_DMA_Block(nn.Module):
    """创新点2: 曲率引导动态流形聚合（切向保连通 + 法向跨缝反差）"""
    def __init__(self, ch, radius=2):
        super().__init__()
        self.radius = radius
        mid = max(ch // 4, 32)
        self.geo_pred = nn.Sequential(
            nn.Conv2d(ch, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, 3, kernel_size=1),
        )
        self.tan_fuse = nn.Conv2d(ch * (2 * radius + 1), ch, kernel_size=1, bias=False)
        self.norm_fuse = nn.Conv2d(ch * 2, ch, kernel_size=1, bias=False)
        self.out_proj = nn.Sequential(
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        nn.init.constant_(self.out_proj[-1].weight, 0.1)

    def forward(self, x):
        B, C, H, W = x.shape
        geo = self.geo_pred(x)
        theta = math.pi * torch.tanh(geo[:, 0:1])
        curv_x = 0.5 * torch.tanh(geo[:, 1:2])
        curv_y = 0.5 * torch.tanh(geo[:, 2:3])

        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        yy, xx = torch.meshgrid(
            torch.arange(H, device=x.device, dtype=x.dtype),
            torch.arange(W, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        xx = xx.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)
        yy = yy.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)

        tan_feats = []
        for t in range(-self.radius, self.radius + 1):
            if t == 0:
                tan_feats.append(x)
                continue
            px = xx + t * cos_t + (t ** 2) * curv_x
            py = yy + t * sin_t + (t ** 2) * curv_y
            gx = 2.0 * px / max(W - 1, 1) - 1.0
            gy = 2.0 * py / max(H - 1, 1) - 1.0
            grid = torch.stack([gx.squeeze(1), gy.squeeze(1)], dim=-1)
            tan_feats.append(F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True))

        f_tan = self.tan_fuse(torch.cat(tan_feats, dim=1))

        norm_feats = []
        for s in (-1.0, 1.0):
            nx = xx + s * (-sin_t)
            ny = yy + s * cos_t
            gx = 2.0 * nx / max(W - 1, 1) - 1.0
            gy = 2.0 * ny / max(H - 1, 1) - 1.0
            grid = torch.stack([gx.squeeze(1), gy.squeeze(1)], dim=-1)
            norm_feats.append(F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True))

        f_contrast = torch.abs(x - 0.5 * (norm_feats[0] + norm_feats[1]))
        f_out = self.norm_fuse(torch.cat([f_tan, f_contrast], dim=1))
        return x + self.out_proj(f_out)


class BoundaryINRHead(nn.Module):
    """创新点3: 边界局部隐式残差精修头（80%边界聚焦 + 零初始化残差修正）"""
    def __init__(self, in_ch, hidden_ch=64, num_train_points=2048, num_eval_points=4096):
        super().__init__()
        self.num_train_points = num_train_points
        self.num_eval_points = num_eval_points
        self.mlp = nn.Sequential(
            nn.Conv1d(in_ch + 3, hidden_ch, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden_ch, 1, kernel_size=1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def sample_uncertain_coords(self, seg_logits):
        B, _, H, W = seg_logits.shape
        prob = torch.sigmoid(seg_logits).detach()
        uncertainty = -torch.abs(prob - 0.5).view(B, -1)

        k_unc = int(self.num_train_points * 0.8)
        k_rnd = self.num_train_points - k_unc
        _, idx_unc = torch.topk(uncertainty, k=k_unc, dim=1)
        idx_rnd = torch.randint(0, H * W, (B, k_rnd), device=seg_logits.device)
        idx = torch.cat([idx_unc, idx_rnd], dim=1)

        ys = (idx // W).float()
        xs = (idx % W).float()
        dx = torch.rand_like(xs) - 0.5
        dy = torch.rand_like(ys) - 0.5

        gx = 2.0 * (xs + dx).clamp(0, W - 1) / max(W - 1, 1) - 1.0
        gy = 2.0 * (ys + dy).clamp(0, H - 1) / max(H - 1, 1) - 1.0
        coords = torch.stack([gx, gy], dim=-1)
        offsets = torch.stack([dx, dy], dim=1)
        return coords, offsets

    def refine_seg_logits(self, feat, seg_logits):
        B, _, H, W = seg_logits.shape
        k = min(self.num_eval_points, H * W)
        prob = torch.sigmoid(seg_logits)
        uncertainty = -torch.abs(prob - 0.5).view(B, -1)
        _, idx_unc = torch.topk(uncertainty, k=k, dim=1)

        ys = (idx_unc // W).float()
        xs = (idx_unc % W).float()
        gx = 2.0 * xs / max(W - 1, 1) - 1.0
        gy = 2.0 * ys / max(H - 1, 1) - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
        offsets = torch.zeros((B, 2, k), device=seg_logits.device, dtype=feat.dtype)

        sampled_feat = F.grid_sample(feat, grid, mode="bilinear", align_corners=True).squeeze(-1)
        sampled_prob = F.grid_sample(prob, grid, mode="bilinear", align_corners=True).squeeze(-1)
        inp = torch.cat([sampled_feat, sampled_prob, offsets], dim=1)
        delta = self.mlp(inp)

        flat = seg_logits.view(B, 1, -1).clone()
        idx_exp = idx_unc.unsqueeze(1)
        orig_pts = torch.gather(flat, 2, idx_exp)
        flat.scatter_(2, idx_exp, orig_pts + delta.to(flat.dtype))
        return flat.view(B, 1, H, W)

    def forward(self, feat, seg_logits):
        coords, offsets = self.sample_uncertain_coords(seg_logits)
        grid = coords.unsqueeze(2)
        sampled_feat = F.grid_sample(feat, grid, mode="bilinear", align_corners=True).squeeze(-1)
        sampled_logits = F.grid_sample(seg_logits.detach(), grid, mode="bilinear", align_corners=True).squeeze(-1)
        sampled_prob = torch.sigmoid(sampled_logits)
        inp = torch.cat([sampled_feat, sampled_prob, offsets], dim=1)
        delta = self.mlp(inp)
        return sampled_logits + delta, coords


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, drop=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        ]
        if drop > 0:
            layers.append(nn.Dropout2d(drop))
        layers.extend([
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class WaveGeoNet(nn.Module):
    """WaveGeoNet v3: ConvNeXt-Small + Full-Res WT-HLFD + CG-DMA + Boundary INR (Clean Pure-Seg)"""
    def __init__(self, base_ch=32, pretrained=True, use_wt=True, use_dma=True, use_inr=True):
        super().__init__()
        self.use_wt = use_wt
        self.use_dma = use_dma
        self.use_inr = use_inr
        weights = models.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.convnext_small(weights=weights)

        # 现代强语义主干 (1/4: 96, 1/8: 192, 1/16: 384, 1/32: 768)
        self.enc2 = nn.Sequential(backbone.features[0], backbone.features[1])
        self.enc3 = nn.Sequential(backbone.features[2], backbone.features[3])
        self.enc4 = nn.Sequential(backbone.features[4], backbone.features[5])
        self.enc5 = nn.Sequential(backbone.features[6], backbone.features[7])

        # 全分辨率发丝细缝保留流 (1/1 -> 1/2 Haar 无损小波分解)
        self.stem0 = nn.Sequential(
            nn.Conv2d(3, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
        )
        self.dwt0 = HaarDWT2D()
        self.stem1 = nn.Sequential(
            nn.Conv2d(base_ch * 4, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

        # 创新点1: 多尺度语义引导无损小波高频注入
        self.wt2 = WT_HLFD_Inject(64, 96) if use_wt else None
        self.wt3 = WT_HLFD_Inject(96, 192) if use_wt else None
        self.wt4 = WT_HLFD_Inject(192, 384) if use_wt else None

        # 顶层通道压缩 + 创新点2: 曲率动态流形聚合
        self.bottleneck = nn.Sequential(
            nn.Conv2d(768, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        self.dma3 = CG_DMA_Block(192, radius=2) if use_dma else nn.Identity()
        self.dma4 = CG_DMA_Block(384, radius=2) if use_dma else nn.Identity()
        self.dma5 = CG_DMA_Block(256, radius=2) if use_dma else nn.Identity()

        # 渐进解码器 + 深监督
        self.dec4 = DecoderBlock(256, 384, 256, drop=0.1)
        self.dec3 = DecoderBlock(256, 192, 128, drop=0.1)
        self.dec2 = DecoderBlock(128, 96, 64, drop=0.05)
        self.dec1 = DecoderBlock(64, 64, 48, drop=0.0)
        self.dec0 = DecoderBlock(48, base_ch, base_ch, drop=0.0)

        self.aux3 = nn.Conv2d(128, 1, kernel_size=1)
        self.aux2 = nn.Conv2d(64, 1, kernel_size=1)
        self.aux1 = nn.Conv2d(48, 1, kernel_size=1)

        # 主分割头 + 创新点3: 边界隐式精修头
        self.head_seg = nn.Conv2d(base_ch, 1, kernel_size=1)
        self.head_inr = BoundaryINRHead(base_ch, hidden_ch=64) if use_inr else None

    def backbone_parameters(self):
        for m in (self.enc2, self.enc3, self.enc4, self.enc5):
            yield from m.parameters()

    def head_parameters(self):
        backbone_ids = {id(p) for p in self.backbone_parameters()}
        for p in self.parameters():
            if id(p) not in backbone_ids:
                yield p

    def forward(self, x):
        # 高频小波前端
        s0 = self.stem0(x)
        ll, lh, hl, hh = self.dwt0(s0)
        s1 = self.stem1(torch.cat([ll, lh, hl, hh], dim=1))

        # 强语义主干 + 无损小波高频补偿 + 曲率流形聚合
        e2 = self.enc2(x)
        s2 = self.wt2(s1, e2) if self.use_wt else e2
        e3 = self.enc3(s2)
        s3 = self.dma3(self.wt3(s2, e3) if self.use_wt else e3)
        e4 = self.enc4(s3)
        s4 = self.dma4(self.wt4(s3, e4) if self.use_wt else e4)
        s5 = self.dma5(self.bottleneck(self.enc5(s4)))

        d4 = self.dec4(s5, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)

        seg_logits = self.head_seg(d0)

        if self.training:
            ret = {
                "seg_logits": seg_logits,
                "aux_logits": [self.aux1(d1), self.aux2(d2), self.aux3(d3)],
            }
            if self.use_inr:
                inr_logits, inr_coords = self.head_inr(d0, seg_logits)
                ret["inr_logits"] = inr_logits
                ret["inr_coords"] = inr_coords
            return ret
        else:
            refined_logits = self.head_inr.refine_seg_logits(d0, seg_logits) if self.use_inr else seg_logits
            return {
                "seg_logits": seg_logits,
                "refined_logits": refined_logits,
            }
