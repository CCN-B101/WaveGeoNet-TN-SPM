import sys
import time
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from models.wavegeonet import WaveGeoNet, WaveGeoLoss


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WaveGeoNet(base_ch=32).to(device)
    criterion = WaveGeoLoss()

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Device: {device} | WaveGeoNet Params: {params_m:.2f} M")

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    x = torch.randn(4, 3, 448, 448, device=device)
    y = (torch.rand(4, 1, 448, 448, device=device) > 0.96).float()

    out = model(x)
    loss, logs = criterion(out, y)
    loss.backward()

    has_nan = any(torch.isnan(p.grad).any().item() for p in model.parameters() if p.grad is not None)
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[Train Step] Loss: {loss.item():.4f} | Grad NaN: {has_nan} | Peak VRAM (BS=4): {peak_mem_mb:.1f} MB")
    print(f"[Sub Losses] {logs}")
    print(f"[Output Shapes] seg={tuple(out['seg_logits'].shape)}, dist={tuple(out['dist_pred'].shape)}, inr={tuple(out['inr_logits'].shape)}")

    model.eval()
    x1 = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        for _ in range(20):
            _ = model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            _ = model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000 / 50.0
    print(f"[Inference BS=1] Latency: {latency_ms:.2f} ms | FPS: {1000.0 / latency_ms:.2f}")


if __name__ == "__main__":
    main()
