# 完整的评估函数 
# PSNR / SSIM / LPIPS

DATASET = "tiny_nerf_data.npz"
WEIGHT = "tiny_nerf_weights.pt"

import numpy as np
import torch
import torch.nn.functional as F
import lpips
from train_tiny_nerf import NUM_TRAIN, make_models, render_image

def psnr(pred, target):
    mse = F.mse_loss(pred, target)
    return (-10 * torch.log10(mse.clamp_min(1e-12))).item()

def _gaussian_window(size, sigma, device, dtype):
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return g[:, None] * g[None, :]

def ssim(pred, target, window_size=11, sigma=1.5, k1=0.01, k2=0.03, data_range=1.0):
    x = pred.permute(2, 0, 1)[:, None].to(torch.float64)
    y = target.permute(2, 0, 1)[:, None].to(torch.float64)
    window = _gaussian_window(window_size, sigma, x.device, x.dtype)[None, None]

    def blur(img):
        return F.conv2d(img, window)

    mu_x, mu_y = blur(x), blur(y)
    sigma_xx = blur(x * x) - mu_x ** 2
    sigma_yy = blur(y * y) - mu_y ** 2
    sigma_xy = blur(x * y) - mu_x * mu_y

    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_xx + sigma_yy + c2)
    )
    return ssim_map.mean().item()

class LPIPS:
    def __init__(self, net="vgg", device="cpu"):
        self.net = net
        self.device = device
        self.model = lpips.LPIPS(net=self.net, verbose=False).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, pred, target):
        x = pred.permute(2, 0, 1)[None].to(self.device).clamp(0, 1) * 2 - 1
        y = target.permute(2, 0, 1)[None].to(self.device) * 2 - 1
        return self.model(x, y).item()

@torch.no_grad()
def evaluate(coarse, fine, images, poses, focal, background, view_ids):
    _, height, width, _ = images.shape
    lpips_fn = LPIPS(net="vgg", device=background.device)
    names = ("coarse", "fine")
    scores = {n: {"PSNR": [], "SSIM": [], "LPIPS": []} for n in names}
    renders = {}

    print(f"{'view':>6} | {'':6} | {'PSNR↑':>7} | {'SSIM↑':>6} | {'LPIPS↓':>6}")
    for i in view_ids:
        preds = dict(zip(names, render_image(poses[i], height, width, focal,
                                             coarse, fine, background)))
        renders[i] = preds
        for n in names:
            pred = preds[n].clamp(0, 1)
            p, s, l = psnr(pred, images[i]), ssim(pred, images[i]), lpips_fn(pred, images[i])
            scores[n]["PSNR"].append(p)
            scores[n]["SSIM"].append(s)
            if l is not None:
                scores[n]["LPIPS"].append(l)
            l_str = f"{l:6.4f}" if l is not None else "   n/a"
            print(f"{i:6d} | {n:6} | {p:7.2f} | {s:6.4f} | {l_str}")

    means = {n: {k: (sum(v) / len(v) if v else None) for k, v in scores[n].items()}
             for n in names}
    print(f"mean over {len(view_ids)} held-out view")
    for n in names:
        m = means[n]
        l_str = f"{m['LPIPS']:.4f}" if m["LPIPS"] is not None else "n/a"
        print(f"  {n:6} | PSNR {m['PSNR']:.2f} dB | SSIM {m['SSIM']:.4f} | LPIPS {l_str}")
    return means, renders

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(DATASET) as data:
        images = torch.as_tensor(data["images"], dtype=torch.float32, device=device)
        poses = torch.as_tensor(data["poses"], dtype=torch.float32, device=device)
        focal = float(data["focal"].item())
    background = images[:NUM_TRAIN, 0, 0].median(dim=0).values

    coarse, fine = make_models(device)
    state = torch.load(WEIGHT, map_location=device)
    coarse.load_state_dict(state["coarse"])
    fine.load_state_dict(state["fine"])
    coarse.eval()
    fine.eval()

    evaluate(coarse, fine, images, poses, focal, background,
             range(NUM_TRAIN, len(images)))

if __name__ == "__main__":
    main()
