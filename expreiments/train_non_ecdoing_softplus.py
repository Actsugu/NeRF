# 不使用位置编码实验的训练脚本
# softplus
# 使用作者提供的示例数据 tinynerf（缩放后的乐高合成数据）
# http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/tiny_nerf_data.npz 

import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

from nerfmlp_non_encoding_softplus import NeRFMLP

# 场景参数
# 沿射线采样的起止深度
NEAR = 2.0
FAR = 6.0
# 位置编码缩放尺度
ZOOM = 4.0 # 位置编码前把坐标缩放到约 [-1, 1]

# 采样数 
N_COARSE = 64
N_FINE = 128

# 训练参数
STEPS = 40000
SAVE_STEPS = 10000 # 每 10000 步保存一次权重
RAYS = 2048 # 训练时每一步随机抽取的射线数，相当于 batchsize
LR = 5e-4
LR_FINAL = 5e-5
ADAM_EPS = 1e-7
SEED = 0
LOG_EVERY = 2000 # 每 2000 步记录一次日志
CHUNK = 2048  # 推理时每次送入的光线数
NUM_TRAIN = 100 # TinyNeRF 数据集共 106 张图片，前 100 张训练，其余用于测试

# 把像素坐标转换成世界坐标系下的一条光线（原点 + 方向）
# 坐标系按照 OpenGL 的约定
# 像素坐标系原点位于图像左上方，U 向右，V 向下
# 相机坐标系：相机看向 -Z，X 向右，Y向上
def pixel_rays(u, v, pose, height, width, focal):
    camera_dirs = torch.stack((
        (u - width * 0.5) / focal,
        -(v - height * 0.5) / focal,
        -torch.ones_like(u),
    ), dim=-1)
    world_dirs = camera_dirs @ pose[:3, :3].T
    origins = pose[:3, 3].expand_as(world_dirs)
    return origins, world_dirs

# 分层采样
def stratified_samples(n_rays, samples, training, device, near=NEAR, far=FAR):
    dt = (far - near) / samples
    edges = near + dt * torch.arange(samples + 1, device=device, dtype=torch.float32)
    if training:
        offset = torch.rand(n_rays, samples, device=device)
    else:
        offset = torch.full((n_rays, samples), 0.5, device=device)
    t = edges[:-1] + offset * dt
    return t, edges.expand(n_rays, samples + 1)

# 逆变换采样：把 coarse 权重当成分段常数 PDF，从中采 n_fine 个新位置
def sample_pdf(bins, weights, n_fine, deterministic=False):
    # bins 比 weights 多一个元素，表示各个 PDF 区间的边界。
    weights = weights + 1e-5
    pdf = weights / weights.sum(dim=-1, keepdim=True)
    cdf = F.pad(pdf.cumsum(dim=-1), (1, 0), value=0.0)

    if deterministic:
        u = torch.linspace(
            0.0, 1.0, n_fine, device=cdf.device, dtype=cdf.dtype
        )
        u = u.expand(cdf.shape[0], n_fine).contiguous()
    else:
        u = torch.rand(
            cdf.shape[0], n_fine, device=cdf.device, dtype=cdf.dtype
        )

    idx = torch.searchsorted(cdf.contiguous(), u, right=True)
    below = (idx - 1).clamp_min(0)
    above = idx.clamp_max(cdf.shape[-1] - 1)

    cdf_lo = cdf.gather(-1, below)
    cdf_hi = cdf.gather(-1, above)
    bin_lo = bins.gather(-1, below)
    bin_hi = bins.gather(-1, above)

    denom = cdf_hi - cdf_lo
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    fraction = (u - cdf_lo) / denom
    return bin_lo + fraction * (bin_hi - bin_lo)

# 在光线的采样位置 t 上查询 MLP
def query(model, origins, directions, viewdirs, t):
    points = origins[:, None, :] + t[..., None] * directions[:, None, :]
    rgb, sigma = model(points / ZOOM, viewdirs[:, None, :].expand_as(points))
    return rgb, sigma.squeeze(-1)

# 离散体渲染
# δ_i = t_{i+1} - t_i，最后一段取到 far 为止；far 之后剩下的透射率交给背景色
def composite(t, rgb, sigma, direction_norm, background):
    deltas = t[..., 1:] - t[..., :-1]
    last_delta = torch.full_like(t[..., :1], 1e10)
    distances = torch.cat((deltas, last_delta), dim=-1) * direction_norm

    alpha = 1.0 - torch.exp(-sigma * distances)
    survival = 1.0 - alpha + 1e-10
    transmittance = F.pad(survival[..., :-1], (1, 0), value=1.0).cumprod(dim=-1)
    weights = alpha * transmittance

    color = (weights[..., None] * rgb).sum(dim=-2)
    opacity = weights.sum(dim=-1, keepdim=True)
    color = color + (1.0 - opacity) * background
    return color, weights


# 分层体采样渲染：返回 coarse 和 fine 两个颜色
# Coarse 网络先沿整条射线探路，Fine 网络再把更多采样点放到最影响像素颜色的位置
def render_rays_hierarchical(
    origins, directions, coarse, fine, background,
    n_coarse=N_COARSE, n_fine=N_FINE,
):
    training = coarse.training
    direction_norm = directions.norm(dim=-1, keepdim=True)
    viewdirs = directions / direction_norm

    t_coarse, _ = stratified_samples(
        len(origins), n_coarse, training, origins.device
    )
    rgb_c, sigma_c = query(coarse, origins, directions, viewdirs, t_coarse)
    color_c, weights_c = composite(
        t_coarse, rgb_c, sigma_c, direction_norm, background
    )

    # 用实际 coarse 采样点的中点作为 PDF 边界，去掉首尾权重。
    t_mid = 0.5 * (t_coarse[..., 1:] + t_coarse[..., :-1])
    t_fine = sample_pdf(
        t_mid,
        weights_c[..., 1:-1].detach(),
        n_fine,
        deterministic=not training,
    )

    t_all, _ = torch.sort(torch.cat((t_coarse, t_fine), dim=-1), dim=-1)
    rgb_f, sigma_f = query(fine, origins, directions, viewdirs, t_all)
    color_f, _ = composite(t_all, rgb_f, sigma_f, direction_norm, background)

    return color_c, color_f

def make_models(device):
    coarse, fine = NeRFMLP().to(device), NeRFMLP().to(device)
    return coarse, fine

def full_image_rays(pose, height, width, focal, device):
    v, u = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return pixel_rays(u.flatten(), v.flatten(), pose, height, width, focal)

def render_image(pose, height, width, focal, coarse, fine, background, chunk=CHUNK):
    origins, directions = full_image_rays(pose, height, width, focal, background.device)
    colors_c, colors_f = [], []
    for o, d in zip(origins.split(chunk), directions.split(chunk)):
        c, f = render_rays_hierarchical(o, d, coarse, fine, background)
        colors_c.append(c)
        colors_f.append(f)
    return (torch.cat(colors_c).reshape(height, width, 3),
            torch.cat(colors_f).reshape(height, width, 3))

def psnr(pred, target):
    mse = F.mse_loss(pred, target)
    return (-10 * torch.log10(mse.clamp_min(1e-12))).item()

def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    writer = SummaryWriter(log_dir='log/non_encoding')

    with np.load("tiny_nerf_data.npz") as data:
        images = torch.as_tensor(data["images"], dtype=torch.float32, device=device)
        poses = torch.as_tensor(data["poses"], dtype=torch.float32, device=device)
        focal = float(data["focal"].item())
    num_images, height, width, _ = images.shape

    # 从图像边缘估计纯色背景
    background = images[:NUM_TRAIN, 0, 0].median(dim=0).values

    rays = [full_image_rays(poses[i], height, width, focal, device) for i in range(NUM_TRAIN)]
    all_origins = torch.cat([o for o, _ in rays])
    all_directions = torch.cat([d for _, d in rays])
    all_targets = images[:NUM_TRAIN].reshape(-1, 3)
    print(f"train rays: {len(all_targets)}")

    coarse, fine = make_models(device)
    optimizer = torch.optim.Adam(
        list(coarse.parameters()) + list(fine.parameters()),
        lr=LR, betas=(0.9, 0.999), eps=ADAM_EPS,
    )


    start = time.time()
    for step in range(1, STEPS + 1):
        coarse.train()
        fine.train()
        lr = LR * (LR_FINAL / LR) ** ((step - 1) / max(STEPS - 1, 1))
        for group in optimizer.param_groups:
            group["lr"] = lr

        idx = torch.randint(len(all_targets), (RAYS,), device=device)
        color_c, color_f = render_rays_hierarchical(
            all_origins[idx], all_directions[idx], coarse, fine, background
        )
        target = all_targets[idx]
        loss_c = F.mse_loss(color_c, target)
        loss_f = F.mse_loss(color_f, target)
        loss = loss_c + loss_f

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % LOG_EVERY == 0:
            train_psnr = -10 * np.log10(max(loss_f.item(), 1e-12))
            elapsed = time.time() - start
            print(f"{step:6d} | loss {loss.item():.5f} | fine PSNR {train_psnr:5.2f} dB"
                  f" | lr {lr:.2e} | {elapsed:7.1f}s")
            writer.add_scalar("loss", loss, step)
            writer.add_scalar("fine_PSNR/train", train_psnr, step)

            coarse.eval()
            fine.eval()
            with torch.no_grad():
                scores_c, scores_f = [], []
                for i in range(NUM_TRAIN, num_images):
                    pred_c, pred_f = render_image(poses[i], height, width, focal, coarse, fine, background)
                    scores_c.append(psnr(pred_c, images[i]))
                    scores_f.append(psnr(pred_f, images[i]))
                    
                n = len(scores_f)
                print(f"mean PSNR over {n} held-out views | coarse {sum(scores_c) / n:.2f} dB"
                    f" | fine {sum(scores_f) / n:.2f} dB")
                writer.add_scalar("coarse_PSNR/test", sum(scores_c) / n, step)
                writer.add_scalar("fine_PSNR/test", sum(scores_f) / n, step)

        if step % SAVE_STEPS == 0 or step == STEPS:
            weights_dir = Path("weights/non_encoding")
            weights_dir.mkdir(parents=True, exist_ok=True)

            weights_path = weights_dir / f"non_encoding_weights_{step}.pt"
            torch.save(
                {"coarse": coarse.state_dict(), "fine": fine.state_dict()},
                weights_path,
            )
            print(f"saved weights as {weights_path}")

if __name__ == "__main__":
    main()
