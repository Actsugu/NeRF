# NeRF 的简化版，不使用分层体采样
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nerfmlp import NeRFMLP

# 超参数
# 沿射线采样的起止深度
NEAR = 2.0
FAR = 6.0
# 采样数
SAMPLES = 64
# 位置编码缩放尺度
ZOOM = 4.0

# 训练参数
STEPS = 100
RAYS = 256 # 训练时每一步随机抽取的射线数，相当于 batchsize
LR = 5e-4
SEED = 0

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

# 体渲染
# 计算一条射线最终对应的像素颜色
def render_rays(origins, directions, model, background, samples=SAMPLES, near=NEAR, far=FAR):

    # 分层采样
    dt = (far - near) / samples
    bins = torch.arange(samples, device=origins.device, dtype=origins.dtype)
    # 训练时采样点在 bin 内随机抖动，推理时取中点
    if model.training:
        offset = torch.rand((len(origins), samples), device=origins.device, dtype=origins.dtype)
    else:
        offset = 0.5
    t = near + (bins + offset) * dt
    points = origins[:, None, :] + t[..., None] * directions[:, None, :]

    # 查询 MLP
    # MLP 需要单位方向作为视角输入。
    # 只归一化给 MLP 用，t 和后面算距离仍然基于原始 directions。
    direction_norm = directions.norm(dim=-1, keepdim=True)
    viewdirs = (directions / direction_norm)[:, None, :].expand_as(points)
    rgb, sigma = model(points / ZOOM, viewdirs)

    # 离散化体渲染积分
    optical_depth = sigma.squeeze(-1) * (dt * direction_norm) # 区间的光学厚度
    alpha = -torch.expm1(-optical_depth) # 区间的不透明度
    prefix = F.pad(optical_depth.cumsum(dim=-1)[:, :-1], (1, 0)) # 累计光学厚度
    weights = torch.exp(-prefix) * alpha # 各段的颜色权重
    remaining = torch.exp(-optical_depth.sum(dim=-1, keepdim=True)) # 光线穿过所有采样点后剩下的透射率
    return (weights[..., None] * rgb).sum(dim=1) + remaining * background

def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load("tiny_nerf_data.npz") as data:
        images = torch.as_tensor(data["images"], dtype=torch.float32, device=device)
        poses = torch.as_tensor(data["poses"], dtype=torch.float32, device=device)
        focal = float(data["focal"].item())
    _, height, width, _ = images.shape

    # 从图像边缘估计纯色背景
    background = images[:100, 0, 0].median(dim=0).values

    model = NeRFMLP().to(device)

    # 密度分支的偏置 bias 初始化为 0.1，让模型在训练刚开始时更容易预测出正密度
    with torch.no_grad():
        model.density_head.bias.fill_(0.1) 

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for step in range(1, STEPS + 1):
        view = torch.randint(100, ()).item() # TinyNeRf 数据集有 106 张图像，取前 100 张训练
        u = torch.randint(width, (RAYS,), device=device)
        v = torch.randint(height, (RAYS,), device=device)
        origins, directions = pixel_rays(u, v, poses[view], height, width, focal)
        predicted = render_rays(origins, directions, model, background)
        loss = F.mse_loss(predicted, images[view, v, u])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"{step:4d} | train MSE {loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        v, u = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        u, v = u.flatten(), v.flatten()

        psnr_scores = []
        for val_index in range(100, 106):
            origins, directions = pixel_rays(
                u, v, poses[val_index], height, width, focal
            )
            chunks = [
                render_rays(o, d, model, background)
                for o, d in zip(origins.split(512), directions.split(512))
            ]
            view_predicted = torch.cat(chunks).reshape(height, width, 3)
            view_target = images[val_index]

            mse = F.mse_loss(view_predicted, view_target)
            psnr = (-10 * torch.log10(mse.clamp_min(1e-12))).item() # 峰值信噪比
            psnr_scores.append(psnr)
            print(f"held-out view {val_index} | PSNR {psnr:.2f} dB")

            # 保留索引 101 的结果，用于后续生成预览图。
            if val_index == 101:
                predicted, target = view_predicted, view_target

        mean_psnr = sum(psnr_scores) / len(psnr_scores)
        print(f"mean PSNR over {len(psnr_scores)} held-out views | {mean_psnr:.2f} dB")

    torch.save(model.state_dict(), "tiny_nerf_weights.pt")
    print(f"saved weights to {"tiny_nerf_weights.pt"}")

    # 保存预览图：左边是真实图像，右边是渲染结果
    side_by_side = torch.cat((target, predicted), dim=1).clamp(0, 1)
    preview = (side_by_side.cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(preview).save("tiny_nerf_preview.png")
    print(f"saved preview to {"tiny_nerf_preview.png"}")

if __name__ == "__main__":
    main()

