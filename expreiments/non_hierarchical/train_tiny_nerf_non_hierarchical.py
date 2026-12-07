# NeRF 的简化版，不使用分层体采样
# 论文中的对比实验复现
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from nerfmlp import NeRFMLP

# 场景参数
# 沿射线采样的起止深度
NEAR = 2.0
FAR = 6.0
# 采样数
SAMPLES = 64
# 位置编码缩放尺度
ZOOM = 4.0 # 位置编码前把坐标缩放到约 [-1, 1]

# 采样数 
N_COARSE = 64
N_FINE = 128

# 训练参数
STEPS = 20000
SAVE_STEPS = 1000 # 每 1000 步保存一次权重
RAYS = 2048 # 训练时每一步随机抽取的射线数，相当于 batchsize # 2048 约占 7.7 GB 显存
LR = 5e-4
LR_FINAL = 5e-5
ADAM_EPS = 1e-7
SEED = 0
LOG_EVERY = 100 # 每 100 步记录一次日志
# NUM_TRAIN = 100 # TinyNeRF 数据集共 106 张图片，前 100 张训练，其余用于测试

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
    writer = SummaryWriter(log_dir='log/tiny_nerf_non_hierarchical')
    with np.load("tiny_nerf_data.npz") as data:
        images = torch.as_tensor(data["images"], dtype=torch.float32, device=device)
        poses = torch.as_tensor(data["poses"], dtype=torch.float32, device=device)
        focal = float(data["focal"].item())
    _, height, width, _ = images.shape

    # 从图像边缘估计纯色背景
    background = images[:100, 0, 0].median(dim=0).values
    model = NeRFMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999), eps=ADAM_EPS,)

    model.train()
    start = time.time()
    for step in range(1, STEPS + 1):
        lr = LR * (LR_FINAL / LR) ** ((step - 1) / max(STEPS - 1, 1))
        for group in optimizer.param_groups:
            group["lr"] = lr

        view = torch.randint(100, ()).item() # TinyNeRf 数据集有 106 张图像，取前 100 张训练
        u = torch.randint(width, (RAYS,), device=device)
        v = torch.randint(height, (RAYS,), device=device)
        origins, directions = pixel_rays(u, v, poses[view], height, width, focal)
        predicted = render_rays(origins, directions, model, background)
        loss = F.mse_loss(predicted, images[view, v, u])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % LOG_EVERY == 0:
            train_psnr = -10 * np.log10(max(loss.item(), 1e-12))
            elapsed = time.time() - start
            print(f"{step:6d} | loss {loss.item():.5f} | PSNR {train_psnr:5.2f} dB"
                  f" | lr {lr:.2e} | {elapsed:7.1f}s")
            writer.add_scalar("loss", loss, step)
            writer.add_scalar("PSNR/train", train_psnr, step)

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
                    mean_psnr = sum(psnr_scores) / len(psnr_scores)
                    print(f"mean PSNR over {len(psnr_scores)} held-out views | {mean_psnr:.2f} dB")
                    writer.add_scalar("PSNR/test", mean_psnr, step)

        if step in range(0, STEPS, SAVE_STEPS):
            torch.save(model.state_dict(), f"tiny_nerf_non_hierarchical_weights_{step}.pt")
            print(f"saved weights to {f"tiny_nerf_non_hierarchical_weights_{step}.pt"}")

if __name__ == "__main__":
    main()
