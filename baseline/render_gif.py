# 实现训练结果的可视化输出
import math
import numpy as np
import torch
from PIL import Image
from train_tiny_nerf import make_models, render_image, NUM_TRAIN

# 参数
WEIGHT = "tiny_nerf_weights.pt"
DATASET = "tiny_nerf_data.npz"
OUTPUT = "tiny_nerf_orbit.gif"
FRAMES = 60  # 转一圈的帧数
ELEV = 30  # 相机仰角（度）
FPS = 25.0
RAYS = 1024  # 每次送入模型的光线数
RADIUS = None  # 相机到原点距离，默认取数据集相机的平均距离
WHITE = False  # 是否用白色背景代替数据集的背景色
SCALE = 1.0  # 输出分辨率相对训练图的倍数

# 环绕相机位姿
def orbit_pose(theta_deg, elev_deg, radius, device):
    th, el = math.radians(theta_deg), math.radians(elev_deg)
    pos = torch.tensor([
        math.cos(el) * math.cos(th),
        math.cos(el) * math.sin(th),
        math.sin(el),
    ], device=device) * radius
    z = pos / pos.norm()
    up = torch.tensor([0.0, 0.0, 1.0], device=device)
    x = torch.linalg.cross(up, z)
    x = x / x.norm()
    y = torch.linalg.cross(z, x)
    pose = torch.eye(4, device=device)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, pos
    return pose


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(DATASET) as data:
        images = torch.as_tensor(data["images"], dtype=torch.float32)
        poses = torch.as_tensor(data["poses"], dtype=torch.float32)
        focal = float(data["focal"].item())
    _, height, width, _ = images.shape

    radius = RADIUS or poses[:, :3, 3].norm(dim=-1).mean().item()
    if WHITE:
        background = torch.ones(3, device=device)
    else:
        background = images[:NUM_TRAIN, 0, 0].median(dim=0).values.to(device)

    height, width = round(height * SCALE), round(width * SCALE)
    focal = focal * SCALE

    coarse, fine = make_models(device)
    state = torch.load(WEIGHT, map_location=device)
    coarse.load_state_dict(state["coarse"])
    fine.load_state_dict(state["fine"])
    coarse.eval()
    fine.eval()

    frames = []
    thetas = torch.linspace(0, 360, FRAMES + 1)[:-1].tolist()  # 去掉与 0° 重复的 360°
    with torch.no_grad():
        for i, theta in enumerate(thetas, start=1):
            pose = orbit_pose(theta, ELEV, radius, device)
            _, img = render_image(pose, height, width, focal, coarse, fine, background, chunk=RAYS)
            img = img.clamp(0, 1)
            frames.append(Image.fromarray((img.cpu().numpy() * 255).round().astype(np.uint8)))
            print(f"\rrendered frame {i}/{len(thetas)}", end="", flush=True)
    print()

    frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
    )
    print(f"saved {len(frames)} frames ({width}x{height}) to {OUTPUT}")

if __name__ == "__main__":
    main()
