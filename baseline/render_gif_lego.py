# 实现训练结果的可视化输出
import argparse
import glob
import json
import math
import os
import numpy as np
import torch
from PIL import Image
from train_tiny_nerf import make_models, render_image

# 参数
SCENE_DIR = "data/nerf_synthetic/lego"
WEIGHT_DIR = "weights/lego"  # 未指定 --weight 时，使用该目录下步数最大的权重
OUTPUT = "lego_orbit.gif"
FRAMES = 60  # 转一圈的帧数
ELEV = 30  # 相机仰角（度）
FPS = 25.0
RAYS = 2048  # 每次送入模型的光线数
RADIUS = None  # 相机到原点距离，默认取数据集相机的平均距离
DOWNSCALE = 1  
WHITE = True  # nerf_synthetic 训练时用白色背景合成，渲染也应使用白色

# 环绕相机位姿（与 render_gif.py 相同；nerf_synthetic 的世界坐标系同样是 Z 轴向上）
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


# 只读取相机参数，不加载整套图片：原图宽高、焦距、相机位姿
def load_cameras(scene_dir, split="test"):
    with open(os.path.join(scene_dir, f"transforms_{split}.json"), "r") as f:
        meta = json.load(f)
    poses = torch.tensor([frame["transform_matrix"] for frame in meta["frames"]], dtype=torch.float32)
    first = os.path.join(scene_dir, meta["frames"][0]["file_path"] + ".png")
    with Image.open(first) as im:  # 只读文件头取尺寸
        width, height = im.size
    focal = 0.5 * width / math.tan(0.5 * meta["camera_angle_x"])
    return poses, height, width, focal


def latest_weight(weight_dir):
    paths = sorted(glob.glob(os.path.join(weight_dir, "step_*.pt")))
    if not paths:
        raise FileNotFoundError(f"no step_*.pt found in {weight_dir}")
    return paths[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", default=SCENE_DIR)
    parser.add_argument("--weight", default=None, help=f"默认使用 {WEIGHT_DIR} 中最新的权重")
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--downscale", type=int, default=DOWNSCALE)
    parser.add_argument("--rays", type=int, default=RAYS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    poses, height, width, focal = load_cameras(args.scene_dir)

    radius = RADIUS or poses[:, :3, 3].norm(dim=-1).mean().item()
    background = torch.ones(3, device=device) if WHITE else torch.zeros(3, device=device)

    # 焦距随分辨率同比例缩放，视场角不变
    height, width = height // args.downscale, width // args.downscale
    focal = focal / args.downscale

    weight = args.weight or latest_weight(WEIGHT_DIR)
    coarse, fine = make_models(device)
    state = torch.load(weight, map_location=device)
    coarse.load_state_dict(state["coarse"])
    fine.load_state_dict(state["fine"])
    coarse.eval()
    fine.eval()
    print(f"weights: {weight} (step {state.get('step', '?')}) | device: {device}"
          f" | output {width}x{height}")

    frames = []
    thetas = torch.linspace(0, 360, args.frames + 1)[:-1].tolist()  # 去掉与 0° 重复的 360°
    with torch.no_grad():
        for i, theta in enumerate(thetas, start=1):
            pose = orbit_pose(theta, ELEV, radius, device)
            _, img = render_image(pose, height, width, focal, coarse, fine, background, chunk=args.rays)
            img = img.clamp(0, 1)
            frames.append(Image.fromarray((img.cpu().numpy() * 255).round().astype(np.uint8)))
            print(f"\rrendered frame {i}/{len(thetas)}", end="", flush=True)
    print()

    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
    )
    print(f"saved {len(frames)} frames ({width}x{height}) to {args.output}")

if __name__ == "__main__":
    main()
