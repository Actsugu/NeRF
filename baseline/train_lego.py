# 采用论文给出的全分辨率的 logo 合成数据
# https://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/nerf_example_data.zip

import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from train_tiny_nerf import make_models, render_image, render_rays_hierarchical

# 数据
DATA_DIR = "data/nerf_synthetic"
SCENE = "lego"
DOWNSCALE = 1           # 缩放倍数  8 = tiny nerf
WHITE_BACKGROUND = True # 原论文在 Blender 场景上用白色背景合成 RGBA

# 训练参数
# 原论文 lego 训练 20 万步以上，每步 1024 条光线
STEPS = 400000
RAYS = 2048
LR = 5e-4
LR_FINAL = 5e-5
ADAM_EPS = 1e-7
SEED = 0
PRECROP_STEPS = 500     # 前 500 步只在图像中心区域采样
PRECROP_FRAC = 0.5      # 中心区域占宽高的比例

# 日志 / 评估 / 保存
LOG_EVERY = 100
EVAL_EVERY = 5000
EVAL_VIEWS = 8          # 定期评估时使用的测试视角数
SAVE_EVERY = 10000
CHUNK = 2048            # 推理时每次送入的光线数

def load_split(scene_dir, split, downscale, background):
    with open(os.path.join(scene_dir, f"transforms_{split}.json"), "r") as f:
        meta = json.load(f)

    images, poses = [], []
    for frame in meta["frames"]:
        path = os.path.join(scene_dir, frame["file_path"] + ".png")
        rgba = torch.from_numpy(np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0)
        rgb = rgba[..., :3] * rgba[..., 3:] + background * (1.0 - rgba[..., 3:])
        if downscale > 1:
            rgb = F.avg_pool2d(rgb.permute(2, 0, 1)[None], downscale)[0].permute(1, 2, 0)
        images.append(rgb)
        poses.append(torch.tensor(frame["transform_matrix"], dtype=torch.float32))

    images = torch.stack(images)
    height, width = images.shape[1:3]
    focal = 0.5 * width / math.tan(0.5 * meta["camera_angle_x"])
    return images, torch.stack(poses), focal

# 批量版本的 pixel_rays：每条光线可以来自不同的图片
def batch_pixel_rays(image_ids, u, v, poses, height, width, focal):
    camera_dirs = torch.stack((
        (u - width * 0.5) / focal,
        -(v - height * 0.5) / focal,
        -torch.ones_like(u),
    ), dim=-1)
    rotation = poses[image_ids, :3, :3]
    world_dirs = (rotation @ camera_dirs[..., None]).squeeze(-1)
    origins = poses[image_ids, :3, 3]
    return origins, world_dirs

def sample_pixels(n_rays, n_images, height, width, step, device):
    image_ids = torch.randint(n_images, (n_rays,), device=device)
    if step <= PRECROP_STEPS:
        # 训练刚开始时，白色背景占了大部分像素，网络容易学成全透明直接输出背景。
        # 原论文的做法：前几百步只在中心区域采样，让网络先学到物体。
        dh, dw = int(height * PRECROP_FRAC / 2), int(width * PRECROP_FRAC / 2)
        v = torch.randint(height // 2 - dh, height // 2 + dh, (n_rays,), device=device)
        u = torch.randint(width // 2 - dw, width // 2 + dw, (n_rays,), device=device)
    else:
        v = torch.randint(height, (n_rays,), device=device)
        u = torch.randint(width, (n_rays,), device=device)
    return image_ids, u, v


def psnr_from_mse(mse):
    return -10.0 * math.log10(max(mse, 1e-12))


@torch.no_grad()
def evaluate(test_ids, test_images, test_poses, height, width, focal, coarse, fine, background,
             chunk, save_dir=None, step=None):
    coarse.eval()
    fine.eval()
    scores_c, scores_f = [], []
    for k, i in enumerate(test_ids):
        pred_c, pred_f = render_image(test_poses[i], height, width, focal, coarse, fine, background,
                                      chunk=chunk)
        target = test_images[i]
        scores_c.append(psnr_from_mse(F.mse_loss(pred_c, target).item()))
        scores_f.append(psnr_from_mse(F.mse_loss(pred_f, target).item()))
        # 第一个测试视角的清晰度对比图
        if save_dir is not None and k == 0:
            pair = torch.cat((pred_f, target), dim=1).clamp(0, 1)
            Image.fromarray((pair.cpu().numpy() * 255).round().astype(np.uint8)).save(
                os.path.join(save_dir, f"test_{i:03d}_step_{step:06d}.png"))
    coarse.train()
    fine.train()
    return sum(scores_c) / len(scores_c), sum(scores_f) / len(scores_f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", default=DATA_DIR)
    parser.add_argument("--scene", default=SCENE)
    parser.add_argument("--downscale", type=int, default=DOWNSCALE)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--rays", type=int, default=RAYS)
    parser.add_argument("--chunk", type=int, default=CHUNK)
    parser.add_argument("--eval_every", type=int, default=EVAL_EVERY)
    parser.add_argument("--save_every", type=int, default=SAVE_EVERY)
    parser.add_argument("--resume", default=None, help="从保存的 .pt 继续训练")
    parser.add_argument("--final_eval", action="store_true", help="训练结束后在全部测试视角上评估")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    writer = SummaryWriter(log_dir=f"log/lego")
    weight_dir = "weights/lego"
    render_dir = "renders/lego"
    os.makedirs(weight_dir, exist_ok=True)
    os.makedirs(render_dir, exist_ok=True)

    background = torch.ones(3) if WHITE_BACKGROUND else torch.zeros(3)
    scene_dir = os.path.join(args.datadir, args.scene)
    train_images, train_poses, focal = load_split(scene_dir, "train", args.downscale, background)
    test_images, test_poses, _ = load_split(scene_dir, "test", args.downscale, background)
    n_train, height, width, _ = train_images.shape
    print(f"scene {args.scene}: {n_train} train / {len(test_images)} test images, "
          f"{width}x{height}, focal {focal:.2f}")

    train_images, train_poses = train_images.to(device), train_poses.to(device)
    test_images, test_poses = test_images.to(device), test_poses.to(device)
    background = background.to(device)
    eval_ids = np.linspace(0, len(test_images) - 1, EVAL_VIEWS).round().astype(int).tolist()

    coarse, fine = make_models(device)
    optimizer = torch.optim.Adam(
        list(coarse.parameters()) + list(fine.parameters()),
        lr=LR, betas=(0.9, 0.999), eps=ADAM_EPS,
    )

    start_step = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        coarse.load_state_dict(ckpt["coarse"])
        fine.load_state_dict(ckpt["fine"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        print(f"resumed from {args.resume} at step {ckpt['step']}")

    def save(step):
        path = os.path.join(weight_dir, f"step_{step:06d}.pt")
        torch.save({"coarse": coarse.state_dict(), "fine": fine.state_dict(),
                    "optimizer": optimizer.state_dict(), "step": step,
                    "downscale": args.downscale, "scene": args.scene}, path)
        print(f"saved {path}")

    coarse.train()
    fine.train()
    start = time.time()
    for step in range(start_step, args.steps + 1):
        lr = LR * (LR_FINAL / LR) ** ((step - 1) / max(args.steps - 1, 1))
        for group in optimizer.param_groups:
            group["lr"] = lr

        image_ids, u, v = sample_pixels(args.rays, n_train, height, width, step, device)
        origins, directions = batch_pixel_rays(image_ids, u.float(), v.float(), train_poses,
                                               height, width, focal)
        target = train_images[image_ids, v, u]

        color_c, color_f = render_rays_hierarchical(origins, directions, coarse, fine, background)
        loss_c = F.mse_loss(color_c, target)
        loss_f = F.mse_loss(color_f, target)
        loss = loss_c + loss_f

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == start_step or step % LOG_EVERY == 0:
            train_psnr = psnr_from_mse(loss_f.item())
            elapsed = time.time() - start
            print(f"{step:7d} | loss {loss.item():.5f} | fine PSNR {train_psnr:5.2f} dB"
                  f" | lr {lr:.2e} | {elapsed:8.1f}s")
            writer.add_scalar("loss", loss.item(), step)
            writer.add_scalar("fine_PSNR/train", train_psnr, step)

        if step % args.eval_every == 0 or step == args.steps:
            psnr_c, psnr_f = evaluate(eval_ids, test_images, test_poses, height, width, focal,
                                      coarse, fine, background, args.chunk, render_dir, step)
            print(f"mean PSNR over {len(eval_ids)} test views | coarse {psnr_c:.2f} dB"
                  f" | fine {psnr_f:.2f} dB")
            writer.add_scalar("coarse_PSNR/test", psnr_c, step)
            writer.add_scalar("fine_PSNR/test", psnr_f, step)

        if step % args.save_every == 0 or step == args.steps:
            save(step)

    if args.final_eval:
        all_ids = list(range(len(test_images)))
        psnr_c, psnr_f = evaluate(all_ids, test_images, test_poses, height, width, focal,
                                  coarse, fine, background, args.chunk)
        print(f"final PSNR over all {len(all_ids)} test views | coarse {psnr_c:.2f} dB"
              f" | fine {psnr_f:.2f} dB")

if __name__ == "__main__":
    main()
