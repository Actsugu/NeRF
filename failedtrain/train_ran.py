import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from train_tiny_nerf import (
    N_COARSE,
    N_FINE,
    composite,
    make_models,
    query,
    sample_pdf,
    stratified_samples,
)


DATA_DIR = Path(__file__).resolve().parent / "ran_preprocessed"
OUTPUT_DIR = Path(__file__).resolve().parent / "runs" / "ran"
STEPS = 40_000
RAYS = 2048
LR = 5e-4
LR_FINAL = 5e-5
ADAM_EPS = 1e-7
SEED = 0
PRECROP_STEPS = 500
PRECROP_FRAC = 0.5
LOG_EVERY = 100
EVAL_EVERY = 5000
EVAL_VIEWS = 8
SAVE_EVERY = 10_000
CHUNK = 1024


def load_dataset(data_dir, downscale):
    with (data_dir / "camera_parameters.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    camera = metadata["undistorted_camera"]
    if camera["model"] != "PINHOLE" or np.any(camera["distortion"]):
        raise ValueError("Expected an undistorted PINHOLE camera.")
    K = np.asarray(camera["K"], dtype=np.float64)
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1])
            or not np.allclose([K[0, 1], K[1, 0]], 0)):
        raise ValueError("Invalid pinhole intrinsics.")

    width = metadata["image_size"]["width"]
    height = metadata["image_size"]["height"]
    scaled_size = (width // downscale, height // downscale)
    frames = metadata["frames"]
    poses = np.asarray([frame["opengl_camera_to_world"] for frame in frames], dtype=np.float64)

    images = np.empty((len(frames), scaled_size[1], scaled_size[0], 3), dtype=np.uint8)
    image_names = []
    for i, frame in enumerate(frames):
        image_path = frame["undistorted_rgb"]
        with Image.open(data_dir / image_path) as source:
            image = source.convert("RGB")
            if scaled_size != source.size:
                image = image.resize(scaled_size, Image.Resampling.LANCZOS)
            images[i] = np.asarray(image)
        image_names.append(image_path)

    # OpenCV 将左上像素中心记作 (0, 0)。缩放时主点要随像素中心一起变换。
    sx, sy = scaled_size[0] / width, scaled_size[1] / height
    intrinsics = (
        K[0, 0] * sx, K[1, 1] * sy,
        (K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5,
    )
    return torch.from_numpy(images), poses, intrinsics, image_names


def scene_geometry(poses):
    # 找到距各相机前向射线最近的共同点，作为玩偶场景的近似中心。
    centers = poses[:, :3, 3]
    forward = -poses[:, :3, 2]
    perpendicular = np.eye(3) - forward[:, :, None] * forward[:, None, :]
    center = np.linalg.lstsq(perpendicular.sum(axis=0),
                             np.einsum("nij,nj->i", perpendicular, centers),
                             rcond=None)[0]
    relative_centers = centers - center
    depths = -(relative_centers * forward).sum(axis=1)
    distances = np.linalg.norm(relative_centers, axis=1)

    # 深度沿光轴计量。给中心深度加上物体厚度余量，作为自动采样范围。
    margin = 0.35 * np.median(distances)
    near = max(float(depths.min() - margin), 0.05 * float(np.median(distances)))
    far = float(depths.max() + margin)
    directions = relative_centers / distances[:, None]
    return center, directions, near, far


def split_views(directions, test_count):
    # 在拍摄方位和高度上分散挑选留出视角
    test_ids = []
    distance = np.full(len(directions), np.inf)
    for _ in range(test_count):
        index = int(distance.argmax())
        test_ids.append(index)
        distance = np.minimum(distance, 1 - directions @ directions[index])
        distance[test_ids] = -np.inf
    held_out = set(test_ids)
    train_ids = [i for i in range(len(directions)) if i not in held_out]
    return train_ids, sorted(test_ids)


def camera_directions(u, v, intrinsics):
    fx, fy, cx, cy = intrinsics
    return torch.stack(((u - cx) / fx, -(v - cy) / fy, -torch.ones_like(u)), dim=-1)


def batch_pixel_rays(image_ids, u, v, poses, intrinsics):
    camera_dirs = camera_directions(u, v, intrinsics)
    rotation = poses[image_ids, :3, :3]
    world_dirs = (rotation @ camera_dirs[..., None]).squeeze(-1)
    origins = poses[image_ids, :3, 3]
    return origins, world_dirs


def sample_pixels(n_rays, n_images, height, width, step, device):
    image_ids = torch.randint(n_images, (n_rays,), device=device)
    if step <= PRECROP_STEPS:
        dh = max(1, int(height * PRECROP_FRAC / 2))
        dw = max(1, int(width * PRECROP_FRAC / 2))
        v = torch.randint(height // 2 - dh, height // 2 + dh, (n_rays,), device=device)
        u = torch.randint(width // 2 - dw, width // 2 + dw, (n_rays,), device=device)
    else:
        v = torch.randint(height, (n_rays,), device=device)
        u = torch.randint(width, (n_rays,), device=device)
    return image_ids, u, v


def render_rays(origins, directions, coarse, fine, background, near, far):
    # 两级网络沿用原脚本的采样与体渲染组件，并共用当前场景的深度范围。
    direction_norm = directions.norm(dim=-1, keepdim=True)
    viewdirs = directions / direction_norm
    t_coarse, edges = stratified_samples(
        len(origins), N_COARSE, coarse.training, origins.device, near=near, far=far,
    )
    rgb_c, sigma_c = query(coarse, origins, directions, viewdirs, t_coarse)
    color_c, weights_c = composite(t_coarse, rgb_c, sigma_c, direction_norm, background, far=far)

    t_fine = sample_pdf(edges, weights_c.detach(), N_FINE, deterministic=not coarse.training)
    t_all, _ = torch.sort(torch.cat((t_coarse, t_fine), dim=-1), dim=-1)
    rgb_f, sigma_f = query(fine, origins, directions, viewdirs, t_all)
    color_f, _ = composite(t_all, rgb_f, sigma_f, direction_norm, background, far=far)
    return color_c, color_f


def render_image(pose, height, width, intrinsics, coarse, fine, background, near, far, chunk):
    v, u = torch.meshgrid(
        torch.arange(height, device=pose.device, dtype=pose.dtype),
        torch.arange(width, device=pose.device, dtype=pose.dtype), indexing="ij",
    )
    direction = camera_directions(u.flatten(), v.flatten(), intrinsics) @ pose[:3, :3].T
    colors_c, colors_f = [], []
    for rays in direction.split(chunk):
        origin = pose[:3, 3].expand_as(rays)
        color_c, color_f = render_rays(origin, rays, coarse, fine, background, near, far)
        colors_c.append(color_c)
        colors_f.append(color_f)
    return (
        torch.cat(colors_c).reshape(height, width, 3),
        torch.cat(colors_f).reshape(height, width, 3),
    )


def psnr_from_mse(mse):
    return -10.0 * math.log10(max(mse, 1e-12))


@torch.no_grad()
def evaluate(test_ids, test_images, test_poses, intrinsics, coarse, fine, background,
             near, far, chunk, save_dir=None, step=None):
    coarse.eval()
    fine.eval()
    height, width = test_images.shape[1:3]
    scores_c, scores_f = [], []
    for k, i in enumerate(test_ids):
        pred_c, pred_f = render_image(
            test_poses[i], height, width, intrinsics, coarse, fine, background, near, far, chunk,
        )
        target = test_images[i].float() / 255.0
        scores_c.append(psnr_from_mse(F.mse_loss(pred_c, target).item()))
        scores_f.append(psnr_from_mse(F.mse_loss(pred_f, target).item()))
        if save_dir is not None and k == 0:
            pair = torch.cat((pred_f, target), dim=1).clamp(0, 1)
            pixels = (pair.cpu().numpy() * 255).round().astype(np.uint8)
            Image.fromarray(pixels).save(save_dir / f"test_{i:03d}_step_{step:06d}.png")
    coarse.train()
    fine.train()
    return sum(scores_c) / len(scores_c), sum(scores_f) / len(scores_f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", type=Path, default=DATA_DIR)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--downscale", type=int, default=2)
    parser.add_argument("--test_views", type=int, default=16)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--rays", type=int, default=RAYS)
    parser.add_argument("--chunk", type=int, default=CHUNK)
    parser.add_argument("--eval_every", type=int, default=EVAL_EVERY)
    parser.add_argument("--eval_views", type=int, default=EVAL_VIEWS)
    parser.add_argument("--save_every", type=int, default=SAVE_EVERY)
    parser.add_argument("--near", type=float)
    parser.add_argument("--far", type=float)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--final_eval", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    images, poses, intrinsics, image_names = load_dataset(args.datadir, args.downscale)
    scene_center, directions, near, far = scene_geometry(poses)
    near = args.near if args.near is not None else near
    far = args.far if args.far is not None else far
    train_ids, test_ids = split_views(directions, args.test_views)

    # 把场景中心平移到原点，方便位置编码。相机旋转和像素光线方向不变。
    poses[:, :3, 3] -= scene_center
    poses = torch.from_numpy(poses).float()
    train_images, train_poses = images[train_ids].to(device), poses[train_ids].to(device)
    test_images, test_poses = images[test_ids].to(device), poses[test_ids].to(device)
    n_train, height, width, _ = train_images.shape
    # 取训练照片底部两角的中值作为体渲染背景，RGB 监督仍使用整张照片。
    background = torch.cat((train_images[:, -1, 0], train_images[:, -1, -1]))
    background = background.float().median(dim=0).values / 255.0
    eval_count = min(args.eval_views, len(test_ids))
    eval_ids = np.linspace(0, len(test_ids) - 1, eval_count).round().astype(int).tolist()
    print(f"{n_train} train / {len(test_ids)} test | {width}x{height} "
          f"| fx, fy, cx, cy = {tuple(round(float(x), 2) for x in intrinsics)} "
          f"| near {near:.3f}, far {far:.3f}", flush=True)

    weight_dir = args.output_dir / "weights"
    render_dir = args.output_dir / "renders"
    weight_dir.mkdir(parents=True, exist_ok=True)
    render_dir.mkdir(parents=True, exist_ok=True)

    coarse, fine = make_models(device)
    optimizer = torch.optim.Adam(
        list(coarse.parameters()) + list(fine.parameters()),
        lr=LR, betas=(0.9, 0.999), eps=ADAM_EPS,
    )
    start_step = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        coarse.load_state_dict(ckpt["coarse"])
        fine.load_state_dict(ckpt["fine"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        print(f"resumed from {args.resume} at step {ckpt['step']}")

    def save(step):
        path = weight_dir / f"step_{step:06d}.pt"
        torch.save({
            "coarse": coarse.state_dict(), "fine": fine.state_dict(),
            "optimizer": optimizer.state_dict(), "step": step,
            "downscale": args.downscale, "image_size": [width, height],
            "intrinsics": [float(x) for x in intrinsics], "scene_center": scene_center.tolist(),
            "near": near, "far": far,
            "train_images": [image_names[i] for i in train_ids],
            "test_images": [image_names[i] for i in test_ids],
        }, path)
        print(f"saved {path}", flush=True)

    coarse.train()
    fine.train()
    start = time.time()
    with SummaryWriter(log_dir=str(args.output_dir / "log")) as writer:
        for step in range(start_step, args.steps + 1):
            lr = LR * (LR_FINAL / LR) ** ((step - 1) / max(args.steps - 1, 1))
            for group in optimizer.param_groups:
                group["lr"] = lr

            image_ids, u, v = sample_pixels(args.rays, n_train, height, width, step, device)
            origins, directions = batch_pixel_rays(
                image_ids, u.float(), v.float(), train_poses, intrinsics,
            )
            target = train_images[image_ids, v, u].float() / 255.0
            color_c, color_f = render_rays(
                origins, directions, coarse, fine, background, near, far,
            )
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
                      f" | lr {lr:.2e} | {elapsed:8.1f}s", flush=True)
                writer.add_scalar("loss", loss.item(), step)
                writer.add_scalar("fine_PSNR/train", train_psnr, step)

            if step % args.eval_every == 0 or step == args.steps:
                psnr_c, psnr_f = evaluate(
                    eval_ids, test_images, test_poses, intrinsics, coarse, fine, background,
                    near, far, args.chunk, render_dir, step,
                )
                print(f"mean PSNR over {len(eval_ids)} test views | coarse {psnr_c:.2f} dB"
                      f" | fine {psnr_f:.2f} dB", flush=True)
                writer.add_scalar("coarse_PSNR/test", psnr_c, step)
                writer.add_scalar("fine_PSNR/test", psnr_f, step)

            if step % args.save_every == 0 or step == args.steps:
                save(step)

        if args.final_eval:
            psnr_c, psnr_f = evaluate(
                list(range(len(test_ids))), test_images, test_poses, intrinsics, coarse, fine,
                background, near, far, args.chunk,
            )
            print(f"final PSNR over all {len(test_ids)} test views | coarse {psnr_c:.2f} dB"
                  f" | fine {psnr_f:.2f} dB", flush=True)


if __name__ == "__main__":
    main()
