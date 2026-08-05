"""Train original UNet with mouth ROI and adjacent-frame delta losses."""

from __future__ import annotations

import argparse
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# 混合精度训练用到的两个类：autocast自动把支持的算子切到FP16，GradScaler防止FP16梯度下溢；要求 CUDA 设备且显卡带 Tensor Core 才有加速效果
from torch.amp import GradScaler, autocast

from dataset_mouth_roi import MouthRoiConfig, TemporalMouthRoiDataset, count_usable_frames
from model_factory import UNET_CHOICES, create_model
from mouth_landmark_eval import MouthLandmarkEvaluator
from train import PerceptualLoss, get_training_device, resume_if_any, save_checkpoint
from train_mouth_roi_loss import mouth_l1_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train original UNet with mouth ROI and temporal delta losses",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--asr", type=str, default="hubert", choices=["wenet", "hubert"])
    parser.add_argument("--unet", type=str, default="original", choices=UNET_CHOICES)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batchsize", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--allow_cpu", action="store_true")
    parser.add_argument("--see_res", action="store_true")
    parser.add_argument("--see_res_dir", type=str, default="./train_tmp_img_mouth_temporal")

    parser.add_argument("--mouth_weight", type=float, default=4.0)
    parser.add_argument("--temporal_weight", type=float, default=0.5)
    parser.add_argument("--temporal_mouth_weight", type=float, default=4.0)
    parser.add_argument("--perceptual_weight", type=float, default=0.01)
    parser.add_argument("--temporal_stride", type=int, default=1)

    parser.add_argument("--mouth_start", type=int, default=90)
    parser.add_argument("--mouth_end", type=int, default=110)
    parser.add_argument("--mouth_expand_x", type=float, default=1.45)
    parser.add_argument("--mouth_expand_y", type=float, default=1.75)
    parser.add_argument("--mouth_min_w", type=int, default=52)
    parser.add_argument("--mouth_min_h", type=int, default=36)

    parser.add_argument("--val_fraction", type=float, default=0.1,
                         help="留出末尾这一比例的连续帧做验证集，训练时绝不采样")
    parser.add_argument("--lms_eval_every", type=int, default=10,
                         help="每隔多少个epoch算一次嘴部关键点距离（较费算力，不用每个epoch都算）")
    parser.add_argument("--lms_eval_samples", type=int, default=12,
                         help="每次算关键点距离时，从验证集里随机抽几帧")
    parser.add_argument("--tb_logdir", type=str, default="",
                         help="TensorBoard日志目录，默认 <save_dir>/tb")
    return parser.parse_args()


def temporal_delta_losses(
    preds: torch.Tensor,
    labels: torch.Tensor,
    mouth_masks: torch.Tensor,
    pixel_criterion: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred_delta = preds[:, 1] - preds[:, 0]
    label_delta = labels[:, 1] - labels[:, 0]
    union_mask = mouth_masks.max(dim=1).values
    loss_temporal = pixel_criterion(pred_delta, label_delta)
    loss_temporal_mouth = mouth_l1_loss(pred_delta, label_delta, union_mask)
    return loss_temporal, loss_temporal_mouth


def compute_total_loss(
    preds: torch.Tensor,
    labels: torch.Tensor,
    mouth_masks: torch.Tensor,
    pixel_criterion: nn.Module,
    perceptual_loss: PerceptualLoss,
    mouth_weight: float,
    temporal_weight: float,
    temporal_mouth_weight: float,
    perceptual_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch_size, pair_len = preds.shape[:2]
    flat_preds = preds.reshape(batch_size * pair_len, *preds.shape[2:])
    flat_labels = labels.reshape(batch_size * pair_len, *labels.shape[2:])
    flat_masks = mouth_masks.reshape(batch_size * pair_len, *mouth_masks.shape[2:])

    loss_pixel = pixel_criterion(flat_preds, flat_labels)
    loss_mouth = mouth_l1_loss(flat_preds, flat_labels, flat_masks)
    loss_temporal, loss_temporal_mouth = temporal_delta_losses(
        preds,
        labels,
        mouth_masks,
        pixel_criterion,
    )
    loss_perceptual = perceptual_loss(flat_preds, flat_labels)
    total = (
        loss_pixel
        + mouth_weight * loss_mouth
        + temporal_weight * loss_temporal
        + temporal_mouth_weight * loss_temporal_mouth
        + perceptual_weight * loss_perceptual
    )
    return total, {
        "full": float(loss_pixel.detach().cpu()),
        "mouth": float(loss_mouth.detach().cpu()),
        "temp": float(loss_temporal.detach().cpu()),
        "temp_mouth": float(loss_temporal_mouth.detach().cpu()),
        "percep": float(loss_perceptual.detach().cpu()),
        "total": float(total.detach().cpu()),
    }


def train_one_epoch(
    net: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    pixel_criterion: nn.Module,
    perceptual_loss: PerceptualLoss,
    device: torch.device,
    progress_desc: str,
    dataset_len: int,
    mouth_weight: float,
    temporal_weight: float,
    temporal_mouth_weight: float,
    perceptual_weight: float,
    scaler: GradScaler,
) -> dict[str, float]:
    net.train()
    # 只在CUDA设备上启用AMP（autocast），CPU模式下没有意义、直接跳过
    amp_enabled = device.type == "cuda"
    # 记录最后一个batch的loss，epoch结束后打印一行汇总用，不用每个batch都往日志里写
    last_parts: dict[str, float] = {}
    with tqdm(total=dataset_len * 2, desc=progress_desc, unit="frame") as progress:
        for imgs, labels, audio_feat, mouth_masks in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            audio_feat = audio_feat.to(device, non_blocking=True)
            mouth_masks = mouth_masks.to(device, non_blocking=True)

            batch_size, pair_len = imgs.shape[:2]
            flat_imgs = imgs.reshape(batch_size * pair_len, *imgs.shape[2:])
            flat_audio = audio_feat.reshape(batch_size * pair_len, *audio_feat.shape[2:])

            optimizer.zero_grad(set_to_none=True)
            # 前向传播 + loss计算包在autocast里，让能用FP16的算子自动切精度；enabled=False时（CPU）行为等同原来的纯FP32
            with autocast(device_type=device.type, enabled=amp_enabled):
                flat_preds = net(flat_imgs, flat_audio)
                preds = flat_preds.reshape(batch_size, pair_len, *flat_preds.shape[1:])

                loss, parts = compute_total_loss(
                    preds,
                    labels,
                    mouth_masks,
                    pixel_criterion,
                    perceptual_loss,
                    mouth_weight,
                    temporal_weight,
                    temporal_mouth_weight,
                    perceptual_weight,
                )

            # AMP标准三连：scaler放大loss再反传，避免FP16小梯度下溢成0
            scaler.scale(loss).backward()
            # scaler接管optimizer.step()，内部会先检查梯度有没有溢出（inf/nan），溢出就跳过这一步更新
            scaler.step(optimizer)
            # 根据这一步有没有溢出，动态调整下一步的放大倍数
            scaler.update()

            last_parts = parts
            progress.set_postfix(
                {
                    "loss": parts["total"],
                    "full": parts["full"],
                    "mouth": parts["mouth"],
                    "temp": parts["temp"],
                    "temp_m": parts["temp_mouth"],
                }
            )
            progress.update(batch_size * pair_len)
    return last_parts


def evaluate(
    net: nn.Module,
    loader: DataLoader,
    pixel_criterion: nn.Module,
    perceptual_loss: PerceptualLoss,
    device: torch.device,
    mouth_weight: float,
    temporal_weight: float,
    temporal_mouth_weight: float,
    perceptual_weight: float,
) -> dict[str, float]:
    """在验证集上跑一遍，只做前向不反传，返回跟训练loss同样结构的平均值字典。"""
    net.eval()
    amp_enabled = device.type == "cuda"
    sums = {"full": 0.0, "mouth": 0.0, "temp": 0.0, "temp_mouth": 0.0, "percep": 0.0, "total": 0.0}
    n_batches = 0
    with torch.no_grad():
        for imgs, labels, audio_feat, mouth_masks in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            audio_feat = audio_feat.to(device, non_blocking=True)
            mouth_masks = mouth_masks.to(device, non_blocking=True)

            batch_size, pair_len = imgs.shape[:2]
            flat_imgs = imgs.reshape(batch_size * pair_len, *imgs.shape[2:])
            flat_audio = audio_feat.reshape(batch_size * pair_len, *audio_feat.shape[2:])

            with autocast(device_type=device.type, enabled=amp_enabled):
                flat_preds = net(flat_imgs, flat_audio)
                preds = flat_preds.reshape(batch_size, pair_len, *flat_preds.shape[1:])
                _, parts = compute_total_loss(
                    preds, labels, mouth_masks, pixel_criterion, perceptual_loss,
                    mouth_weight, temporal_weight, temporal_mouth_weight, perceptual_weight,
                )
            for key in sums:
                sums[key] += parts[key]
            n_batches += 1
    net.train()
    return {key: value / max(1, n_batches) for key, value in sums.items()}


def evaluate_mouth_landmark_distance(
    net: nn.Module,
    val_dataset: TemporalMouthRoiDataset,
    evaluator: MouthLandmarkEvaluator,
    device: torch.device,
    n_samples: int,
) -> float | None:
    """从验证集里随机抽几帧，分别单帧跑一次网络，把预测嘴部贴回原图后跟GT关键点比距离，取平均。"""
    net.eval()
    base_len = TemporalMouthRoiDataset.__len__(val_dataset) + val_dataset.temporal_stride
    n_samples = min(n_samples, base_len)
    indices = random.sample(range(base_len), n_samples)
    distances = []
    with torch.no_grad():
        for local_idx in indices:
            img_concat_T, _, audio_feat, _ = val_dataset._build_frame(local_idx)
            pred = net(img_concat_T[None].to(device), audio_feat[None].to(device))[0]
            pred_uint8 = _to_img(pred)
            img_path = val_dataset.img_path_list[local_idx]
            lms_path = val_dataset.lms_path_list[local_idx]
            dist = evaluator.mouth_distance(pred_uint8, img_path, lms_path)
            if dist is not None:
                distances.append(dist)
    net.train()
    if not distances:
        return None
    return sum(distances) / len(distances)


def _to_img(tensor: torch.Tensor) -> np.ndarray:
    return (tensor.detach().cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)


def dump_sample(
    net: nn.Module,
    dataset: TemporalMouthRoiDataset,
    save_dir: str,
    epoch: int,
    device: torch.device,
    writer: SummaryWriter | None = None,
    tag: str = "sample",
):
    net.eval()
    idx = random.randint(0, len(dataset) - 1)
    imgs, labels, audio_feat, mouth_masks = dataset[idx]
    with torch.no_grad():
        preds = net(imgs.to(device), audio_feat.to(device))
    panels = [
        _to_img(preds[0]),
        _to_img(labels[0]),
        _to_img(preds[1]),
        _to_img(labels[1]),
    ]
    panel_img = np.concatenate(panels, axis=1)  # HWC, BGR（cv2默认通道顺序）
    cv2.imwrite(os.path.join(save_dir, f"epoch_{epoch}_pred0_real0_pred1_real1.jpg"), panel_img)
    mask_img = (mouth_masks.max(dim=0).values.numpy()[0] * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(save_dir, f"epoch_{epoch}_mouth_union_mask.jpg"), mask_img)

    if writer is not None:
        # TensorBoard的add_image要CHW+RGB，cv2是HWC+BGR，转换一下
        panel_rgb_chw = cv2.cvtColor(panel_img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        writer.add_image(f"{tag}/pred_vs_gt", panel_rgb_chw, epoch)


def main():
    args = parse_args()
    device = get_training_device(args.allow_cpu)
    # 输入尺寸全程固定（160x160脸部crop），开启后cuDNN只需第一个batch搜索最快卷积算法、后续复用；要求 CUDA 设备，CPU上无效但不会报错
    torch.backends.cudnn.benchmark = device.type == "cuda"

    os.makedirs(args.save_dir, exist_ok=True)
    if args.see_res:
        os.makedirs(args.see_res_dir, exist_ok=True)

    mouth_config = MouthRoiConfig(
        start=args.mouth_start,
        end=args.mouth_end,
        expand_x=args.mouth_expand_x,
        expand_y=args.mouth_expand_y,
        min_w=args.mouth_min_w,
        min_h=args.mouth_min_h,
    )
    # 按时间切一段末尾连续帧当验证集，训练时绝不采样；这段视频只有一个人、没有"不同说话人"可分，
    # 所以只能按时间段切，不是随机切（随机切在这种相邻帧强相关的数据上起不到隔离作用）
    n_total = count_usable_frames(args.dataset_dir, args.asr)
    val_count = max(args.temporal_stride + 1, int(n_total * args.val_fraction))
    split_idx = max(1, n_total - val_count)
    print(f"[split] total={n_total} frames, train=[0,{split_idx}) val=[{split_idx},{n_total})")

    dataset = TemporalMouthRoiDataset(
        args.dataset_dir,
        args.asr,
        mouth_config=mouth_config,
        temporal_stride=args.temporal_stride,
        start_idx=0,
        end_idx=split_idx,
    )
    val_dataset = TemporalMouthRoiDataset(
        args.dataset_dir,
        args.asr,
        mouth_config=mouth_config,
        temporal_stride=args.temporal_stride,
        start_idx=split_idx,
        end_idx=n_total,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batchsize,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        # worker进程在多个epoch之间保持存活、不重新创建，省掉每个epoch重复spawn进程的开销；要求 num_workers > 0 才有意义，Windows上收益更明显
        persistent_workers=args.num_workers > 0,
        # 用锁页内存加速CPU→GPU拷贝，需要配合上面 .to(device, non_blocking=True) 才能真正重叠传输和计算，否则只是省一点拷贝时间
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batchsize,
        shuffle=False,
        drop_last=False,
        num_workers=max(1, args.num_workers // 2),
    )

    net = create_model(args.asr, args.unet).to(device)
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    pixel_criterion = nn.L1Loss()
    perceptual_loss = PerceptualLoss(nn.MSELoss(), device=device)
    # enabled=False时(CPU)GradScaler所有方法变成空操作，跟直接用loss.backward()/optimizer.step()等价，所以CPU分支不用额外写if/else
    scaler = GradScaler(device.type, enabled=device.type == "cuda")

    tb_logdir = args.tb_logdir or os.path.join(args.save_dir, "tb")
    writer = SummaryWriter(log_dir=tb_logdir)
    print(f"[tensorboard] logging to {tb_logdir} (tensorboard --logdir {tb_logdir})")
    # 嘴部关键点距离评测器只加载一次模型（SCRFD+PFLD），跨epoch复用，避免每次都重新load权重
    lms_evaluator = MouthLandmarkEvaluator(mouth_start=args.mouth_start, mouth_end=args.mouth_end)

    start_epoch = resume_if_any(args.resume, net, optimizer, device, lr=args.lr)

    for epoch in range(start_epoch, args.epochs):
        last_parts = train_one_epoch(
            net,
            loader,
            optimizer,
            pixel_criterion,
            perceptual_loss,
            device,
            progress_desc=f"Epoch {epoch + 1}/{args.epochs}",
            dataset_len=len(dataset),
            mouth_weight=args.mouth_weight,
            temporal_weight=args.temporal_weight,
            temporal_mouth_weight=args.temporal_mouth_weight,
            perceptual_weight=args.perceptual_weight,
            scaler=scaler,
        )
        val_parts = evaluate(
            net, val_loader, pixel_criterion, perceptual_loss, device,
            args.mouth_weight, args.temporal_weight, args.temporal_mouth_weight, args.perceptual_weight,
        )

        # 每个epoch只打印一行汇总（最后一个batch的训练loss + 验证集平均loss），写到stdout；
        # tqdm进度条走stderr，两者分开方便只把这行汇总重定向进日志文件
        print(
            f"[epoch {epoch + 1}/{args.epochs}] "
            f"loss={last_parts['total']:.4f} full={last_parts['full']:.4f} "
            f"mouth={last_parts['mouth']:.4f} temp={last_parts['temp']:.4f} "
            f"temp_m={last_parts['temp_mouth']:.4f} percep={last_parts['percep']:.4f} | "
            f"val_loss={val_parts['total']:.4f} val_full={val_parts['full']:.4f} "
            f"val_mouth={val_parts['mouth']:.4f} val_temp={val_parts['temp']:.4f} "
            f"val_temp_m={val_parts['temp_mouth']:.4f} val_percep={val_parts['percep']:.4f}"
        )
        for key in ("total", "full", "mouth", "temp", "temp_mouth", "percep"):
            writer.add_scalars(f"loss/{key}", {"train": last_parts[key], "val": val_parts[key]}, epoch + 1)

        is_lms_eval_epoch = (epoch + 1) % args.lms_eval_every == 0 or epoch == args.epochs - 1
        if is_lms_eval_epoch:
            lms_dist = evaluate_mouth_landmark_distance(
                net, val_dataset, lms_evaluator, device, args.lms_eval_samples,
            )
            if lms_dist is not None:
                print(f"[epoch {epoch + 1}/{args.epochs}] val_mouth_lms_dist={lms_dist:.3f}px")
                writer.add_scalar("mouth_landmark_dist_px", lms_dist, epoch + 1)

        is_save_epoch = (epoch + 1) % args.save_every == 0
        if is_save_epoch or epoch == args.epochs - 1:
            save_checkpoint(os.path.join(args.save_dir, f"{epoch}.pth"), net, optimizer, epoch)
            save_checkpoint(os.path.join(args.save_dir, "last.pth"), net, optimizer, epoch)

        if args.see_res:
            dump_sample(net, dataset, args.see_res_dir, epoch, device, writer=writer, tag="train_sample")
            dump_sample(net, val_dataset, args.see_res_dir, epoch, device, writer=writer, tag="val_sample")

    writer.close()


if __name__ == "__main__":
    main()
