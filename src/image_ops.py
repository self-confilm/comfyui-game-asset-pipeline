"""
游戏美术素材自动化图像后处理模块（升级自《数字图像处理》课设底层算法）：
1. 自动去背抠图 + 边缘羽化抗锯齿（基于背景色欧氏距离 + 软过渡 Alpha 蒙版）
2. 亮度通道（YCbCr-Y）可控直方图均衡化（避免直接对 RGB 三通道均衡导致色偏）
3. 高斯低通平滑去噪 + 非锐化掩膜（Unsharp Mask）边缘锐化
4. 基于 Alpha 包围盒（Bounding Box）的自动裁切、等比缩放与居中归一化（256x256 / 512x512）
5. 图像信息熵（Shannon Entropy）与透明占比量化质检
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass
class PostProcessMetrics:
    entropy_before: float
    entropy_after: float
    transparent_ratio: float
    output_size: Tuple[int, int]


def compute_image_entropy(img: Image.Image) -> float:
    """计算图像灰度信息熵 H = -sum(p * log2(p))，用于量化对比度与细节丰富度提升。"""
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probs = hist / max(hist.sum(), 1.0)
    nz = probs[probs > 0]
    return float(-np.sum(nz * np.log2(nz)))


def remove_solid_background(
    img: Image.Image,
    bg_threshold: int = 238,
    feather_width: int = 18,
) -> Image.Image:
    """
    针对 SD/ComfyUI 生成的浅色/纯白背景图标，执行【边界连通域泛洪去背 + 边缘羽化】：
    - 四角采样自动估计背景色；
    - 仅剔除与图像四条外边界连通的背景像素，彻底避免误抠武器金属/火焰内部的高光白点；
    - 过渡带线性羽化消除锯齿白边。
    """
    from collections import deque

    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32).copy()
    h, w, _ = arr.shape

    corners = np.concatenate(
        [
            arr[:4, :4, :3].reshape(-1, 3),
            arr[:4, w - 4 :, :3].reshape(-1, 3),
            arr[h - 4 :, :4, :3].reshape(-1, 3),
            arr[h - 4 :, w - 4 :, :3].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(corners, axis=0)
    dist = np.linalg.norm(arr[:, :, :3] - bg_rgb[None, None, :], axis=2)

    tol = max(12.0, float(255 - bg_threshold) * 2.2)
    bg_candidate = dist <= (tol + float(feather_width))

    # BFS 泛洪标记与四条外边界连通的背景区域，保护物体内部高光
    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if bg_candidate[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if bg_candidate[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bg_candidate[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if bg_candidate[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and bg_candidate[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    alpha = np.where(
        visited,
        np.clip((dist - tol) / max(float(feather_width), 1.0), 0.0, 1.0) * 255.0,
        255.0,
    )
    arr[:, :, 3] = np.minimum(arr[:, :, 3], alpha)
    return Image.fromarray(arr.astype(np.uint8))


def equalize_luminance_cdf(img: Image.Image, blend: float = 0.25) -> Image.Image:
    """
    在 YCbCr 亮度通道（Y）执行 CDF 直方图均衡化并与原图融合：
    相比直接对 RGB 三通道均衡化，可有效防止色相偏移，同时拉开暗部纹理动态范围。
    """
    rgba = img.convert("RGBA")
    alpha = rgba.split()[3]
    ycbcr = np.asarray(rgba.convert("YCbCr"), dtype=np.uint8).copy()
    y = ycbcr[:, :, 0]

    # 仅在前景非透明像素上统计直方图，避免透明背景拉偏 CDF
    mask = np.asarray(alpha, dtype=np.uint8) > 32
    if mask.sum() < 16:
        return rgba

    hist = np.bincount(y[mask].ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0][0]
    denom = max(float(cdf[-1] - cdf_min), 1.0)
    lut = np.clip(np.round((cdf - cdf_min) / denom * 255.0), 0, 255).astype(np.uint8)

    y_eq = lut[y]
    y_out = np.clip((1.0 - blend) * y.astype(np.float32) + blend * y_eq.astype(np.float32), 0, 255).astype(np.uint8)
    ycbcr[:, :, 0] = np.where(mask, y_out, y)

    rgb = Image.fromarray(ycbcr, mode="YCbCr").convert("RGB")
    r, g, b = rgb.split()
    return Image.merge("RGBA", (r, g, b, alpha))


def denoise_and_sharpen(
    img: Image.Image,
    enhance_contrast: float = 1.12,
    sharpen_amount: float = 0.35,
) -> Image.Image:
    """级联空间滤波：轻度高斯平滑压制扩散高频噪点 -> 对比度微调 -> 非锐化掩膜锐化边缘。"""
    rgba = img.convert("RGBA")
    r, g, b, a = rgba.split()
    rgb = Image.merge("RGB", (r, g, b))

    # 1. 轻度高斯滤波去噪（sigma=0.6 保护图标轮廓）
    rgb = rgb.filter(ImageFilter.GaussianBlur(radius=0.6))
    # 2. 对比度微调
    if enhance_contrast != 1.0:
        rgb = ImageEnhance.Contrast(rgb).enhance(enhance_contrast)
    # 3. UnsharpMask 边缘锐化（仅对前景显著）
    percent = int(max(0.0, sharpen_amount) * 200)
    if percent > 0:
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=percent, threshold=3))

    r2, g2, b2 = rgb.split()
    return Image.merge("RGBA", (r2, g2, b2, a))


def crop_and_center_canvas(
    img: Image.Image,
    target_size: int = 256,
    padding_ratio: float = 0.10,
) -> Image.Image:
    """按 Alpha 通道自动定位主体包围盒，等比缩放并居中贴入标准正方形透明画布。"""
    rgba = img.convert("RGBA")
    alpha = rgba.split()[3]
    bbox = alpha.getbbox()
    cropped = rgba.crop(bbox) if bbox else rgba

    inner = max(1, int(round(target_size * (1.0 - 2.0 * padding_ratio))))
    cw, ch = cropped.size
    scale = min(inner / max(cw, 1), inner / max(ch, 1))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    offset_x = (target_size - new_w) // 2
    offset_y = (target_size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y), resized)
    return canvas


def postprocess_game_asset(
    raw_img: Image.Image,
    target_size: int = 256,
    bg_threshold: int = 238,
    enhance_contrast: float = 1.12,
    sharpen_amount: float = 0.35,
    eq_blend: float = 0.25,
) -> Tuple[Image.Image, PostProcessMetrics]:
    """完整单图后处理流水线：去背 -> 亮度直方图均衡 -> 去噪锐化 -> 裁切居中归一化。"""
    entropy_before = compute_image_entropy(raw_img)

    step1 = remove_solid_background(raw_img, bg_threshold=bg_threshold)
    step2 = equalize_luminance_cdf(step1, blend=eq_blend)
    step3 = denoise_and_sharpen(step2, enhance_contrast=enhance_contrast, sharpen_amount=sharpen_amount)
    final_img = crop_and_center_canvas(step3, target_size=target_size)

    alpha_arr = np.asarray(final_img.split()[3], dtype=np.uint8)
    transparent_ratio = float((alpha_arr < 16).mean())
    entropy_after = compute_image_entropy(final_img)

    metrics = PostProcessMetrics(
        entropy_before=round(entropy_before, 4),
        entropy_after=round(entropy_after, 4),
        transparent_ratio=round(transparent_ratio, 4),
        output_size=final_img.size,
    )
    return final_img, metrics
