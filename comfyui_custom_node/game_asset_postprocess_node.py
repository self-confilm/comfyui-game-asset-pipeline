"""
标准 ComfyUI 自定义节点（Custom Node）：GameAssetPostProcessNode
安装方式：将本文件及 src/image_ops.py 放入 ComfyUI/custom_nodes/game_asset_postprocess/ 即可在节点面板中直接搜索使用。
输入/输出兼容 ComfyUI 标准 IMAGE Tensor 格式（[B, H, W, C], float32 in [0, 1]）。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.image_ops import postprocess_game_asset


class GameAssetPostProcessNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "target_size": ("INT", {"default": 256, "min": 64, "max": 1024, "step": 64}),
                "bg_threshold": ("INT", {"default": 238, "min": 180, "max": 254, "step": 1}),
                "enhance_contrast": ("FLOAT", {"default": 1.12, "min": 0.8, "max": 1.6, "step": 0.02}),
                "sharpen_amount": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("processed_images", "alpha_masks")
    FUNCTION = "process_batch"
    CATEGORY = "GameAssetPipeline/PostProcess"

    def process_batch(
        self,
        images,
        target_size: int = 256,
        bg_threshold: int = 238,
        enhance_contrast: float = 1.12,
        sharpen_amount: float = 0.35,
    ):
        # 兼容 torch.Tensor 与 numpy.ndarray（无 PyTorch 环境下也能单测）
        is_torch = hasattr(images, "detach")
        arr = images.detach().cpu().numpy() if is_torch else np.asarray(images, dtype=np.float32)

        out_rgb_list = []
        out_mask_list = []
        for i in range(arr.shape[0]):
            uint8_img = np.clip(arr[i] * 255.0, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(uint8_img)
            processed_rgba, _ = postprocess_game_asset(
                pil_img,
                target_size=target_size,
                bg_threshold=bg_threshold,
                enhance_contrast=enhance_contrast,
                sharpen_amount=sharpen_amount,
            )
            rgba_np = np.asarray(processed_rgba, dtype=np.float32) / 255.0
            out_rgb_list.append(rgba_np[:, :, :3])
            out_mask_list.append(rgba_np[:, :, 3])

        out_rgb = np.stack(out_rgb_list, axis=0)
        out_mask = np.stack(out_mask_list, axis=0)

        if is_torch:
            import torch

            return (torch.from_numpy(out_rgb), torch.from_numpy(out_mask))
        return (out_rgb, out_mask)


NODE_CLASS_MAPPINGS = {
    "GameAssetPostProcessNode": GameAssetPostProcessNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GameAssetPostProcessNode": "Game Asset Post-Process (去背/增强/裁切)",
}
