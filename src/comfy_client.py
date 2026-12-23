"""
ComfyUI API 批量调度客户端：
- live 模式：连接本地或远端 ComfyUI 服务（默认 http://127.0.0.1:8188），动态注入工作流 Prompt/Seed/尺寸并拉取成图；
- mock 模式：无需显卡/ComfyUI 进程，离线合成带模拟扩散噪点与偏暗对比度的 RPG 图标，便于 CI 测试与无卡环境完整演示流水线。
"""
from __future__ import annotations

import copy
import io
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import requests
from PIL import Image, ImageDraw


def render_workflow_payload(
    template: Dict[str, Any],
    *,
    prompt: str,
    negative_prompt: str,
    seed: int,
    target_size: int,
    asset_prefix: str,
) -> Dict[str, Any]:
    """将批量 CSV 参数动态注入 ComfyUI API 工作流模板。"""
    wf = copy.deepcopy(template)
    if "3" in wf:
        wf["3"]["inputs"]["seed"] = int(seed)
    if "6" in wf:
        wf["6"]["inputs"]["text"] = prompt
    if "7" in wf:
        wf["7"]["inputs"]["text"] = negative_prompt
    if "9" in wf:
        wf["9"]["inputs"]["target_size"] = int(target_size)
    if "10" in wf:
        wf["10"]["inputs"]["filename_prefix"] = asset_prefix
    return wf


def generate_mock_raw_icon(seed: int, category: str, size: int = 512) -> Image.Image:
    """离线模拟 SD 原始出图（含纯白背景、轻微偏心、低对比度与高斯噪点，验证后处理管线真实效果）。"""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (size, size), (248, 248, 248))
    draw = ImageDraw.Draw(img)

    palettes = {
        "skill_icon": [(210, 82, 42), (245, 168, 60)],
        "equip_icon": [(72, 118, 195), (210, 180, 95)],
        "consumable": [(195, 52, 92), (82, 175, 220)],
        "prop_icon": [(148, 96, 52), (225, 185, 72)],
    }
    c1, c2 = palettes.get(category, [(95, 140, 200), (220, 170, 90)])

    # 故意制造轻微偏移与留白不均，检验自动包围盒裁切居中
    ox = int(rng.integers(-35, 35))
    oy = int(rng.integers(-35, 35))
    cx, cy = size // 2 + ox, size // 2 + oy
    r_outer = int(size * 0.28)
    r_inner = int(size * 0.16)

    if seed % 3 == 0:
        draw.ellipse((cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer), fill=c1, outline=(45, 45, 55), width=6)
        draw.polygon(
            [(cx, cy - r_inner), (cx + r_inner, cy), (cx, cy + r_inner), (cx - r_inner, cy)],
            fill=c2,
        )
    elif seed % 3 == 1:
        draw.rounded_rectangle(
            (cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer),
            radius=36,
            fill=c1,
            outline=(40, 40, 50),
            width=6,
        )
        draw.ellipse((cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner), fill=c2)
    else:
        draw.polygon(
            [
                (cx, cy - r_outer),
                (cx + r_outer, cy + int(r_outer * 0.6)),
                (cx, cy + r_outer),
                (cx - r_outer, cy + int(r_outer * 0.6)),
            ],
            fill=c1,
            outline=(45, 45, 55),
        )
        draw.ellipse((cx - r_inner // 2, cy - r_inner // 2, cx + r_inner // 2, cy + r_inner // 2), fill=c2)

    # 模拟轻微扩散噪点
    arr = np.asarray(img, dtype=np.float32)
    noise = rng.normal(0.0, 4.5, size=arr.shape)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy, mode="RGB")


class ComfyUIClient:
    def __init__(self, server_url: str = "http://127.0.0.1:8188", timeout: int = 120) -> None:
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self.client_id = str(uuid.uuid4())

    def is_alive(self) -> bool:
        try:
            resp = requests.get(f"{self.server_url}/system_stats", timeout=2)
            return resp.status_code == 200
        except Exception:
            return False

    def submit_and_fetch(self, workflow_payload: Dict[str, Any]) -> Tuple[Image.Image, str]:
        """提交 ComfyUI /prompt 任务，轮询 /history 直到出图完成并下载 PNG。"""
        resp = requests.post(
            f"{self.server_url}/prompt",
            json={"prompt": workflow_payload, "client_id": self.client_id},
            timeout=15,
        )
        resp.raise_for_status()
        prompt_id = resp.json()["prompt_id"]

        deadline = time.time() + self.timeout
        while time.time() < deadline:
            hist_resp = requests.get(f"{self.server_url}/history/{prompt_id}", timeout=10)
            hist_resp.raise_for_status()
            hist = hist_resp.json()
            if prompt_id in hist:
                outputs = hist[prompt_id].get("outputs", {})
                for node_out in outputs.values():
                    images = node_out.get("images", [])
                    if images:
                        img_meta = images[0]
                        view_resp = requests.get(
                            f"{self.server_url}/view",
                            params={
                                "filename": img_meta["filename"],
                                "subfolder": img_meta.get("subfolder", ""),
                                "type": img_meta.get("type", "output"),
                            },
                            timeout=15,
                        )
                        view_resp.raise_for_status()
                        return Image.open(io.BytesIO(view_resp.content)), prompt_id
            time.sleep(0.5)
        raise TimeoutError(f"ComfyUI 任务 {prompt_id} 超时（>{self.timeout}s）")
