"""ComfyUI 游戏美术自动化流水线单元测试（python -m unittest discover -s tests -v）"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from comfyui_custom_node.game_asset_postprocess_node import GameAssetPostProcessNode
from src.comfy_client import generate_mock_raw_icon, render_workflow_payload
from src.image_ops import postprocess_game_asset
from src.pipeline import run_batch_pipeline


class TestComfyUIGameAssetPipeline(unittest.TestCase):
    def test_postprocess_removes_bg_and_normalizes_size(self) -> None:
        raw = generate_mock_raw_icon(seed=1001, category="skill_icon", size=512)
        out_img, metrics = postprocess_game_asset(raw, target_size=256)
        self.assertEqual(out_img.size, (256, 256))
        self.assertEqual(out_img.mode, "RGBA")
        self.assertGreater(metrics.transparent_ratio, 0.25)

    def test_workflow_template_injection(self) -> None:
        tpl = json.loads((ROOT / "workflows" / "game_icon_sdxl_api.json").read_text(encoding="utf-8"))
        rendered = render_workflow_payload(
            tpl,
            prompt="blazing sword icon",
            negative_prompt="watermark",
            seed=42,
            target_size=512,
            asset_prefix="equip/EQ001",
        )
        self.assertEqual(rendered["3"]["inputs"]["seed"], 42)
        self.assertEqual(rendered["6"]["inputs"]["text"], "blazing sword icon")
        self.assertEqual(rendered["9"]["inputs"]["target_size"], 512)
        self.assertEqual(rendered["10"]["inputs"]["filename_prefix"], "equip/EQ001")

    def test_comfyui_custom_node_batch_contract(self) -> None:
        node = GameAssetPostProcessNode()
        raw = np.asarray(generate_mock_raw_icon(seed=1002, category="equip_icon", size=256), dtype=np.float32) / 255.0
        batch = np.stack([raw, raw], axis=0)
        out_imgs, out_masks = node.process_batch(batch, target_size=128)
        self.assertEqual(out_imgs.shape, (2, 128, 128, 3))
        self.assertEqual(out_masks.shape, (2, 128, 128))

    def test_end_to_end_batch_pipeline_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            manifest = run_batch_pipeline(
                batch_csv=ROOT / "data" / "items_batch.csv",
                workflow_json=ROOT / "workflows" / "game_icon_sdxl_api.json",
                output_dir=out_dir,
                mode="mock",
            )
            self.assertEqual(manifest["total_assets"], 10)
            self.assertTrue((out_dir / "asset_manifest.json").exists())
            for item in manifest["assets"]:
                self.assertTrue((out_dir / item["output_file"]).exists())


if __name__ == "__main__":
    unittest.main()
