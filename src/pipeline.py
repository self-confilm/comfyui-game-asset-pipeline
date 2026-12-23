"""
一键游戏美术素材批量生产与自动化后处理流水线 CLI。
运行方式：
  python src/pipeline.py --mode mock       # 无显卡离线演示（默认）
  python src/pipeline.py --mode live       # 对接本地 ComfyUI (http://127.0.0.1:8188)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.comfy_client import ComfyUIClient, generate_mock_raw_icon, render_workflow_payload
from src.image_ops import postprocess_game_asset


def run_batch_pipeline(
    batch_csv: Path,
    workflow_json: Path,
    output_dir: Path,
    mode: str = "mock",
    server_url: str = "http://127.0.0.1:8188",
) -> Dict[str, Any]:
    template = json.loads(workflow_json.read_text(encoding="utf-8"))
    client = ComfyUIClient(server_url=server_url)

    actual_mode = mode
    if mode == "live" and not client.is_alive():
        print(f"[WARN] 未检测到运行中的 ComfyUI ({server_url})，自动降级为 mock 离线模式。")
        actual_mode = "mock"

    output_dir.mkdir(parents=True, exist_ok=True)
    assets_records: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    with batch_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        t0 = time.perf_counter()
        asset_id = row["asset_id"].strip()
        asset_name = row["asset_name"].strip()
        category = row["category"].strip()
        target_size = int(row["target_size"])
        seed = int(row["seed"])

        payload = render_workflow_payload(
            template,
            prompt=row["prompt"].strip(),
            negative_prompt=row["negative_prompt"].strip(),
            seed=seed,
            target_size=target_size,
            asset_prefix=f"{category}/{asset_id}",
        )

        if actual_mode == "live":
            raw_img, prompt_id = client.submit_and_fetch(payload)
        else:
            raw_img = generate_mock_raw_icon(seed=seed, category=category, size=512)
            prompt_id = f"mock-{asset_id}"

        final_img, metrics = postprocess_game_asset(raw_img, target_size=target_size)

        rel_path = Path(category) / f"{asset_id}_{target_size}.png"
        save_path = output_dir / rel_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        final_img.save(save_path, format="PNG", optimize=True)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        assets_records.append(
            {
                "asset_id": asset_id,
                "asset_name": asset_name,
                "category": category,
                "output_file": str(rel_path).replace("\\", "/"),
                "target_size": target_size,
                "seed": seed,
                "prompt_id": prompt_id,
                "entropy_before": metrics.entropy_before,
                "entropy_after": metrics.entropy_after,
                "transparent_ratio": metrics.transparent_ratio,
                "elapsed_ms": elapsed_ms,
            }
        )

    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    avg_ms = round(total_ms / max(len(assets_records), 1), 1)
    manifest = {
        "pipeline_version": "1.0.0",
        "mode": actual_mode,
        "total_assets": len(assets_records),
        "total_elapsed_ms": total_ms,
        "avg_elapsed_ms_per_asset": avg_ms,
        "assets": assets_records,
    }
    manifest_path = output_dir / "asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="ComfyUI 游戏美术素材批量生成与自动化后处理流水线")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock", help="运行模式：mock(离线演示) 或 live(连接ComfyUI)")
    parser.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI API 地址")
    parser.add_argument("--batch", default=str(ROOT / "data" / "items_batch.csv"), help="批量道具清单 CSV 路径")
    parser.add_argument("--output", default=str(ROOT / "output"), help="导出资产目录")
    args = parser.parse_args()

    manifest = run_batch_pipeline(
        batch_csv=Path(args.batch),
        workflow_json=ROOT / "workflows" / "game_icon_sdxl_api.json",
        output_dir=Path(args.output),
        mode=args.mode,
        server_url=args.server,
    )

    print(f"=== ComfyUI 游戏美术自动化流水线完成（mode={manifest['mode']}）===")
    print(
        f"总计导出: {manifest['total_assets']} 个规范游戏图标 | "
        f"总耗时: {manifest['total_elapsed_ms']} ms | "
        f"单张平均耗时: {manifest['avg_elapsed_ms_per_asset']} ms"
    )
    print(f"资产清单已生成（可直接导入 Unity）: {Path(args.output) / 'asset_manifest.json'}\n")
    for item in manifest["assets"]:
        print(
            f"  - {item['asset_id']}({item['asset_name']:4s}) -> {item['output_file']:<28s} | "
            f"透明占比={item['transparent_ratio']*100:4.1f}% | "
            f"信息熵={item['entropy_before']:.2f}->{item['entropy_after']:.2f} | {item['elapsed_ms']}ms"
        )


if __name__ == "__main__":
    main()
