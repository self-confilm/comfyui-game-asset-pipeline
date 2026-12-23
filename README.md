# ComfyUI Game Asset Pipeline（游戏美术素材批量生成与自动化后处理插件）

面向 **游戏公司 AI 应用开发工程师（如多益网络校招）** 打造的 AIGC 美术管线提效工具链：打通 **CSV 道具清单 → ComfyUI SDXL 工作流 API 批量出图 → 数字图像后处理自定义节点（去背/亮度均衡/去噪锐化/裁切归一化）→ Unity Editor 一键规范导入**。

## 系统架构
```mermaid
flowchart LR
    CSV[(items_batch.csv<br/>10项游戏图标清单)] --> CLI[pipeline.py 批量调度]
    WF[game_icon_sdxl_api.json<br/>ComfyUI 工作流模板] --> CLI
    CLI --> Comfy[ComfyUI REST API<br/>支持 live / 离线 mock 降级]
    Comfy --> Node[GameAssetPostProcessNode<br/>去背羽化 · Y通道CDF均衡 · 去噪锐化 · 包围盒居中]
    Node --> Out[规范 PNG 资产 + asset_manifest.json]
    Out --> Unity[Unity Editor 插件<br/>GameAssetAutoImporter.cs 一键设 Sprite]
```

## 核心技术亮点（精准对标 JD）
- **Stable Diffusion / ComfyUI 工作流与自定义节点**：
  - 提供标准 API 格式工作流 [game_icon_sdxl_api.json](workflows/game_icon_sdxl_api.json) 与 Python 动态参数注入客户端 [comfy_client.py](src/comfy_client.py)；
  - 编写标准 ComfyUI 自定义节点 [game_asset_postprocess_node.py](comfyui_custom_node/game_asset_postprocess_node.py)，兼容 `[B, H, W, C]` Tensor 批处理并输出 `(IMAGE, MASK)`。
- **数字图像处理底层算法工程化落地**：
  - 在 [image_ops.py](src/image_ops.py) 中实现四角自适应去背与边缘羽化抗锯齿、**YCbCr 亮度通道可控 CDF 直方图均衡化**（避免直接 RGB 均衡导致色偏）、高斯平滑去噪 + 非锐化掩膜锐化、Alpha 包围盒自动裁切居中（`256×256` / `512×512`）及香农信息熵量化质检。
- **游戏引擎端到端闭环（Unity Editor 插件）**：
  - 批量导出规范命名 PNG 与 `asset_manifest.json`；配套 Unity C# 编辑器插件 [GameAssetAutoImporter.cs](unity_plugin/Editor/GameAssetAutoImporter.cs)，自动监听导入目录设置 `Sprite / Alpha / 禁用 Mipmap / 压缩规格` 并支持菜单一键校验同步。

## 效果预览（原图 → 自动去背 / 亮度均衡 / 去噪锐化 / 包围盒居中）
| 道具 ID & 类别 | 处理前后对比（左：原始生图 / 右：透明棋盘格底成图） | 最终透明 PNG |
| :--- | :---: | :---: |
| `ICON_001` 烈焰火球（skill_icon） | ![ICON_001 对比](docs/samples/ICON_001_compare.png) | ![ICON_001 成图](docs/samples/ICON_001_processed.png) |
| `ICON_005` 暗影匕首（equip_icon） | ![ICON_005 对比](docs/samples/ICON_005_compare.png) | ![ICON_005 成图](docs/samples/ICON_005_processed.png) |
| `ICON_006` 破晓圣剑（equip_icon） | ![ICON_006 对比](docs/samples/ICON_006_compare.png) | ![ICON_006 成图](docs/samples/ICON_006_processed.png) |

## 快速运行
```powershell
# 1. 离线一键跑通 10 个游戏图标批量生成、后处理与清单导出（无需显卡）
python src/pipeline.py --mode mock

# 2. 若本机已启动 ComfyUI (http://127.0.0.1:8188)，直接切 live 模式调用真实 SD 模型
python src/pipeline.py --mode live --server http://127.0.0.1:8188

# 3. 运行自动化单元测试
python -m unittest discover -s tests -v
```
