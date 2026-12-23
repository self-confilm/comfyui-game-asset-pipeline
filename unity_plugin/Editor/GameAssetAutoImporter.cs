#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace GameAssetPipeline.Editor
{
    /// <summary>
    /// Unity Editor 自动化资源导入插件：
    /// 1. 监听 Assets/Art/AIGC/ 目录下的新增 PNG，自动设置为 Sprite (2D and UI)、关闭 Mipmap、启用 Alpha 透明通道；
    /// 2. 提供菜单 Tools -> AIGC Pipeline -> Sync Manifest，按 Python 流水线导出的 asset_manifest.json 批量校验并同步资源规范。
    /// </summary>
    public class GameAssetAutoImporter : AssetPostprocessor
    {
        private const string WatchFolder = "Assets/Art/AIGC/";

        private void OnPreprocessTexture()
        {
            if (!assetPath.StartsWith(WatchFolder, StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            var importer = (TextureImporter)assetImporter;
            importer.textureType = TextureImporterType.Sprite;
            importer.spriteImportMode = SpriteImportMode.Single;
            importer.alphaIsTransparency = true;
            importer.mipmapEnabled = false;
            importer.filterMode = FilterMode.Bilinear;
            importer.textureCompression = TextureImporterCompression.CompressedHQ;
            importer.maxTextureSize = assetPath.Contains("_512") ? 512 : 256;
        }

        [Serializable]
        private class ManifestEntry
        {
            public string asset_id;
            public string asset_name;
            public string category;
            public string output_file;
            public int target_size;
        }

        [Serializable]
        private class AssetManifest
        {
            public string pipeline_version;
            public List<ManifestEntry> assets;
        }

        [MenuItem("Tools/AIGC Pipeline/Sync Manifest & Reimport")]
        public static void SyncManifest()
        {
            string manifestPath = Path.Combine(Application.dataPath, "Art/AIGC/asset_manifest.json");
            if (!File.Exists(manifestPath))
            {
                Debug.LogWarning($"[AIGC Pipeline] 未找到清单文件: {manifestPath}");
                return;
            }

            string json = File.ReadAllText(manifestPath);
            var manifest = JsonUtility.FromJson<AssetManifest>(json);
            if (manifest == null || manifest.assets == null)
            {
                Debug.LogError("[AIGC Pipeline] asset_manifest.json 解析失败");
                return;
            }

            int synced = 0;
            foreach (var item in manifest.assets)
            {
                string unityPath = Path.Combine(WatchFolder, item.output_file).Replace("\\", "/");
                if (File.Exists(unityPath))
                {
                    AssetDatabase.ImportAsset(unityPath, ImportAssetOptions.ForceUpdate);
                    synced++;
                }
                else
                {
                    Debug.LogWarning($"[AIGC Pipeline] 缺失资源文件: {unityPath} ({item.asset_name})");
                }
            }

            AssetDatabase.Refresh();
            Debug.Log($"[AIGC Pipeline] 同步完成，共校验并重导入 {synced}/{manifest.assets.Count} 个游戏美术资源。");
        }
    }
}
#endif
