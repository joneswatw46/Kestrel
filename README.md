# Kestrel Inference Engine

[現行開發計畫](docs/dev-plan.md) · [AI Lab 編制](docs/lab-staff.md) · [Basalt 0.11.0 盤點](docs/basalt-011.md) · [Phase 0 流水線](docs/phase0-pipeline.md) · [Native dump 檔名](docs/native-dump.md) · [RTX5000 環境與連線](docs/rtx5000-access.md) · [雙 DGX 環境與連線](docs/dual-dgx-access.md)

[舊 Native 規劃](docs/engine-plan.md) · [舊 Roadmap](docs/ai-lab-roadmap.md) · [工程知識庫與失敗案例](docs/knowledge-base.md) · [六個參考推論引擎與來源版本](docs/reference-engines.md)

Kestrel（紅隼）是 AI Lab 的 NVIDIA Blackwell 推論引擎。**現行 V1 以 Basalt v0.11.0 為執行核心**，在 RTX PRO 5000 72GB（SM120 TP1）直接載入官方原生 Nano 權重，並使用自己的 `model.lock`／`model.kir`／`execution.kplan`。不用 Basalt 轉換的 `.basalt` 包，也不在載入時改成 MXFP8。詳見 [開發計畫](docs/dev-plan.md)。

雲端工程改碼，本機 Mac 整合，RTX5000 取 `~/.kestrel/rtx5000.lock` 後測試。執行核心改 Basalt v0.11.0，舊 Native CUDA 路徑停用。舊的從零路線、四鎖、停測窗口與 `strata-qwen27` 已退役。人員編制見 [AI Lab 編制](docs/lab-staff.md)：Jones 只提需求，按工作開 bot，做完即收。舊八人名單與 Mira 窗口已退役。

**三端流水線已凍結。** 雲端開發產品與 kernel 碼、寫 CPU 單元測試、寫不含密鑰的文件與規則，然後交出 PR。雲端不拿權重、`.basalt` 包、SSH、GPU，不派送、不取 RTX5000 鎖，也不宣稱 C1–C4 或 V1 完成。Mac 在每條 Bugbot bug 評論都已讀過，並以對應證據修好或書面說明拒絕之後，才整合候選。產品、kernel、引擎建置變更需要實機 GPU 工作。能影響 RTX5000 建置、打包、派送或 GPU 測試的變更也需要；Mac 才打不含權重的來源包、派送到 RTX5000、收收據，並取獨占鎖。這包括 `CMakeLists.txt`、`tools/source_pack.py`、`tools/rtx5000_deploy.py`、GPU 對標、`tests/*.cu`，以及 CUDA／GPU 測試來源，例如 `tests/vision_weights.cpp`、`tests/vision_patch.cpp`、`tests/vision_text.cpp`。雲端不能完成 Basalt 引擎建置。說明文字、規則或流程文字變更不需要 GPU 收據，也不取 RTX5000 鎖。Mac 不改產品或 kernel 碼，包括 `third_party/basalt`。RTX5000 只跑取鎖後的 GPU 建置、載入、生成、服務與對標，該項 GPU 工作收據必留。雲端或 Mac 綠燈不能代替 RTX5000 收據。文件與回報不寫 IP、SSH 使用者、金鑰路徑或完整權重路徑。官方權重不進 Git，也不交給雲端。

**文件修改例外：** 只改說明文字、規則與流程文字不需要驗證。這類變更沒有 CPU 單元測試門檻、不做 Mac 整合重測、不需要 RTX5000 GPU 收據，也不取獨占 GPU 鎖。`docs/` 底下的測試夾具、測試會讀的收據，或機器可讀輸入不算純文件；這類檔案變更仍要跑 CPU 套件。`docs/results/t37-sm120.csv` 由 `weight-plan` 與 `weight-benchmark` 讀取，改它仍要跑 CPU 單元測試。程式碼變更仍走雲端單元測試、Mac 整合、RTX5000 GPU 的正常流程。文件 PR 上的 Bugbot 評論仍要讀；文件問題可以在文件裡修好，不需要程式碼或測試證據。

## V1 範圍

- 官方模型：`mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`
- 硬體：RTX PRO 5000 72GB，Linux x86_64，SM120，單卡
- 保留 Basalt 量化核心，作為後續模型與自適應最佳化的基礎
- 拿掉 Basalt 多餘硬體支援
- 速度對標同一張 RTX PRO 5000 上的 Basalt，第一版就要量 TTFT、Prefill、Decode

雙 DGX Spark 與 Windows RTX 5090 留到後續版本。

## 歷史 Native 證據

下列文件記錄舊的從零 Native 路線，不再代表現行計畫：

- [已驗權重配方與支援邊界](SUPPORTED_MODELS.md)
- [架構與技術選型](docs/architecture.md)
- [驗證計畫](docs/validation-plan.md)
- [SM120 實機驗證](docs/sm120.md)
- [原生載入驗證](docs/native-loader.md)
- [現有引擎證據與專案缺口](docs/gap-study.md)
