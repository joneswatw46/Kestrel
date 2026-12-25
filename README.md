# Kestrel Inference Engine

[現行開發計畫](docs/dev-plan.md) · [中間層](docs/intermediate-layer.md) · [AI Lab 編制](docs/lab-staff.md) · [Basalt 0.11.0 盤點](docs/basalt-011.md) · [Phase 0 流水線](docs/phase0-pipeline.md) · [Native dump 檔名](docs/native-dump.md) · [RTX5000 環境與連線](docs/rtx5000-access.md) · [雙 DGX 環境與連線](docs/dual-dgx-access.md)

[舊 Native 規劃](docs/engine-plan.md) · [舊 Roadmap](docs/ai-lab-roadmap.md) · [工程知識庫與失敗案例](docs/knowledge-base.md) · [六個參考推論引擎與來源版本](docs/reference-engines.md)

Kestrel（紅隼）是 AI Lab 的 NVIDIA Blackwell 推論引擎。**現行 V1 以 Basalt v0.11.0 為執行核心**，在 RTX PRO 5000 72GB（SM120 TP1）直接載入官方原生 Nano 權重。不用 Basalt 轉換的 `.basalt` 包，也不在載入時改成 MXFP8。詳見 [開發計畫](docs/dev-plan.md)。

從官方 Nano 起，產品啟動必須在 GPU 載入前具備並核對自己的中間層：`model.lock`、`model.kir`、`execution.kplan`。第一次載入若這三檔尚不存在，引擎量測 checkpoint，寫入三檔，核對通過後才上 GPU；正常第一次載入不必先跑 `tools/weights.py prepare`。之後載入只核對既有三檔，不符則失敗且不靜默改寫。未知格式或布局不符，在 GPU 前失敗，且不寫出可通過的計畫。中間層與自適應最佳化設定是一對：先核身分與逐張量布局，再由 kplan 選執行設定。官方 Nano 本身是混合量化；之後不同人做的 NVFP4／EXL3 等 checkpoint 也可能混合。引擎只走已實作格式與相符布局，未知或不符就整份拒絕，不猜測。同名量化但布局不同，不是等價。契約、必記欄位與現況見 [中間層](docs/intermediate-layer.md)。執行期依中間層紀錄做逐張量映射，尚未完成。第一次載入自動產生中間層仍在進行中。

雲端工程改碼。任何 PR 開出或更新後，先逐條讀完該 PR 上每一則 Bugbot bug comment：記下 PR、嚴重度、檔案／行號、主張、是否屬實、後續提交是否真的修好。每一則都要用證據修好，或寫明理由婉拒。修補提交後再核一次 Bugbot。雲端工程說「已修好」不夠，必須讀 PR 評論與修補本身。本機 Mac 整合與 RTX5000 測試只在這次審核之後進行。RTX5000 取 `~/.kestrel/rtx5000.lock` 後測試。執行核心改 Basalt v0.11.0，舊 Native CUDA 路徑停用。舊的從零路線、四鎖、停測窗口與 `strata-qwen27` 已退役。人員編制見 [AI Lab 編制](docs/lab-staff.md)：Jones 只提需求，按工作開 bot，做完即收。舊八人名單與 Mira 窗口已退役。詳見 [開發計畫](docs/dev-plan.md) §5.1。

## V1 範圍

- 官方模型：`mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`
- 硬體：RTX PRO 5000 72GB，Linux x86_64，SM120，單卡
- 保留 Basalt 量化核心，作為後續模型與自適應最佳化的基礎
- 第一次載入自動產生中間層；之後先核身分與布局，kplan 再選執行設定；官方 Nano 仍是原生官方權重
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
