# Kestrel Inference Engine

[現行開發計畫](docs/dev-plan.md) · [AI Lab 編制](docs/lab-staff.md) · [Basalt 0.11.0 盤點](docs/basalt-011.md) · [Phase 0 流水線](docs/phase0-pipeline.md) · [Native dump 檔名](docs/native-dump.md) · [Muse DFlash2](docs/muse-dflash.md) · [RTX5000 環境與連線](docs/rtx5000-access.md) · [雙 DGX 環境與連線](docs/dual-dgx-access.md)

[舊 Native 規劃](docs/engine-plan.md) · [舊 Roadmap](docs/ai-lab-roadmap.md) · [工程知識庫與失敗案例](docs/knowledge-base.md) · [六個參考推論引擎與來源版本](docs/reference-engines.md)

Kestrel（紅隼）是 AI Lab 的 NVIDIA Blackwell 推論引擎。**現行 V1 以 Basalt v0.11.0 為執行核心**，在 RTX PRO 5000 72GB（SM120 TP1）直接載入官方原生 Nano 權重，並使用自己的 `model.lock`／`model.kir`／`execution.kplan`。不用 Basalt 轉換的 `.basalt` 包，也不在載入時改成 MXFP8。詳見 [開發計畫](docs/dev-plan.md)。

雲端工程改碼，本機 Mac 整合，RTX5000 取 `~/.kestrel/rtx5000.lock` 後測試。執行核心改 Basalt v0.11.0，舊 Native CUDA 路徑停用。舊的從零路線、四鎖、停測窗口與 `strata-qwen27` 已退役。人員編制見 [AI Lab 編制](docs/lab-staff.md)：Jones 只提需求，按工作開 bot，做完即收。舊八人名單與 Mira 窗口已退役。

## V1 範圍

- 官方模型：`mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`
- 硬體：RTX PRO 5000 72GB，Linux x86_64，SM120，單卡
- 保留 Basalt 量化核心，作為後續模型與自適應最佳化的基礎
- 拿掉 Basalt 多餘硬體支援
- 速度對標同一張 RTX PRO 5000 上的 Basalt，第一版就要量 TTFT、Prefill、Decode

雙 DGX Spark 與 Windows RTX 5090 留到後續版本。

## Muse DFlash2

Muse 產品路徑載入官方目標目錄與官方 assistant 目錄，啟動使用顯式 `--assistant`。不讀產品 `.basalt`，不把 drafter 寫進目標 checkpoint，也不在載入時轉換。第一次載入記錄兩份身分，之後載入重核，失敗即關閉。目標-only Muse 仍可載入。Muse `--spec` 為 0..16；省略且 assistant 已核過時為 16，沒有 assistant 時為 0；`--spec >= 2` 且沒有已核 assistant 則失敗。Nano MTP 仍維持 0..4。契約與既有收據見 [Muse DFlash2 雙目錄中間層](docs/muse-dflash.md)。Nano V1 聲明不變。

## 歷史 Native 證據

下列文件記錄舊的從零 Native 路線，不再代表現行計畫：

- [已驗權重配方與支援邊界](SUPPORTED_MODELS.md)
- [架構與技術選型](docs/architecture.md)
- [驗證計畫](docs/validation-plan.md)
- [SM120 實機驗證](docs/sm120.md)
- [原生載入驗證](docs/native-loader.md)
- [現有引擎證據與專案缺口](docs/gap-study.md)
