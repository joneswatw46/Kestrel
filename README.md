# Kestrel Inference Engine

Kestrel（紅隼）是 AI Lab 的自研 NVIDIA Blackwell 推論引擎。P0 分兩批交付。

| 批次 | 支援目標 |
| --- | --- |
| 第一批 | 首個原生模型為 NemoChonk 92B，目標是 RTX PRO 5000（SM120）單卡直接載入來源權重並保留原有混合精度。確切 92B 來源 ID 與 revision 待確認。同批另支援大型模型的既有 EXL3 權重，以雙 DGX Spark（SM121、每台一個 rank）的 DeepSeek TP2 作為首個驗證候選。 |
| 第二批 | 完整支援 BF16、NVFP4 權重，分別驗證模型載入、運算及端到端結果。 |

優先採用合適的現成權重。NemoChonk 驗收從來源檔案直接載入，內部可做保持數值的佈局重排。第一批保留模型必要的 BF16、尺度與累加精度。對其他模型確無合適現成權重才評估既有工具轉換，自研量化暫緩。支援聲明以已驗證的模型、權重版本與硬體組合為準。

建議以 C++20 開發主機端核心、CUDA C++ 開發 GPU 核心，CMake 管理建置，Python 用於參考實作、離線檢查和測試。C ABI 留給需要跨語言接入的使用者。

- [架構與技術選型](docs/architecture.md)
- [現有引擎證據與專案缺口](docs/gap-study.md)
- [P0 優先驗證計畫](docs/validation-plan.md)

目前進度為基礎文件與桌面研究。GPU 執行結果將在後續實測產生。
