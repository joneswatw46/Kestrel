# Kestrel Inference Engine

Kestrel（紅隼）是 AI Lab 的自研 NVIDIA Blackwell 推論引擎。第一階段聚焦 RTX PRO 5000（SM120）單卡的 NemoChonk，以及雙 DGX Spark（SM121、每台一個 rank）的 DeepSeek TP2。

P0 權重格式為 EXL3、MXFP4、NVFP4、BF16。先採用合適的現成權重，必要時做無損重排。只有查無合適產物時才評估使用既有工具轉換，自研量化暫緩。格式支援依已驗證的模型、權重版本與硬體組合聲明。

建議以 C++20 開發主機端核心、CUDA C++ 開發 GPU 核心，CMake 管理建置，Python 用於參考實作、離線檢查和測試。C ABI 留給需要跨語言接入的使用者。

- [架構與技術選型](docs/architecture.md)
- [現有引擎證據與專案缺口](docs/gap-study.md)
- [P0 優先驗證計畫](docs/validation-plan.md)

目前進度為基礎文件與桌面研究。GPU 執行結果將在後續實測產生。
