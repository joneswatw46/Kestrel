# Native 執行層移出預設建置

本附錄記錄 Native CUDA 執行層如何移出 V1 預設建置。歷史狀態對齊 `origin/main` `c416726fcbaa14f755f5bf35c40a9234bfb586af`。不刪歷史文件，也不刪 `bench/`、`native_*.cuh`。本文件不授權 GPU 推論，也不把 V1 標成完成。

## 1. 現況

預設建置不編 Native CUDA。`KESTREL_SM120` 預設 `OFF`。打開後才會出現：

- `kestrel-fp8`
- `kestrel-prefix`（`bench/prefix.cu`）
- `kestrel-sm120`（`bench/full.cpp`、`bench/decode.cu`）
- SM120／KV／Vision 的 GPU 測試

V1 執行核心是 vendored [Basalt 0.12.0](basalt-012.md)，建置開關 `KESTREL_BASALT=ON`。產品啟動器是 `kestrel`（`kestrel-run`）。`kestrel-sm120` 不是 V1 執行核心。

`tools/weights.py prepare` 寫出的 kernel 名是 `kestrel-basalt/mistral5/bf16-mxfp4`。離線 `verify` 動作仍可指向建置樹裡的 `kestrel-sm120`，那是歷史核對入口，不當 V1 產品通過條件。

預設仍會建的 CPU 目標：

- `kestrel` 函式庫：`checkpoint`、`layout`、圖檔布局
- `kestrel-inspect`
- 產品啟動器 `kestrel`

這些接到 Basalt 核心與中間層閘。產品載入走官方目錄、`model.lock`／`model.kir`／`execution.kplan`，執行期依 KIR 紀錄映射張量。

## 2. 已落地的骨架

Phase 0 當時列的改法，在 `c416726` 上的對應狀態：

1. 預設建置不含 Native CUDA。`KESTREL_SM120` 仍預設 `OFF`。
2. 歷史對照要重跑舊 Native 時才打開 `KESTREL_SM120`。
3. 產品預設目標是 `kestrel` 啟動器，不是舊 Native `kestrel-sm120`。
4. 產品計畫 kernel 名是 `kestrel-basalt/mistral5/bf16-mxfp4`。
5. 舊 Native 測試不當 V1 通過條件。
6. 文件與收據繼續可指向舊路徑，只作歷史對照。

`KESTREL_SM120` 尚未改名為 `KESTREL_NATIVE`。這是剩餘命名，不改變「預設不編 Native CUDA」。

## 3. 不做的事

- 不刪 `bench/prefix.cu`、`native_*.cuh`、舊 CSV。
- 不把 Native 短測速度當成 V1 基線。
- 不把舊 Native 約 25 tok/s decode 當完成線。

## 4. 歷史

2026-12-24 本附錄曾寫：`CMakeLists.txt` 還沒改；預設仍只建 CPU 載入庫與 inspect；`weights.py` 仍把計畫寫成 `kestrel-sm120/E2M1-UE8M0`。那些句子只描述合併前狀態。
