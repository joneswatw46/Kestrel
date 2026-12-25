# Basalt v0.11.0 留、改、關

2026-12-24 在 Mac 取得官方樹。本文件是 Phase 0 盤點，不授權把核心拷進 Kestrel，也不授權 GPU 推論。

## 1. 身分

| 項目 | 值 |
| --- | --- |
| 來源 | `https://github.com/jesdga95/basalt` |
| Tag | `v0.11.0` |
| Tag 物件 | `64fb4681fa3ecdfc911a2b4589a127be35c0dccc` |
| 提交 | `14a54d72362ff3c92d15acc19fd3054cf20bc3b6` |
| 授權 | MIT，`LICENSE` 與 `THIRD_PARTY_LICENSES` 必須跟著核心走 |
| Mac 核對樹 | `inference-engines/Basalt-v0.11.0`，detached HEAD，提交與 tag 一致 |
| 專案版本 | `CMakeLists.txt` 寫 `project(basalt VERSION 0.11.0)` |

本機舊樹最高仍是 0.10.0。V1 核心只認上面這個提交。

上游發版數字是作者在 RTX 5090、400 W 上量的，不能代替 RTX PRO 5000、300 W 重測。

## 2. 建置開關

V1 預設：

| 開關 | V1 值 | 處置 |
| --- | --- | --- |
| `BASALT_MODELS` | `mistral5` | 只建 Nano。其餘模型不編譯、不連結、不註冊 |
| `CMAKE_CUDA_ARCHITECTURES` | `120` | RTX5000 是 SM120。Arm64 預設 121 不用 |
| `PEER_ADA` | `OFF` | 關掉 Ada peer |
| `PEER_AMPERE` | `OFF` | 關掉 Ampere peer |
| `BUILD_TESTING` | 雲端／Mac 可開 CPU 測；GPU 測留 RTX5000 | `ctest -L cpu` 不需卡 |
| `BASALT_BUILD_BENCH` | `OFF` | 微基準另開 |
| `BASALT_NVTX` | 可留 | 無分析器時無成本 |
| `WERROR` | 開發可開 | 不擋使用者建置 |

上游內建模型：`qwen4exp`、`deepseek41`、`qwen35`、`qwen35moe`、`hy4flash`、`inkling2`、`ernie55`、`gemma4`、`glm5next`、`mistral5`、`museglimmer`。V1 只留 `mistral5`。

上游要求 CMake 3.30+、Ninja、Linux GCC 13+、CUDA 最低跟 `release.yml` 的 13.0.2。RTX5000 用已留的隔離工具鏈，登入 PATH 可能沒有 `nvcc`／`cmake`。

## 3. 目錄處置

盤點時的檔案數：

| 路徑 | 檔案數 | V1 |
| --- | ---: | --- |
| `src/` | 1322 | 留核心與 `mistral5`，關其他模型與多餘硬體路徑 |
| `include/` | 354 | 留 |
| `cmake/` | 24 | 留，改預設模型與架構 |
| `src/models/mistral5/` | 87 | 留，改載入與執行 |
| `src/models/qwen4exp/` | 339 | 關 |
| `src/models/inkling2/` | 110 | 關 |
| `src/models/deepseek41/` | 105 | 關 |
| 其他 `src/models/*` | 見各目錄 | 關 |
| `serve/` | 332 | Phase 4 再改。V1 先關 `serve PACK` |
| `tools/convert/` | 轉換器 | 產品路徑關閉。量測窗口可另用未改 Basalt 產包 |
| `tools/mistral5_reference.py` | 1 | 可參考。`--pack` 走 MXFP8 解量化；`--checkpoint` 仍把投影收成 MXFP8。不能當官方 BF16 正確性基準 |
| `Dockerfile`、Windows、WSL、Arm64 文件 | — | 不當 V1 交付 |
| `docs/`、`assets/` | — | 不進執行核心 |

`src/models/mistral5/` 裡先關、但先留檔的：`model_tp2.cpp`、`prompt_tp2*`、`session_tp2*`、`tp_experts*`、`peer_direct*`、`kernels/tp_ops.cu`、`kernels/prefill_tp2_ops.cu`、`kernels/peer.cu`、`vision*`。V1 單卡文字不走這些路徑。Vision 留到 V1.1。

## 4. 要改的載入與精度

執行期只讀 `.basalt` 包。`src/models/mistral5/model.cpp` 的 `mx8()` 要求型別是 MXFP8，否則直接失敗。`output`、`gdp_in`、`gdp_out`、`ffn_up`、`ffn_down`、注意力投影、共享專家、MTP `eh_proj` 都走這條。

同一檔已有 `bf16()`，目前用在 `token_embd`、`gdp_ab`、`idx_kw`、`moe_router`、`moe_lat_down`、`moe_lat_up`。`Session::bf16` 也已有 BF16 GEMM。V1 要把投影、GDP、輸出頭改接到這條，或先按官方尺度還原再算。

官方七檔裡，投影是 BF16 加 FP32 `qscale_weight`。舊 Kestrel 參考 `tests/fp8_weights.py` 的 `scaled()` 會做：BF16 除以尺度、收到 E4M3、再乘回尺度。Basalt 轉換器則把這些張量收成 MXFP8。產品路徑保留官方位元與尺度，禁止為了套用現成 MXFP8 kernel 再重量化。

轉換器對 GDP 與輸出頭是自己算二次冪尺度後收成 MXFP8，不是沿用官方 `qscale_weight`。這兩處在官方快照裡保持 BF16，V1 也保持 BF16。

專家維持 MXFP4，位元保持，允許無損重排。

啟動改為：讀官方目錄 → 拒絕 `.basalt` → 讀並核對 `model.lock`、`model.kir`、`execution.kplan` → 先核身分與布局 → 再依 kplan 配置 SM120 → 載入 → 生成。契約見 [中間層](intermediate-layer.md)。`basalt --model FILE.basalt --tokens ...` 只留在量測窗口。

## 5. 要關的執行面

- `basalt serve MODEL.basalt`
- `--gpu-mode peer|split|tensor`
- 同機多卡 `--gpu A,B`
- Windows、WSL2、Docker 交付、Windows Arm64、通用 GB10
- 產品路徑的 `.basalt` 啟動與載入期 MXFP8 轉換

量測窗口可以另跑一份未改的 Basalt 0.11.0，讀 `.basalt` 包，只為了同卡對標。那份不算 Kestrel 產品。

## 6. Phase 2 參考

短前綴正確性對官方來源，不對 Basalt 包。

1. 用官方七檔的 BF16 投影與 `qscale_weight`，按舊 Kestrel `scaled()` 契約還原。
2. GDP、輸出頭用官方 BF16 原值。
3. 專家用官方 MXFP4 位元。
4. 固定 token 的短前綴 logits／輸出 ID 對這份參考。日常只讀已凍結的官方來源檔，不重跑 CPU full-trunk。
5. Basalt `tools/mistral5_reference.py` 只作旁證，因為它會把投影收成 MXFP8。

## 7. 現況

0.11.0 核心已在 Kestrel 樹，並隨 `c416726` 合併。產品路徑讀官方目錄，不讀 `.basalt`，保持官方原生 BF16／MXFP4。同卡對標仍可在量測窗口另跑未改 0.11.0。`c416726` 同窗產品 decode 約 138 tok/s，未改 0.11.0 約 217 tok/s。先前口徑寫過：官方 BF16 路徑不必在量化格式不同時對上 Basalt MXFP8 包速度。同卡對標數字仍照實記錄。V1 尚未完成。歷史：2026-12-24 本節曾寫 Phase 3 仍等 Phase 2 通過。
