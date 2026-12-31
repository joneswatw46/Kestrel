# Kestrel V1 架構

本文件描述現行 V1 設計。舊量測對齊 `origin/main` `c416726fcbaa14f755f5bf35c40a9234bfb586af`。它不授權合併、發布，也不把 V1 標成完成。舊 Native 架構見 [`docs/architecture.md`](architecture.md)，只保留歷史證據。

**V1 尚未完成。** 同窗實測產品 decode 約 138 tok/s，未改 Basalt 0.11.0 約 217 tok/s。產品路徑保持官方原生 BF16／MXFP4。先前產品口徑寫過：官方 BF16 路徑不必在量化格式不同時對上 Basalt MXFP8 包速度。本文件仍把同卡對標數字照實記下，並且不把 V1 標成完成。

## 1. 產品邊界

Kestrel 是 AI Lab 的本地推論引擎。V1 只做一件產品事：在 RTX PRO 5000 72GB、Linux x86_64、SM120、單卡上，直接載入官方原生 Nano 權重並提供單路文字服務。

| 項目 | V1 固定值 |
| --- | --- |
| 模型 | `mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07` |
| 權重 | 官方七檔，SHA-256 以 `tests/sm120.sha256` 為準 |
| 執行核心 | Basalt v0.12.0，tag 提交 `09a63c28966a905ba28752d74fd99a7ce970c961`，只建 `mistral5` 與 `museglimmer` |
| 產品格式 | 官方原生目錄，或轉換後的獨立 `.kestrel` 包。拒絕 `.basalt`。載入期不做 MXFP8 改寫。`.kestrel` 是核對過的獨立產品格式，轉換後原始目錄可選 |
| 中間層 | `model.lock`、`model.kir`、`execution.kplan`，外加 `hash.receipt` |
| 服務 | 單路 Tekken 文字 API、串流、取消 |
| 速度 | 對標同一張卡、300 W 上的 Basalt。TTFT、Prefill、Decode 都要能量到 |

V1 不做：雙 DGX Spark、Windows RTX 5090、Vision、工具呼叫、MTP 產品開關、多路服務、`.basalt` 產品啟動、載入期 MXFP8、把舊 Native CUDA 當執行核心。

## 2. 三端流水線

| 端 | 做什麼 | 不做什麼 |
| --- | --- | --- |
| 雲端 | 改碼、跑 CPU 測試、交候選提交 | 不拿權重、SSH、GPU；不上 RTX5000 |
| Mac | 逐條讀 PR 的 Bugbot 評論、整合、做不含權重的來源包、派送、收收據 | 不代替 RTX5000 跑 GPU 推論 |
| RTX5000 | 取 `~/.kestrel/rtx5000.lock` 後建置、載入、生成、對標、留收據 | 不恢復舊服務，不跑未取鎖工作 |

任何 PR 開出或更新後，先逐條讀完每一則 Bugbot bug comment，用證據修好或寫明理由婉拒。Mac 整合與 RTX5000 測試只在這次審核之後進行。步驟見 [Phase 0 流水線](phase0-pipeline.md) 與 [開發計畫](dev-plan.md) §5.1。官方權重留在 RTX5000 與本機私有位置。本文件不記錄連線位址、帳號、金鑰或權重完整路徑。

## 3. Basalt 0.12.0 核心

V1 不從空白重寫引擎。Basalt 0.12.0 提供 Nano 的分塊、MoE、注意力、生成與 kernel。Kestrel 留下自己的啟動閘、中間層、官方目錄載入與文字服務，接到這個核心。

建置固定：

- `KESTREL_BASALT=ON`
- `BASALT_MODELS=mistral5;museglimmer`
- `CMAKE_CUDA_ARCHITECTURES=120`
- `PEER_ADA=OFF`、`PEER_AMPERE=OFF`
- 產品路徑關閉 `serve PACK`、`.basalt` 啟動、同機多卡 peer／split／tensor

量測窗口可以另跑一份未改的 Basalt 0.12.0，讀 `.basalt` 包，只為了同卡對標。那份不算 Kestrel 產品。留改關見 [Basalt 0.12.0 移植對照](basalt-012.md)。

舊 Native CUDA 執行層停用，留作歷史對照。預設建置不把它當 V1 核心。

## 4. 官方 Nano 載入

產品只接受官方七檔目錄：

```
consolidated-00001-of-00004.safetensors
consolidated-00002-of-00004.safetensors
consolidated-00003-of-00004.safetensors
consolidated-00004-of-00004.safetensors
consolidated.safetensors.index.json
params.json
tekken.json
```

啟動器先確認七檔存在、目錄內沒有 `.basalt`，再進入中間層閘。引擎 `open_native` 再次確認官方目錄，核對中間層，然後：

1. 讀 `params.json` 幾何。
2. 索引 safetensors 分片。
3. 從 `model.kir` 讀逐張量紀錄，核對 shard、dtype、shape、offset、size 後，用 KIR 紀錄重建載入索引。
4. 按官方張量名組 dense 配方：norm、投影還原、GDP／SDSA 拼接、MoE 路由與共享專家。
5. 第一次把 dense 權重 materialize 成 native dense image；之後可重用該映像。
6. 專家 MXFP4 依映射重排成 17-byte 塊，寫入專家快取；快取鍵包含 mapping、nibble 配對、是否 remap、群組長度與角色。

`c416726` 短生成日誌：權重 7.81 GiB 在卡上，專家 MXFP4 44.63 GiB、512/512 在 VRAM，embedding 1.50 GiB 在 RAM。載入字串為 restored BF16 projections, MXFP4 experts, no MXFP8 rewrite。

## 5. 中間層

完整契約見 [中間層](intermediate-layer.md)。架構層只固定這幾條：

1. 第一次載入若三檔都不存在，引擎自動量測並寫檔，核對通過才上 GPU。
2. 之後載入只核對。不完整、錯版、雜湊不符、布局不符，都失敗且不靜默改寫。
3. 混合量化以張量為單位。未知格式或布局不符，整份拒絕。
4. 先核身分與布局，再讀 kplan defaults。
5. 執行期依 `model.kir` 紀錄映射張量；未知或不符在 GPU 前拒絕。
6. 官方 Nano V1 仍是原生官方權重。

`c416726` 已把布局身分、逐張量格式、映射選擇，以及依 KIR 紀錄映射張量接入啟動與載入。配方組裝仍按官方張量名，見中間層 §7。

## 6. 執行路徑：BF16／MXFP4

精度契約：

| 部位 | 來源 | 執行 |
| --- | --- | --- |
| 路由專家 | MXFP4-E2M1 + UE8M0 | 位元保持，允許無損重排成 17-byte 塊 |
| 投影、共享專家、dense FFN 等 | BF16 + FP32 `qscale_weight` | 按官方尺度還原後存 BF16，走 BF16 GEMM |
| GDP、輸出頭 | BF16 | BF16 |
| 嵌入、路由、norm、卷積 | 來源型別 | 保持來源型別 |
| KV | 產品路徑 | `c416726` 實測為 **FP8 KV** |

禁止為了套用現成 MXFP8 kernel 而重量化投影、GDP 或輸出頭。對照時，舊 Basalt `.basalt` 配方只能當另一條精度的效能參考。產品路徑保持官方原生 BF16／MXFP4。

`c416726` 計算路徑日誌還包括：BF16 GEMM、q8_1 window experts、W4A8 prompt experts、native verify head。`--spec 0`。PR 108 把 4096 寬 BF16 GEMV 接入 decode 路徑，覆蓋 Nano `attn_out` 與共享專家 down。同窗 decode 仍約 138 tok/s。

## 7. 文字 API

產品入口是 `kestrel`。它核對官方目錄與中間層後，啟動 `text/server.py`。

- OpenAI 相容：`/health`、`/v1/models`、`/v1/chat/completions`、`/v1/cancel`
- 單槽。取消後下一筆必須乾淨
- Tekken v15，讀官方 `tekken.json`
- 預設 `--max-context 8192`；允許範圍 1,024 到 1,048,576
- `--spec` 在文字服務上必須為 0
- `--check` 只核對，不上服務

Tekken 樣式含 `\p{...}`。`c416726` 的 `text/tekken.py` 用 Unicode 類別掃描官方 v15 樣式，預設 Python 3.14 不必安裝第三方 `regex`。本輪 RTX5000 文字 API 在預設 Python 3.14.4、未安裝 `regex` 時通過：健康檢查、固定對話重播、SSE 可拼回非串流文本並有 `[DONE]`、取消後下一筆乾淨。

## 8. 快取與雜湊

| 產物 | 用途 |
| --- | --- |
| 三個計畫檔 | 身分、布局、執行 defaults |
| `hash.receipt` | 七檔 SHA-256 與檔案身分。之後載入在身分未變時重用雜湊 |
| native dense image | 官方 dense 權重的一次 materialize |
| native expert cache | 依映射重排後的 MXFP4 專家塊，旁路 `.mapping` 戳記 |

之後 `--check` 在 `c416726` 上 0.614 s，收據雜湊與 mtime 不變。來源在雜湊期間若改變，核對失敗。收據寫入失敗時，已核對通過的計畫仍有效；身分對不上的舊收據不得發布。

計畫檔寫入走暫存目錄再 rename。第一次載入用目標目錄內的鎖檔序列化，避免兩個行程同時發布。

## 9. 失敗閘

下列情況在 GPU 載入前失敗：

- 缺官方七檔，或目錄／參數帶 `.basalt`
- `--mxfp8`、`--convert`、`serve PACK`
- 三檔不完整
- 快取不可寫，且模型目錄不能寫計畫
- revision、七檔雜湊、KIR／lock／kplan 互鎖雜湊不符
- 非 SM120、非 TP1、非 rank 0
- kernel 名不是原生 BF16／MXFP4 路徑，或出現 MXFP8
- 缺布局身分、kplan 布局與 KIR 不一致、`layout_id` 不符
- 未知格式、逐張量 inventory 不符、布局路徑不符
- KIR 張量紀錄與官方分片的 shard、dtype、shape、offset、size 不符
- 混合 checkpoint 缺 MXFP4 或 BF16 張量
- 映射名不是 `official-nano-mxfp4-low-nibble` 或 `remap-mxfp4-high-nibble`
- 文字服務 `--max-context` 超出 1,024 .. 1,048,576
- 文字服務 `--spec` 不是 0

失敗時不把半套計畫留成可通過狀態。不完整三檔的實測：`--check` 與 generate 都在 GPU 前記下 `missing model.kir`，顯存維持空閒讀值。改過的 `model.kir` 實測：generate 在 GPU 前記下 `hash mismatch: model.kir`，沒有 native BF16 載入。

## 10. 硬體：SM120

V1 只驗 RTX PRO 5000 72GB Blackwell、SM120、TP1、單卡、功率上限 300 W。`c416726` 建置工具鏈為 CUDA 13.2、GCC 13.4.0、CMake 3.31.10、Ninja 1.13.2。

容量要按 BF16 投影與 MXFP4 專家重測，不能沿用舊 `.basalt` 包的顯存數字。`c416726` 短 greedy 顯存峰值 54740 MiB。32k 未在此 SHA 重測。

作者在 RTX 5090 上的 0.11.0 發版表不能代替這張卡的重測。

## 11. `c416726` 已能量到的行為

收據目錄角色：RTX5000 `v1-retest-c416726`。數字以該窗為準。

- 第一次載入自動寫檔：49.40 s
- 之後 `--check`：0.614 s
- 之後短生成：20.48 s
- 短 greedy：prompt 28 ms，prefill 350 tok/s，decode 137.63 tok/s，VRAM 54740 MiB
- 速度組中位數：chat32 prefill 837.84 / decode 138.53；mid512 7405.80 / 138.23；retrieve8190 11126.36 / 135.59
- 同窗 Basalt 0.11.0 decode：short8 216.95；chat32 216.95；mid512 216.22；retrieve8190 209.15
- 文字 API 在預設 Python 3.14.4、未安裝 `regex` 時通過
- 執行期依 KIR 紀錄映射張量；改過的 kir 在 GPU 前失敗
- 32k 與 1M 未在此 SHA 重測

Prefill 在 mid512 上已高於同窗 Basalt；decode 仍約 138，對上同窗 Basalt 約 217。產品路徑保持官方原生 BF16／MXFP4。先前口徑寫過：官方 BF16 路徑不必在量化格式不同時對上 Basalt MXFP8 包速度。同卡對標數字仍照實記錄。**V1 尚未完成**，因為 decode 約 138 對 217。

## 12. V1 不包含

- 宣稱 V1 完成
- 雙 Spark、Windows 5090
- Vision、工具呼叫、MTP 產品路徑、多路
- `.basalt` 作為產品格式
- 載入期 MXFP8
- NVFP4、EXL3 產品載入
- 完整自適應 autotuner
- 只靠 KIR 張量名、不依賴官方 Nano 名稱的通用載入器
- 把 32k 或 1M context 寫成已在 `c416726` 重測
- 用舊 Native 約 25 tok/s decode 當完成線

其後版本才排圖文、工具、長文產品驗收、MTP、Spark 與 5090。產品路徑繼續走官方原生 BF16／MXFP4，再重跑同卡對標。
