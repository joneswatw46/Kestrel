# Kestrel V1 支援聲明

2026-12-25。本聲明只承認本輪在 RTX5000 取鎖後實際跑過的組合。它不授權合併、發布或把 V1 標成完成。

現行產品樹是已合併的 `origin/main` `c416726fcbaa14f755f5bf35c40a9234bfb586af`。本輪收據目錄角色：RTX5000 `v1-retest-c416726`。

**V1 不能宣稱完成。** 同窗產品 decode 約 138 tok/s，同卡 Basalt 0.11.0 約 217 tok/s。

## 1. 承認範圍

| 項目 | 本輪凍結值 |
| --- | --- |
| 硬體 | RTX PRO 5000 72GB Blackwell，SM120，TP1，單卡 |
| 功率上限 | 300.00 W（實測 `nvidia-smi`） |
| CUDA | 建置工具鏈 CUDA 13.2 |
| 主機 | Linux x86_64，主機角色 RTX5000 |
| 模型 | `mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07` |
| 產品權重 | 官方七檔，SHA-256 符合 `tests/sm120.sha256` |
| 產品路徑 | 官方目錄原生載入；拒絕 `.basalt`；載入日誌為 restored BF16 projections, MXFP4 experts, no MXFP8 rewrite |
| 精度 | 投影還原後 BF16；專家 MXFP4；本輪產品 KV 為 FP8 |
| 投機 | `--spec 0` |
| 服務 | 單路 Tekken 文字 API、串流、取消後下一筆乾淨。本輪預設 Python 3.14.4，未安裝 `regex` |
| 中間層 | 第一次載入自動寫出 `model.lock`、`model.kir`、`execution.kplan`、`hash.receipt`；之後只核對。執行期依 KIR 紀錄映射張量 |

未跑過的組合不在本聲明內：其他 GPU、其他 revision、`.basalt` 產品啟動、載入期 MXFP8、Vision、工具呼叫、MTP、多路、Windows、32k、1M context。

## 2. 本輪身分

| 物件 | SHA-256 / 版本 |
| --- | --- |
| 產品提交 | `c416726fcbaa14f755f5bf35c40a9234bfb586af` |
| 產品來源包 | `e81862c4080dfc2d4c89b1dbe2930c24b58253240c257f9a1214024d0913650a` |
| 產品啟動器 `kestrel` | `9d82125837e4a24ab1962fbfa8b264ebf23adf7318fa58c6276549da43d29b71` |
| 產品引擎 `basalt` | `78bd32c0cc4aa38db40591c14890d72a2703f5c3ef947bdc7021ce064598a95d` |
| `model.lock` | `46fd43d626511e799a4be5f074fd6d52121525ee7010bf6ee906e205b5ed1f8c` |
| `model.kir` | `ab47de5e87584eebfe775278ea127366f5bb2bc4c5d828b951e9449946c8f398` |
| `execution.kplan` | `403d6a657e5d806f2c044dd93041da0653cc6657a5ada7e592abc64ae636e5d1` |
| kplan kernel | `kestrel-basalt/mistral5/bf16-mxfp4`，SM120，rank 0，TP1 |
| 未改 Basalt 0.11.0 引擎 | `273841eb69d82659c4120f3e0ffc251a9c0512b36cee589ee363705ab48a0c77` |
| 同窗轉換包（角色：existing converted `.basalt` pack） | `730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed` |
| 工具鏈 | CUDA 13.2，GCC 13.4.0，CMake 3.31.10，Ninja 1.13.2 |
| 文字服務 Python | 預設 `python3` 3.14.4；`regex` 未安裝 |

官方七檔：

```
f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e  consolidated-00001-of-00004.safetensors
6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e  consolidated-00002-of-00004.safetensors
c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5  consolidated-00003-of-00004.safetensors
259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54  consolidated-00004-of-00004.safetensors
9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c  consolidated.safetensors.index.json
71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297  params.json
27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c  tekken.json
```

三檔雜湊與上一窗 `67f581f` 相同。啟動器與產品引擎雜湊已隨 `c416726` 更新。

## 3. `c416726` 重測收據

鎖窗：建置取鎖 `2026-12-25T09:15:45+08:00`；建置結束 `09:17:08+08:00`；主重測 `09:18:00+08:00` 至 `09:28:29+08:00`。結束後 GPU `17 MiB / 0%`。

### 中間層

| 項 | 結果 |
| --- | --- |
| 不完整快取只有 `model.lock` | `--check` 與 generate 都失敗：`missing model.kir`；未改寫；GPU 17 MiB |
| 不可寫快取 | 失敗：`cache directory is not writable`；未寫計畫 |
| 第一次 `--check` | 49.40 s；寫出 lock／kir／kplan／`hash.receipt` |
| 之後 `--check` | 0.614 s；重用 `hash.receipt` |
| 之後短生成 | 20.48 s |
| KIR 映射 | 載入使用 `model.kir` 逐張量紀錄；inventory 60861 |
| 改過的 `model.kir` | generate 失敗：`hash mismatch: model.kir`；GPU 17 MiB；未做 native BF16 載入 |

### 短 greedy

short8，greedy 64 出，`--spec 0`。前 8 個輸出 ID：`1266, 1035, 1032, 1049, 1046, 1049, 1046, 1049`。

| 指標 | 產品 |
| --- | --- |
| prompt | 28 ms |
| prefill | 350 tok/s（7 token / 20 ms） |
| decode | 137.63 tok/s（64 token / 465 ms） |
| VRAM 峰值 | 54740 MiB |
| 路徑 | native BF16／MXFP4，無 MXFP8；FP8 KV；專家 100% VRAM |

### 速度組中位數

每案 3 次，先核重播一致。Decode 用引擎 `N tokens in M ms`。Prefill 用引擎 batched prefill 新處理 token／時間。

| 工況 | 產品 prefill tok/s | 產品 decode tok/s | 產品 prompt ms | 產品 VRAM MiB |
| --- | ---: | ---: | ---: | ---: |
| short8 | 350.00 | 137.63 | 28 | 54740 |
| chat32 | 837.84 | 138.53 | 55 | 54742 |
| mid512 | 7405.80 | 138.23 | 86 | 54744 |
| retrieve8190 | 11126.36 | 135.59 | 765 | 61018 |

retrieve8190 第一個生成 ID 為 `6309`。合併樹上沒有 p100 profile 日誌；原始摘要因此沒有打出 small-GEMM 旗標。

### 同窗 Basalt 0.11.0

同一張卡、300 W、greedy、`--spec 0`、64 出。未改 Basalt 讀既有轉換 `.basalt` 包。產品路徑拒絕包檔。兩條路徑精度不同，分開報。

| 工況 | Basalt prefill tok/s | 產品 prefill tok/s | Basalt decode tok/s | 產品 decode tok/s | Basalt prompt ms | 產品 prompt ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short8 | 304.35 | 350.00 | 216.95 | 137.63 | 28 | 28 |
| chat32 | 911.76 | 837.84 | 216.95 | 138.53 | 39 | 55 |
| mid512 | 7197.18 | 7405.80 | 216.22 | 138.23 | 93 | 86 |
| retrieve8190 | 13693.98 | 11126.36 | 209.15 | 135.59 | 622 | 765 |

### 文字 API

預設 Python 3.14.4，未安裝 `regex`。健康檢查、固定對話重播、SSE 可拼回非串流文本並有 `[DONE]`、取消後下一筆與乾淨請求一致。`/v1/models` 回報預設 `max_context` 8192。官方 Tekken v15 樣式由產品掃描器處理，不依賴第三方 `regex`。

### 32k 與 1M

**32k 與 1M 未在此 SHA 重測。** 上一窗 `67f581f` 的 32k smoke 只作歷史對照，不寫成本輪通過。

## 4. 速度結論

同卡對標數字如下。產品路徑保持官方原生 BF16／MXFP4；Basalt 窗口讀 MXFP8 `.basalt` 包。兩條精度分開報。

- short8 decode：137.63 tok/s 對 216.95 tok/s。
- chat32 decode：138.53 tok/s 對 216.95 tok/s。
- mid512 prefill：7405.80 tok/s 對 7197.18 tok/s。產品這項已高於同窗 Basalt。
- retrieve8190 prefill：11126.36 tok/s 對 13693.98 tok/s。

先前產品口徑寫過：官方 BF16 路徑不必在量化格式不同時對上 Basalt MXFP8 包速度。產品路徑繼續走官方原生 BF16／MXFP4，不靠改回 MXFP8 過關。開發計畫仍要求同卡對標表齊全。本輪對標數字已齊，產品 decode 約 138，Basalt 約 217。**V1 不能宣稱完成。**

## 5. V1 是否完成

**V1 不能宣稱完成。** 原因是同窗 decode 約 138 tok/s，對上 Basalt 約 217 tok/s。

已核實：`c416726` 身分、第一次載入自動中間層、之後雜湊重用、KIR 映射與改檔拒絕、短生成、速度組、同窗 Basalt 基線、文字 API（預設 Python 3.14.4，無 `regex`）。

未滿足：產品 decode 進入同卡 Basalt 可用區間。32k 與 1M 未在此 SHA 重測。投機開啟組未測。Vision、工具、長文服務產品驗收、MTP 仍屬 V1.1。

其後才排圖文、工具、長文、MTP。產品路徑保持官方原生 BF16／MXFP4，再重跑本表。

## 6. 歷史凍結

### `67f581f`（2026-12-25 上一窗）

上一窗產品樹是 `67f581f`。當時第一次 `--check` 49.75 s；之後 `--check` 0.564 s；短 greedy decode 137.93 tok/s，VRAM 54562 MiB。文字 API 需安裝 `regex` 後才通過。執行期尚未依 KIR 紀錄重建載入索引。完整舊表曾記在本檔上一稿。

### 2026-12-24 合併前

下列數字來自合併前凍結樹，只作歷史對照。當時 `main` 仍是 `301f162`，產品樹是未合併 worktree。產品 decode 約 62 tok/s，KV 為 fp32，啟動閘尚未把第一次載入自動寫檔寫成現行契約。
