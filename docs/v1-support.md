# Kestrel V1 支援聲明

2026-12-24。本聲明只承認本輪在 RTX5000 取鎖後實際跑過的組合。它不授權合併、發布或把 V1 標成完成。

## 1. 承認範圍

| 項目 | 本輪凍結值 |
| --- | --- |
| 硬體 | RTX PRO 5000 72GB Blackwell，SM120，TP1，單卡 |
| 功率上限 | 300.00 W（實測 `nvidia-smi`） |
| 驅動 | 595.71.05 |
| 主機 | Linux x86_64，主機角色 RTX5000 |
| 模型 | `mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07` |
| 產品權重 | 官方七檔，SHA-256 符合 `tests/sm120.sha256` |
| 產品路徑 | 官方目錄原生載入；拒絕 `.basalt`；載入日誌為 restored BF16 projections, MXFP4 experts, no MXFP8 rewrite |
| 精度 | 投影／GDP／輸出頭 BF16；專家 MXFP4；產品 KV 為 fp32 |
| 投機 | `--spec 0` |
| 服務 | 單路 Tekken 文字 API、串流、取消後下一筆乾淨 |

未跑過的組合不在本聲明內：其他 GPU、其他 revision、`.basalt` 產品啟動、載入期 MXFP8、Vision、工具呼叫、MTP、多路、Windows。

本輪凍結收據產生時，產品路徑尚未把「啟動必讀三檔」與「逐張量布局身分」寫成現行契約。現行契約見 [中間層](intermediate-layer.md)。下表雜湊只證明當時產出過這三檔，不證明布局紀錄或執行期映射已完成。官方 Nano V1 仍是原生官方權重，無 `.basalt`，無 MXFP8 改寫。

## 2. 凍結身分

| 物件 | SHA-256 / 版本 |
| --- | --- |
| 產品來源包（worktree，3163 檔，含 `text/engine.py` stderr drain） | `7aafca80ac0be297c943af56d50b4d090ad818983b448a1cc7412f230a2766f6` |
| 產品引擎 | `243190cd4910203df5b65ee6eef3527df2781e61ebb909d9962d6ac620c40eab` |
| 產品啟動器 `kestrel` | `15973aafb9a8102cf69cc536277d88e3ff4da51610b7c60d812a78f96ef9f575` |
| `text/engine.py` | `935fc76fc129dcaf5efa922f61a8f21048268e51516f7f940d8323c513f8ad17` |
| `model.lock` | `f7d8f067726b91011f04ac9c6036f40e17445f9932bda3bca52ff1729fa930a0` |
| `model.kir` | `977cc136c21e52924b0b496c6b7b7d269c1323c32f5363d4b2072573133e599d` |
| `execution.kplan` | `bddcae5b67634dd41f6e044410d4ad1383d8faf30334d60d6bcb5a499404532a` |
| kplan kernel | `kestrel-basalt/mistral5/bf16-mxfp4`，SM120，rank 0，TP1，revision `8b1fcd46…` |
| 未改 Basalt 0.11.0 來源包 | `b76cd2fb2acc4b44bbeb7e217575f411685b9080c7d4fcf137974a28a24adc05`，tag 提交 `14a54d72362ff3c92d15acc19fd3054cf20bc3b6` |
| 未改 Basalt 0.11.0 引擎 | `273841eb69d82659c4120f3e0ffc251a9c0512b36cee589ee363705ab48a0c77` |
| 既有轉換包（角色：existing converted `.basalt` pack） | `730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed`，59,214,119,861 bytes |
| `tests/bench/prompts.json` | `30917eb28de32a8320717e52b36a07af8b2f320a4a30635426c8fcc6519fc9a6` |
| short8 ids | `a3d155920857bb43311fc3926737a31bb05bd0881752b556b6eea38cc1defafc` |
| mid512 ids | `58bc33b8ac3c9c0b219706d1ae5c32b63ae87d35b533ce2c67250fccc8982d57` |
| chat32 ids | `81bb286aeacd673bf41c57bae8db541ddbb83ad61f770acb0ade737b3d11a109` |
| retrieve8190 ids | `4f6583776f59ba262df7aa769df0c1b8a02da51c9bce3200ced1c070999debb7` |
| Phase 2 提示 `1,42` / `1,42,42,1001` | 固定 ID，對凍結 `ref2-bf16.f32`／`ref-bf16.f32` |
| 工具鏈 | CUDA 13.2.86，GCC 13.4.0，CMake 3.31.10，Ninja 1.13.2 |

產品樹是 Mac worktree `344bafc` 加上未合併的 PR 95、PR 96，以及本機 `text/engine.py` stderr drain。`main` 仍是 `301f162`。PRs 86–96 未合併。舊 Basalt 自製配方與權重保留未刪。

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

## 3. 同版重跑收據

鎖窗：`2026-12-24T19:07:10+08:00` 至 `19:21:40+08:00`。收據目錄角色：RTX5000 `~/.kestrel/p5-v1-freeze`。結束後 GPU `17 MiB / 0%`，鎖空閒。未重跑 CPU full-trunk。

### Phase 2 短前綴

凍結 ref，詞表寬 262144，`atol=rtol=2e-3`。

| 提示 | top-1 | 全詞表超界 | 結果 |
| --- | --- | --- | --- |
| `1,42` | 1035 / 1010 | 0 / 0 | 通過 |
| `1,42,42,1001` | 1035 / 1010 / 2142 / 1266 | 0 / 0 / 0 / 0 | 通過 |

2／4 token 串行 replay 逐位一致；`4[:2]` 與 2-token 一致；4-token batch 末列與 serial 第 4 列一致。專家 512/512 在 VRAM，TIER 100% VRAM、0% CPU。

### Phase 3 生成

short8，greedy 64 出，`--spec 0`，產品路徑，無 `--diag-serial-prompt`。cold／warm／replay／reset 的 64 個輸出 ID 完全一致，stdout SHA-256 `dfe48f8e26fb9070…`。暖啟：batched prefill 7 token / 75 ms → 93.3 tok/s；prompt 92 ms；decode 64 token / 1026 ms → 62.4 tok/s。512 入：prefill 105.7 tok/s，decode 62.1 tok/s。高於舊 Native 慢速線，低於同卡 Basalt。

### Phase 4 對話

固定對話重播一致；SSE 可拼回非串流文本並有 `[DONE]`；取消後下一筆與乾淨請求一致。載入仍走官方 BF16／MXFP4，無 MXFP8 rewrite。服務就緒顯存 54534 MiB。

## 4. 同卡 Basalt 對標

同一張 RTX PRO 5000、300 W、greedy、`--spec 0`、64 出。每案先正確性，再取 3 次中位數。Decode 用引擎 `N tokens in M ms`，即 `N/M`，與先前 Phase 3 口徑相同。Prefill 用引擎 batched prefill 新處理 token／時間。Prompt ms 是引擎從預填開始到首詞的時間。一擊 CLI 的客戶端 TTFT 含載入，約 14–15 s，不拿來當引擎 TTFT。

兩條路徑精度不同，分開報：

- 未改 Basalt 0.11.0：既有轉換 `.basalt` 包，權重上卡 4.20 GiB，fp8 KV。
- Kestrel 產品：官方原生目錄，權重上卡 7.81 GiB，fp32 KV，BF16 投影。

未改核心與產品核心沒有在同一 `.basalt` 包上對跑。產品路徑拒絕包檔。

| 工況 | 未改 0.11.0 prefill tok/s | 產品 prefill tok/s | 未改 decode tok/s | 產品 decode tok/s | 未改 prompt ms | 產品 prompt ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short8（8 入） | 304.3 | 93.3 | 216.9 | 62.3 | 27 | 92 |
| mid512（512 入） | 7197.2 | 106.9 | 216.2 | 62.0 | 92 | 4800 |
| chat32（32 入） | 911.8 | 95.7 | 216.9 | 62.2 | 39 | 340 |
| retrieve8190（8190 入） | 13671.1 | 102.4 | 209.2 | 60.5 | 622 | 80027 |

retrieve8190 兩條路徑的第一個生成 ID 都是 `6309`，與凍結題答案一致。short8 兩條路徑前 8 個輸出 ID 同為 `1266, 1035, 1032, 1049, 1046, 1049, 1046, 1049`。

| 顯存峰值 | short8 | retrieve8190 |
| --- | ---: | ---: |
| 產品 | 54500 MiB | 60584 MiB |
| 未改 0.11.0 | 51160 MiB | 52338 MiB |

產品 8190 窗峰值功耗 309.59 W，高於 300 W 上限讀值；其餘窗峰值功耗低於或接近上限。功率上限全程 300 W。

## 5. 速度結論

Kestrel 產品路徑比同卡未改 Basalt 0.11.0 慢。

- short8 decode：62.3 tok/s 對 216.9 tok/s。
- mid512 prefill：106.9 tok/s 對 7197.2 tok/s。
- retrieve8190 prompt：80027 ms 對 622 ms。

產品速度高於舊 Native 約 25 tok/s decode 的慢速線，但沒有進入 Basalt 的可用區間。開發計畫要求：產品 Decode、Prefill、TTFT 都要進入 Basalt 可用區間；BF16 路徑若明顯慢，先修 BF16／MXFP4 kernel，不靠改回 MXFP8 過關。本輪對標數字已齊，速度條款未滿足。

## 6. V1 是否完成

**V1 不能宣稱完成。**

已核實：凍結身分、同版 Phase 2／3／4 重跑、同卡未改 Basalt 0.11.0 基線、同卡產品基線。

未滿足：產品速度進入同卡 Basalt 可用區間。投機開啟組未測。同包引擎對照未跑。Vision、工具、長文服務、MTP 仍屬 V1.1。

其後才排圖文、工具、長文、MTP。先修產品 BF16／MXFP4 速度，再重跑本表。
