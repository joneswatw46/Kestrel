# Kestrel 中間層

2026-12-25。本文件是現行 V1 契約，對齊已合併的 `origin/main` `c416726fcbaa14f755f5bf35c40a9234bfb586af`，以及 RTX5000 收據目錄角色 `v1-retest-c416726`。它不授權合併、發布，也不把 V1 標成完成。舊 Native 文件 [`docs/engine-plan.md`](engine-plan.md)、[`docs/architecture.md`](architecture.md)、[`SUPPORTED_MODELS.md`](../SUPPORTED_MODELS.md) 只保留歷史證據。

中間層由三個計畫檔組成，外加一份雜湊收據：

| 檔 | 角色 |
| --- | --- |
| `model.lock` | 來源身分：repo、revision、七檔 SHA-256、`ir_sha256`、抽樣形狀 |
| `model.kir` | 模型中間表示：逐張量格式、布局身分、來源順序與載入順序 |
| `execution.kplan` | 執行計畫：SM120、TP1、rank 0、kernel 名、布局身分，以及與布局成對的 defaults |
| `hash.receipt` | 七檔雜湊與檔案身分（dev、ino、size、mtime、ctime）。之後載入在身分未變時重用雜湊。它不是三檔之一；缺收據時仍可核對三檔，只是要重算七檔雜湊 |

官方 Nano 是第一個必須走這道閘的產品模型。其後每一個量化 checkpoint 也走同一道閘。V1 產品路徑目前只接受官方 Nano 七檔目錄。

## 1. 第一次載入自動產生；之後載入只核對

從官方 Nano 起，產品啟動在配置 GPU、載入權重之前，必須具備並核對 `model.lock`、`model.kir`、`execution.kplan`。

**第一次載入：** 若這三檔都不存在，引擎量測這份 checkpoint，寫入三檔，核對通過後才載入 GPU。正常第一次載入由引擎自動完成，使用者不必先跑 `tools/weights.py prepare`。該工具可保留為離線產出與核對手段。`c416726` 在 RTX5000 上，空快取第一次 `--check` 牆鐘 **49.40 s**，寫出 lock／kir／kplan／`hash.receipt`。

**之後載入：** 讀取並核對既有三檔。錯版、雜湊不符、布局不符、未驗證副本，都在 GPU 載入前失敗。已存在的三檔若與當前 checkpoint 不符，保留原檔並失敗，不靜默改寫。三檔不完整時同樣失敗，不當成第一次載入去覆寫。同一 SHA 上，之後 `--check` 牆鐘 **0.614 s**，並重用 `hash.receipt`。

固定順序：

1. 讀官方或來源目錄，拒絕 `.basalt`。
2. 第一次載入且三檔都不存在時：量測 checkpoint，寫入三檔。未知格式或布局對不上已實作路徑時，在 GPU 載入前失敗，且不寫出可通過的計畫。
3. 讀並核對三個中間層檔與布局身分。
4. 先核身分與布局，再讀 `execution.kplan` 的 defaults。
5. 每一張量都有已實作格式，且布局路徑相符之後，才依 KIR 紀錄映射張量並載入推論。

只核七個官方檔名、或只核 KIR 雜湊，都不算通過這道閘。`model.lock` 必須被點名核對。

三檔可以放在模型目錄，或放在 `KESTREL_CACHE`／`--cache` 指向的快取目錄。啟動核對的是這三檔的內容與來源雜湊，不是檔名所在位置。模型目錄唯讀且未給可寫快取時，第一次載入失敗。

## 2. 中間層與自適應最佳化是一對

中間層與自適應最佳化設定成對出現，順序固定：

1. **先核身分與布局。** `model.lock` 與 `model.kir` 決定這份 checkpoint 是誰、每張量是什麼格式、位元怎麼排。
2. **再選執行設定。** `execution.kplan` 依已核過的身分與布局，記錄這張卡、這個 rank、這條已實作路徑上的 kernel 與 defaults。

自適應最佳化不得在布局尚未核對時先挑 kernel，也不得為了套用現成 kernel 而改寫來源格式。

`c416726` 上，kplan 綁定官方 Nano 的原生路徑：SM120、TP1、rank 0、kernel `kestrel-basalt/mistral5/bf16-mxfp4`、`restore=official.qscale_weight`、`values=native`、`rewrite=none`。`src/plan.hpp` 寫明：核對之後讀 kplan defaults，**沒有完整 autotuner**。之後的自適應最佳化仍要先過同一對：布局先核，設定後選。

## 3. 中間層必須記錄的布局身分

同一格式名稱可以對應不同打包。中間層必須把下列項目寫成可核對的紀錄，不能只靠格式字串。`c416726` 的 `tools/layout.py` 會在第一次載入時量測並寫入 `layout` 與 `layout_id`；啟動閘重讀這些欄位。

| 項目 | 要記下什麼 | `c416726` 怎麼量 |
| --- | --- | --- |
| 逐張量格式 | 每張量的 encoding、dtype、shape、shard、offset、size、配對尺度、`layout_path` | 掃官方七檔張量清單後逐張量綁定 |
| 權重／載入順序 | `source_order`（分片 header 出現順序）、`load_order`、拼接順序、專家角色順序 | header 順序與 `params.json` 層型推得 |
| packing | 群組長度、軸、sidecar 尺度、執行期 17-byte 專家塊 | 由權重／尺度形狀推群組；專家塊欄位寫入引擎已實作的 ggml 17-byte 打包 |
| nibble 順序 | 來源配對：`low-nibble-even` 或 `high-nibble-even` | 見下方量測邊界 |
| 尺度放置 | MXFP4 `weight_scale`、投影 `qscale_weight` 為獨立張量 | 名稱與形狀核對為 sidecar |
| 還原數學 | 官方投影：BF16 ÷ `qscale_weight`、E4M3、再乘回尺度、存 BF16 | `params.json` 宣告 `fp8_e4m3`、BLOCK，且群組與尺度形狀一致 |
| 專家 blob 布局 | 每層專家、每顆 `[w1 \| w2]`、17-byte 塊、尺度在塊首、塊內 ggml-split nibble | 角色出現順序從張量名量測；塊幾何寫入引擎打包契約 |

第一次載入會抽樣第一個 MXFP4 張量的第一組 packed bytes 與一個尺度，分別用兩種 nibble 配對解碼，把兩份 digest 寫進 `pairing_probe`。選用的配對規則是：`params.json` 若宣告 nibble 配對就用宣告值，否則用 `low-nibble-even`。探針證明兩種配對解出的值不同，**不會**在未宣告時改選另一種配對。抽樣通過不能代替把布局欄位寫進 KIR，也不能代替啟動時重讀這些欄位。

官方 Nano 來源上，目前產品路徑實際使用的布局如下：

- 專家 MXFP4：每 32 個值一組；來源 packed 16 bytes；官方路徑低 nibble 是偶數元素；`weight_scale` 是獨立 UE8M0 張量。
- 產品載入把專家無損重排成 ggml 型 17-byte 塊：尺度在塊首，其後 16 bytes；塊內低 nibble 是元素 `j`，高 nibble 是元素 `j+16`。高 nibble 來源走 `remap-mxfp4-high-nibble`，載入時重排 nibble。
- 投影：BF16 權重加獨立 FP32 `qscale_weight`，block 32。還原契約沿用 `scaled()`：除以尺度、收到 E4M3、乘回尺度，再以 BF16 存放。
- 專家 blob：每個 MoE 層依專家 `0..n-1`，每顆 `[w1 | w2]`。

## 4. 混合量化以張量為單位

混合量化是逐張量的，不是整份模型共用一個格式名。

官方 Nano 本身就是混合量化：

| 部位 | 官方來源 |
| --- | --- |
| 路由專家 | MXFP4-E2M1 加 UE8M0 `weight_scale` |
| 投影、共享專家、dense FFN、注意力、indexer、MTP 投影 | BF16 權重加 FP32 `qscale_weight` |
| GDP、輸出頭 | BF16 |
| 嵌入、路由、norm、卷積 | 維持來源型別 |

`c416726` 把每個張量的 `format`、`encoding`、`layout_path` 寫進 KIR 的 `tensors` 與 `layout.tensor_formats`，並要求 kplan 的同一份 inventory 相符。整模一個 `quant=NVFP4` 或 `quant=EXL3` 的標籤不夠。之後的 NVFP4、EXL3 或其他量化 checkpoint 也可以是混合的。

## 5. 只支援已實作格式；未知或不符就整份拒絕

引擎只支援它已經實作的格式與布局路徑。`c416726` 的已實作格式是：

| 格式 | 布局路徑 |
| --- | --- |
| `MXFP4-E2M1` | `mxfp4-adjacent-sidecar`；高 nibble 來源為 `mxfp4-adjacent-sidecar-high-nibble` |
| `BF16+FP8-qscale` | `qscale-restore-bf16` |
| `BF16` | `bf16-native` |
| `F32` | `f32-native` |
| `UE8M0` | `ue8m0-sidecar` |
| `F32-pow2` | `f32-pow2-sidecar` |

- 未知格式：整份 checkpoint 拒絕。`nvfp4`、`exl3`、`mxfp8` 等標記會在量測階段被認成未知格式。`load_kir_tensors` 讀到未知格式時同樣失敗。
- 格式名稱已知，但布局與已實作路徑不符：整份 checkpoint 拒絕。
- KIR 紀錄與官方分片的 shard、dtype、shape、offset、size 對不上：整份拒絕。
- 不得猜測 nibble 順序、尺度位置、packing、還原數學或專家 blob。
- 不得因為「看起來能載入、也能跑」就當成完整對應。

拒絕發生在 GPU 載入之前，且不得寫出可通過的 `execution.kplan`。部分張量對上、其餘張量靠預設值補上，不算通過。混合 checkpoint 若缺少 MXFP4 專家，或缺少 BF16／`BF16+FP8-qscale` 張量，也整份拒絕。

## 6. 同名不同布局不是等價

兩個 checkpoint 即使都叫 MXFP4、BF16、NVFP4 或 EXL3，只要 packing、nibble 順序、尺度放置、還原數學、權重順序或專家 blob 不同，就是不同身分。

官方 Nano 這份釘死的七檔，目前仍可靠 SHA-256 擋住被改過的副本。這是快照身分，不是布局身分。之後別人做的同名量化，不能只靠格式名稱當成同一條載入路徑。產品閘 `pin_official` 仍要求七檔雜湊符合 `tests/sm120.sha256`。

## 7. 依中間層紀錄映射，再跑推論

產品路徑的對應規則是：

1. 讀中間層紀錄。
2. 逐張量核對已實作格式與相符布局路徑。
3. 每一張量都通過之後，才依 KIR 紀錄映射張量。
4. 然後才跑推論。

`c416726` **已經**在 GPU 前核對逐張量格式與布局身分，並由 KIR／kplan 選出映射名、nibble 配對、是否重排 nibble、群組長度、來源順序、拼接來源與專家角色。`open_native` 會呼叫 `load_layout_mapping`，再呼叫 `load_kir_tensors` 與 `map_kir_tensors`。執行期載入索引改由 `model.kir` 的逐張量紀錄建成：每張量的 shard、dtype、shape、offset、size 取自 KIR，並先與官方分片核對。未知格式、缺欄、inventory 不符、或 KIR 與 live 分片 mismatch，都在 GPU 前失敗。專家快取鍵也綁這份映射。

`c416726` 收據：KIR 含 60861 張量；改過的 `model.kir` 在 GPU 前記下 `hash mismatch: model.kir`，顯存維持空閒讀值，且沒有 native BF16 載入。

配方組裝仍使用官方 Nano 張量名，例如 `layers.{n}.attention.wq.weight`、`layers.{n}.experts.{e}.w1.weight`、`tok_embeddings.weight`。`load_order` 會被讀入 mapping，載入迴圈仍按寫死的官方層配方走，沒有改成依 `load_order` 逐項取張量。官方 Nano 以外的張量命名，即使格式相同，目前也進不了這條載入器。這不是「只靠 KIR 張量名、不依賴官方 Nano 名稱」的通用載入器。

映射的輸入必須是中間層紀錄。任一張量缺少已實作格式，或布局路徑對不上，整份拒絕。

## 8. 官方 Nano 之後，中間層是閘門

官方 Nano 跑通之後，不同人做的量化模型可能不同：格式組合、混合方式、packing、nibble、尺度、還原與專家布局都可以不一樣。

中間層是這些後續 checkpoint 的閘門。沒有完整布局紀錄、或紀錄對不上已實作路徑的模型，不得進入 GPU 載入。V1 仍只驗官方 Nano；後續模型要另開驗收，不能因為 Nano 已過就自動放行。現行 `open_native` 還要求目錄是官方七檔，非官方目錄會在讀計畫前被拒。

## 9. 官方 Nano V1 仍是原生官方權重

官方 Nano 的來源權重仍是官方七檔。轉換後的產品格式是獨立 `.kestrel` 包，見 [`.kestrel` 格式](kestrel-format.md)。來源目錄規則仍是：

- 直接讀官方原生目錄。
- 不用 `.basalt` 包。
- 不在載入時把 BF16 投影、GDP 或輸出頭改成 MXFP8。
- 專家保持 MXFP4 位元，允許無損重排。
- 投影按官方 `qscale_weight` 還原後再以 BF16 計算。

`.basalt` 只留在同卡量測窗口，不當 Kestrel 產品格式。`c416726` 短生成日誌為：`restored BF16 projections, MXFP4 experts, no MXFP8 rewrite`。同一次執行的計算路徑是 BF16 GEMM、**FP8 KV**、q8_1 window experts、W4A8 prompt experts。產品路徑保持這條官方原生 BF16／MXFP4，不為了對上 Basalt MXFP8 包而改寫。

## 10. 現況（`c416726`）

下列狀態按 2026-12-25 對已合併程式與 RTX5000 收據核對。第一次載入自動產生中間層**已經落地**。啟動閘會重讀布局欄位與逐張量格式。執行期**依 `model.kir` 紀錄映射張量**，未知格式或不符在 GPU 前拒絕。

### 已有

- 產品啟動器 `kestrel`、文字服務、`open_native` 在 GPU 前呼叫 `ensure_startup_plan` 與 `verify_startup_plan`。
- 三檔都不存在時，第一次載入自動量測並寫出 `model.lock`、`model.kir`、`execution.kplan`，核對後寫 `hash.receipt`。正常第一次載入不要求使用者先跑 `tools/weights.py prepare`。
- 之後載入只核對既有三檔。不完整快取在 GPU 前失敗，且不改寫已有檔。不可寫快取失敗，且不寫出計畫。
- KIR 寫入 `schema`、`content_id`、量測後的 `group_values` 與 `nibble_order`、`layout`、`layout_id`、`source_order`、`load_order`，以及逐張量格式。
- kplan 綁定 revision、SM120、TP1、rank 0、kernel 名、mapping、同一份 layout，以及 defaults。
- 未知格式、布局不符、錯版、雜湊不符、`.basalt` 會被拒絕。
- 執行期從 KIR 紀錄映射張量位置。改過的 `model.kir` 在 GPU 前失敗。
- 官方 Nano 產品載入走原生 BF16／MXFP4，拒絕 `.basalt`，不做 MXFP8 改寫。
- RTX5000 上 `c416726`：第一次 `--check` 49.40 s；之後 `--check` 0.614 s；之後短生成 20.48 s。

### 仍缺

- 配方組裝仍按官方 Nano 張量名。`load_order` 已記錄、已讀入，尚未成為載入迴圈的驅動順序。這還不是不依賴官方 Nano 名稱的通用載入器。
- nibble 配對在 `params.json` 未宣告時預設 `low-nibble-even`；探針只記錄兩種解碼 digest。
- 專家 17-byte 塊幾何是引擎打包契約，由量測器寫入，不是從已打包的專家 blob 反推。
- NVFP4、EXL3 與其他新量化路徑尚未實作。
- 自適應最佳化尚未做成完整 autotuner；目前只核對並讀取 kplan defaults。
- 非官方七檔目錄不能走產品 `open_native`。
- V1 速度條款未滿足：同窗產品 decode 約 138 tok/s，同卡 Basalt 0.11.0 約 217 tok/s。不得宣稱 V1 完成。見 [開發計畫](dev-plan.md)、[V1 架構](v1-architecture.md) 與 [V1 支援聲明](v1-support.md)。

### 歷史（2026-12-25，`67f581f`）

`67f581f` 已落地第一次載入自動寫檔，啟動閘會重讀布局身分與逐張量格式，並依 KIR／kplan 選擇映射。當時執行期載入仍按官方 Nano 張量名組配方，尚未依 KIR 紀錄重建載入索引。那些句子只描述 `67f581f` 狀態。

### 歷史（2026-12-24，合併前）

合併前的 `main` `301f162` 啟動器只核七個官方檔名。當時凍結樹缺三檔會失敗，第一次載入自動寫檔尚未接入產品路徑。KIR 的 `nibble_order` 與 `group_values` 曾是寫死常數。那些句子只描述合併前狀態。

## 11. 相關文件

- [V1 架構](v1-architecture.md)
- [開發計畫](dev-plan.md)
- [V1 支援聲明](v1-support.md)
- [Basalt 0.11.0 盤點](basalt-011.md)
- 歷史 Native：[engine-plan.md](engine-plan.md)、[architecture.md](architecture.md)、[SUPPORTED_MODELS.md](../SUPPORTED_MODELS.md)
