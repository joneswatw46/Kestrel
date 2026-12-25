# Kestrel 中間層

2026-12-24。本文件是現行 V1 契約。它不授權合併、發布，也不把執行期映射寫成已完成。舊 Native 文件 [`docs/engine-plan.md`](engine-plan.md)、[`docs/architecture.md`](architecture.md)、[`SUPPORTED_MODELS.md`](../SUPPORTED_MODELS.md) 只保留歷史證據，不再代表現行計畫。

中間層由三個檔組成：

| 檔 | 角色 |
| --- | --- |
| `model.lock` | 來源身分：repo、revision、七檔 SHA-256、工具與 inspector 雜湊、`ir_sha256`、抽樣形狀 |
| `model.kir` | 模型中間表示：逐張量格式、布局與尺度關係 |
| `execution.kplan` | 執行計畫：裝置、rank、kernel 名，以及自適應最佳化要選的執行設定 |

官方 Nano 是第一個必須走這三檔的產品模型。其後每一個量化 checkpoint 也走同一道閘。

## 1. 啟動必須先有三檔並核對，再上 GPU

從官方 Nano 起，產品啟動在配置 GPU、載入權重之前，必須具備並核對 `model.lock`、`model.kir`、`execution.kplan`。

**第一次載入：** 若這三檔尚不存在，引擎量測這份 checkpoint，寫入三檔，核對通過後才載入 GPU。正常第一次載入由引擎自動完成，使用者不必先跑 `tools/weights.py prepare`。該工具可保留為離線產出與核對手段。

**之後載入：** 讀取並核對既有三檔。錯版、雜湊不符、布局不符、未驗證副本，都在 GPU 載入前失敗。已存在的三檔若與當前 checkpoint 不符，保留原檔並失敗，不靜默改寫。三檔不完整時同樣失敗，不當成第一次載入去覆寫。

固定順序：

1. 讀官方或來源目錄，拒絕 `.basalt`。
2. 第一次載入且三檔不存在時：量測 checkpoint，寫入三檔。未知格式或布局對不上已實作路徑時，在 GPU 載入前失敗，且不寫出可通過的計畫。
3. 讀並核對三個中間層檔。
4. 先核身分與布局，再讓 `execution.kplan` 選執行設定。
5. 每一張量都有已實作格式，且布局路徑相符之後，才載入並推論。

只核七個官方檔名、或只核 KIR 雜湊，都不算通過這道閘。`model.lock` 必須被點名核對，不能省略。

三檔可以放在模型目錄，或放在 `KESTREL_CACHE`／`--cache` 指向的快取目錄。啟動核對的是這三檔的內容與來源雜湊，不是檔名所在位置。

## 2. 中間層與自適應最佳化是一對

中間層與自適應最佳化設定成對出現，順序固定：

1. **先核身分與布局。** `model.lock` 與 `model.kir` 決定這份 checkpoint 是誰、每張量是什麼格式、位元怎麼排。
2. **再選執行設定。** `execution.kplan` 依已核過的身分與布局，選擇這張卡、這個 rank、這條已實作路徑上的 kernel 與執行設定。

自適應最佳化不得在布局尚未核對時先挑 kernel，也不得為了套用現成 kernel 而改寫來源格式。V1 的 kplan 綁定官方 Nano 的原生路徑：SM120、TP1、rank 0、kernel `kestrel-basalt/mistral5/bf16-mxfp4`，以及 `restore=official.qscale_weight`。之後的自適應最佳化仍要先過同一對：布局先核，設定後選。

## 3. 中間層必須記錄的布局身分

同一格式名稱可以對應不同打包。中間層必須把下列項目寫成可核對的紀錄，不能只靠格式字串：

| 項目 | 要記下什麼 |
| --- | --- |
| 逐張量格式 | 每張量的 encoding、dtype、shape、shard、offset、size、配對尺度張量 |
| 權重／載入順序 | 宣告的載入順序、拼接順序（例如 Q\|K\|V、w1\|w2）、專家 id 順序。檔內 offset 只證明這份檔的放置，不能代替宣告順序 |
| packing | 群組長度、列主序或區塊布局、16-byte 來源塊與 17-byte 執行塊等實際打包 |
| nibble 順序 | 來源低半位先行或高半位先行；執行期若重排，也要記下重排後的順序 |
| 尺度放置 | 尺度是獨立張量、跟在 packed bytes 之後，還是放在區塊開頭 |
| 還原數學 | 例如官方投影：BF16 ÷ `qscale_weight`、E4M3 nearest-even、再乘回尺度、存 BF16。要記下是還原、保持 BF16，還是改寫成其他格式 |
| 專家 blob 布局 | 每層專家順序、每顆專家 `[w1 \| w2]`、區塊型別與位元組數 |

第一次載入的自動量測，以及離線 `prepare`，都可以抽樣檢查 nibble 與 E2M1，但抽樣通過不能代替把上述欄位寫進 KIR，也不能代替啟動時重讀這些欄位。

官方 Nano 來源上，目前產品路徑實際使用的布局如下。這些是來源與載入器的事實，必須進入中間層紀錄，啟動時再核對：

- 專家 MXFP4：每 32 個值一組；來源 packed 16 bytes，低 nibble 是偶數元素；`weight_scale` 是獨立 UE8M0 張量。
- 產品載入可把專家無損重排成 ggml 型 17-byte 塊：尺度在塊首，其後 16 bytes；塊內低 nibble 是元素 `j`，高 nibble 是元素 `j+16`。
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

之後的 NVFP4、EXL3 或其他量化 checkpoint 也可以是混合的。中間層必須逐張量記錄格式與布局。整模一個 `quant=NVFP4` 或 `quant=EXL3` 的標籤不夠。

## 5. 只支援已實作格式；未知或不符就整份拒絕

引擎只支援它已經實作的格式與布局路徑。

- 未知格式：整份 checkpoint 拒絕。
- 格式名稱已知，但布局與已實作路徑不符：整份 checkpoint 拒絕。
- 不得猜測 nibble 順序、尺度位置、packing、還原數學或專家 blob。
- 不得因為「看起來能載入、也能跑」就當成完整對應。

拒絕發生在 GPU 載入之前，且不得寫出可通過的 `execution.kplan`。部分張量對上、其餘張量靠預設值補上，不算通過。

## 6. 同名不同布局不是等價

兩個 checkpoint 即使都叫 MXFP4、BF16、NVFP4 或 EXL3，只要 packing、nibble 順序、尺度放置、還原數學、權重順序或專家 blob 不同，就是不同身分。

官方 Nano 這份釘死的七檔，目前仍可靠 SHA-256 擋住被改過的副本。這是快照身分，不是布局身分。之後別人做的同名量化，不能只靠格式名稱當成同一條載入路徑。

## 7. 依中間層紀錄映射，再跑推論

產品路徑的對應規則是：

1. 讀中間層紀錄。
2. 逐張量核對已實作格式與相符布局路徑。
3. 每一張量都通過之後，才依紀錄映射到對應 kernel 與載入路徑。
4. 然後才跑推論。

映射的輸入是中間層紀錄，不是檔名慣例，也不是「這個模型通常是 MXFP4」。任一張量缺少已實作格式，或布局路徑對不上，整份拒絕。

## 8. 官方 Nano 之後，中間層是閘門

官方 Nano 跑通之後，不同人做的量化模型可能不同：格式組合、混合方式、packing、nibble、尺度、還原與專家布局都可以不一樣。

中間層是這些後續 checkpoint 的閘門。沒有完整布局紀錄、或紀錄對不上已實作路徑的模型，不得進入 GPU 載入。V1 仍只驗官方 Nano；後續模型要另開驗收，不能因為 Nano 已過就自動放行。

## 9. 官方 Nano V1 仍是原生官方權重

官方 Nano V1 的產品權重仍是官方七檔：

- 直接讀官方原生目錄。
- 不用 `.basalt` 包。
- 不在載入時把 BF16 投影、GDP 或輸出頭改成 MXFP8。
- 專家保持 MXFP4 位元，允許無損重排。
- 投影按官方 `qscale_weight` 還原後再算，或走已宣告的 BF16 路徑。

`.basalt` 只留在同卡量測窗口，不當 Kestrel 產品格式。

## 10. 現況

下列狀態按 2026-12-24 倉庫核對。第一次載入自動產生中間層是現行要求。執行期依中間層紀錄做逐張量映射，**尚未完成**。自動第一次載入的程式也**仍在進行中**。

### 已有

- `tools/weights.py prepare` 能從官方七檔產出 `model.lock`、`model.kir`、`execution.kplan`。這是離線工具；正常第一次載入不得要求使用者先跑它。
- `model.kir` 目前寫入 `schema`、`content_id`、常數 `group_values=32`、常數 `nibble_order=low-first`，以及逐張量 `shard`、`dtype`、`shape`、`offset`、`size`、`scale`、`encoding`。
- `execution.kplan` 目前綁定 revision、SM120、TP1、rank 0、kernel 名、`restore=official.qscale_weight`、`values=native`、`mx_scales=CuTe-128x4`。
- Phase 1 離線測試能拒絕缺檔、錯版、雜湊不符與 `.basalt`。
- 官方 Nano 產品載入仍走原生 BF16／MXFP4，拒絕 `.basalt`，不做 MXFP8 改寫。

### 進行中

- 產品凍結樹 `/Users/jones/develop/Kestrel-sdsa-dump-86` 正在接入啟動閘：`kestrel` 啟動器、文字服務、`open_native` 在 GPU 載入前核對三檔、revision、七檔雜湊、SM120、rank 0、kernel 名。這道閘核的是身分與 kernel 名，還沒重讀布局欄位。目前缺三檔會在 GPU 前失敗；測試仍要求 `missing model.lock`。第一次載入自動量測、寫檔、核對後再上 GPU，尚未接入。
- `main`（`/Users/jones/develop/Kestrel`，`301f162`）的 `kestrel` 啟動器仍只核七個官方檔名並拒絕 `.basalt`，尚未讀三檔，也尚未在第一次載入時自動寫出中間層。

### 未完成

- 第一次載入自動產生中間層尚未落地。缺三檔時，現行產品路徑仍失敗，使用者若要先有三檔，仍得手動跑 `tools/weights.py prepare`。這不符合「正常第一次載入不要求使用者跑 prepare」。
- KIR 尚未記錄權重／載入順序、實測 packing、實測 nibble 順序、尺度放置、還原數學、專家 blob 布局。`nibble_order` 與 `group_values` 目前是寫死常數，不是對 checkpoint 量測後的身分。
- 啟動閘尚未把布局欄位當成通過條件。同名不同布局的後續 checkpoint，還不能靠中間層身分擋下。
- 執行期仍按官方張量名稱與寫死的 Nano 配方載入，**不是**依 KIR 紀錄做逐張量映射。不得把這條寫成已完成。
- NVFP4、EXL3 與其他新量化路徑尚未實作。
- 自適應最佳化尚未依已核對的布局，由 kplan 選擇執行設定。
- V1 速度條款未滿足，不得宣稱 V1 完成。見 [開發計畫](dev-plan.md) 與 [V1 支援聲明](v1-support.md)。

## 11. 相關文件

- [開發計畫](dev-plan.md)
- [V1 支援聲明](v1-support.md)
- [Basalt 0.11.0 盤點](basalt-011.md)
- 歷史 Native：[engine-plan.md](engine-plan.md)、[architecture.md](architecture.md)、[SUPPORTED_MODELS.md](../SUPPORTED_MODELS.md)
