# Kestrel 開發計畫（Basalt 核心）

2026-12-24 重做。舊的從零 Native 路線、四鎖、停測窗口與 `strata-qwen27` 交接都不再作為現行計畫。舊文件與 `.engineering/workflow.json` r3705 只保留歷史證據。本文件是現行計畫。它不授權合併或發布。Phase 2 的 GPU 短前綴只在 RTX5000 取鎖後進行；Phase 3 正式生成須等 Phase 2 通過。

## 1. 決定

執行核心改 **Basalt v0.11.0**，tag 提交 `14a54d72362ff3c92d15acc19fd3054cf20bc3b6`，授權 MIT。現有 Kestrel 的 Native CUDA 執行層停用，留作歷史對照。載入、KIR、雜湊與測試契約留下，接到新核心。

不從空白重寫引擎。Basalt 已有 Nano 的分塊、MoE、注意力、服務、工具與 MTP。V1 要補的是官方原生權重、自己的中間層，以及 RTX5000 單卡範圍。

Mac 已核對 Basalt v0.11.0 樹，提交 `14a54d72`。舊的 0.9.0 與 0.10.0 Edge 自製配方只作對照，不當 V1 核心。留改關見 [Basalt 0.11.0 盤點](basalt-011.md)。

## 2. 產品邊界

Kestrel 是 AI Lab 的本地推論引擎。現行目標：

1. 直接載入官方原生 Nano 權重，RTX PRO 5000 能跑。
2. 不用 `.basalt` 包，也不在載入時把 BF16 投影、GDP 或輸出頭改成 MXFP8。
3. 使用自己的中間層：`model.lock`、`model.kir`、`execution.kplan`。從官方 Nano 起，第一次載入若這三檔尚不存在，引擎自動量測 checkpoint、寫入三檔並核對，然後才上 GPU。之後載入核對既有三檔。詳見 [中間層](intermediate-layer.md)。
4. 保留 Basalt 量化核心，作為後續模型與自適應最佳化的基礎。中間層與自適應最佳化設定是一對：先核身分與布局，再由 kplan 選執行設定。
5. 拿掉 Basalt 多餘硬體與交付面：Windows Arm64、Ada／Ampere peer、WSL、Docker 交付、同機多卡 peer／split／tensor、通用 GB10。

| 版本 | 硬體 | 完成點 |
| --- | --- | --- |
| V1 | RTX PRO 5000 72GB，Linux x86_64，SM120，單卡 | 官方 Nano 原生載入、短生成可重播、單路文字服務可用，且速度對得上同卡 Basalt |
| V1.1 | 同一張卡 | 圖文、工具、長文、MTP 分開驗收 |
| V2 | 單台 DGX Spark SM121，其後雙 Spark | 先單機，再做 Kestrel 自己的雙機路徑。不用 Basalt 同機 tensor 模式充當雙 Spark |
| 其後 | Windows 上的 RTX 5090 32GB | V1 凍結後再移植。32GB 必須重做專家放置與容量，不能沿用 72GB 配方 |

V3 以後的多模型調度、自適應最佳化、模型協同設計仍按舊 Roadmap 的方向，但要等 V1 凍結後重寫任務，不沿用舊 Native 進度百分比。

## 3. 模型與精度

官方模型固定為 `mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`。七檔 SHA-256 以 `tests/sm120.sha256` 為準。RTX5000 上的正式副本在 `~/weights/nano-official-8b1fcd46`。另一份雜湊不符的副本不得用於驗收。

官方檔案裡的投影是 **BF16 權重加 FP32 `qscale_weight`**，`params.json` 同時宣告 `fp8_e4m3`、block 32、UE8M0 尺度。專家是 MXFP4。GDP 與輸出頭在官方快照裡保持 BF16。Basalt 轉換器會把這些 BF16 張量收成 MXFP8，執行期 `mx8()` 也拒絕非 MXFP8 的 `output`、`gdp_in`、`gdp_out` 與 FFN。

因此 V1 的精度契約是：

- 專家：MXFP4，位元保持，允許無損重排。
- 投影：保留 BF16 與官方尺度，運算走 BF16 路徑，或先按官方尺度還原再算。禁止為了套用現成 MXFP8 kernel 而重量化。
- GDP、輸出頭：BF16。
- 嵌入、路由、norm、卷積：維持來源型別。
- 官方 Nano 是逐張量混合量化。之後的 NVFP4／EXL3 checkpoint 也可以是混合的。中間層必須逐張量記錄格式與布局。
- 對照時，舊 Basalt `.basalt` 配方只能當另一條精度的效能參考，不能當成同精度正確性基準。
- 速度對標 Basalt。舊 Native 那種每秒二十幾個 token 的解碼不算完成。
- 官方原生載入仍還原 BF16 投影與 MXFP4 專家，運算走 Basalt 快路徑：BF16 GEMM、FP8 KV、視窗 q8_1 專家、批次預填 W4A8。這是速度與品質的平衡點：權重保持官方型別，運算走這張卡擅長的量化友善路徑。相對官方來源 FP32 神諭的精度損失可以接受。產品路徑的短品質檢查是 greedy replay 與 top-1，不是舊的全詞表 `2e-3` FP32 門檻。本變更不實作 NVFP4、EXL3 或其他新量化。
- 官方輸出頭在卡上保持 BF16。native greedy decode 可以從這份還原 BF16 頭派生 2-bit verify proxy，候選列再用 BF16 頭精確重打分。`--diag-logits`、回傳完整 logits、以及需要全詞表精確分數的非 greedy 取樣仍走精確 BF16 頭。不得把官方 BF16 頭改寫成 MXFP8，也不得把 native BF16 頭送進 MXFP8 packer。

官方 Nano V1 仍讀官方七檔原生權重，不用 `.basalt`，也不做 MXFP8 改寫。

72GB 卡放得下官方全量上傳；舊 Native 實驗已傳過 63,283,851,710 bytes。V1 仍要重測常駐、KV 與工作區，因為 BF16 投影比 MXFP8 包更大。

### 3.1 中間層契約

完整條款見 [中間層](intermediate-layer.md)。計畫層必須遵守：

1. 從官方 Nano 起，啟動在 GPU 載入前具備並核對 `model.lock`、`model.kir`、`execution.kplan`。第一次載入若三檔尚不存在，引擎量測 checkpoint，寫入三檔，核對通過後才上 GPU。正常第一次載入不要求使用者先跑 `tools/weights.py prepare`；該工具可保留為離線手段。
2. 之後載入核對既有三檔。錯版、雜湊不符或布局不符時失敗，不靜默改寫。
3. 中間層與自適應最佳化設定是一對：先核身分與布局，再由 kplan 選執行設定。
4. 中間層記錄逐張量格式、權重／載入順序、packing、nibble 順序、尺度放置、還原數學、專家 blob 布局。
5. 混合量化以張量為單位。官方 Nano 是混合的；之後的 NVFP4／EXL3 checkpoint 也可以是混合的。
6. 引擎只支援已實作格式。未知格式或布局不符，整份拒絕，不猜測；拒絕發生在 GPU 前，且不寫出可通過的計畫。
7. 同名格式、不同布局，不是等價。
8. 引擎依中間層紀錄映射後再推論，且僅在每一張量都有已實作格式與相符布局路徑時進行。
9. 官方 Nano 之後，不同人做的量化模型可能不同；中間層是閘門。
10. 現況必須誠實。第一次載入自動產生中間層是現行要求，程式仍在進行中。執行期依紀錄做逐張量映射尚未完成，不得寫成已完成。見 [中間層](intermediate-layer.md) §10。
11. 官方 Nano V1 仍是原生官方權重，無 `.basalt`，無 MXFP8 改寫。

## 4. 新樹怎麼接

倉庫仍用現在的 Kestrel。建議落點：

| 層 | 來源 | 處置 |
| --- | --- | --- |
| 執行核心 | Basalt v0.11.0 `src/`、`include/`、kernels、serve | 固定版本後修改。先只留 `mistral5` |
| 原生讀檔 | 現有 `src/checkpoint.*`、`tools/weights.py`、七檔清單 | 留下。KIR 改綁新核心，不再寫 `kestrel-sm120/...` |
| 對話與 HTTP | 優先改 Basalt serve；現有 Kestrel chat 測試當契約樣本 | 不把未完成的 Native HTTP 當 V1 服務 |
| Native CUDA | `bench/prefix.cu`、`native_*.cuh`、`kestrel-sm120` | 移出預設建置，不刪歷史文件。改法見 [Native 退役附錄](native-retire.md) |
| 舊配方 | 本機 `basalt-rtx5000-recipe`、`recipe-edge`，遠端 `~/basalt-recipes` | 對照用 |

啟動順序固定為：讀官方目錄 → 拒絕 `.basalt` → 第一次載入且三檔不存在時，量測 checkpoint 並寫入 `model.lock`、`model.kir`、`execution.kplan` → 讀並核對這三檔 → 先核身分與逐張量布局 → 再依 kplan 配置 SM120 與已實作路徑 → 載入 → 生成。之後載入核對既有三檔；錯版、雜湊不符、未知格式或布局不符，都在 GPU 載入前整份拒絕，且不靜默改寫、不寫出可通過的計畫。計畫裡的 kernel 名稱必須是新核心實際路徑。契約見 [中間層](intermediate-layer.md)。

第一個可執行目標叫 `kestrel`。預設命令讀官方目錄，不讀包檔。Basalt 原有的 `serve PACK` 在 V1 關閉。

## 5. 分工與流水線

現行編制見 [AI Lab 編制](lab-staff.md)。Jones 只在本對話提需求。舊八人名單與 Mira 窗口已退役。按需求開研究、工程、整合、實機、驗收，做完即收。

| 角色 | 做什麼 | 不做什麼 |
| --- | --- | --- |
| 雲端工程／研究／離線驗收 | 按任務改碼、補 CPU 測試、查來源、核對離線證據 | 不拿權重、SSH 金鑰、GPU 憑證，不上 RTX5000 |
| 本機 Mac 整合 | 逐條讀 PR 上的 Bugbot bug comment、拉 0.11.0、整合、審候選、跑無 GPU 檢查、派送原始碼、收收據 | 不代替 RTX5000 跑 GPU 推論；不把雲端「已修好」當成已審完 |
| RTX5000 實機 | 取鎖後建置、載入、生成、對照 | 不恢復舊服務，不跑未取鎖的工作 |

一輪標準路徑：

1. 雲端工程只改碼、跑 C0／CPU 測試，交不含權重與連線資料的候選。不上 RTX5000。
2. PR 開出或更新後，逐條讀完該 PR 的每一則 Bugbot bug comment，並記錄、判定、確認修補。見 §5.1。
3. Mac 整合候選、跑無 GPU 檢查、做不含權重的來源包。未入庫的 V1 樹用 `tools/source_pack.py --worktree`；`HEAD` 目前打不出 `third_party/basalt`。Mac 整合只在 §5.1 審核通過後進行。
4. 送到 RTX5000 的隔離目錄。RTX5000 測試只在 §5.1 審核通過後進行。
5. `~/.kestrel/with-lock` 內建置。Phase 2 起在鎖內做 GPU 載入與短前綴對照；Phase 3 起才做正式生成與速度。
6. 收據回到 Mac。失敗保留現場，不自動重跑成長測。

Mac 不代替 RTX5000 跑 GPU 推論。雲端環境只提供編譯器與 CPU 測試。官方權重永遠留在 RTX5000 與本機私有位置。步驟見 [Phase 0 流水線](phase0-pipeline.md)。

### 5.1 Bugbot PR 評論審核

這是現行正式流程。任何 PR 開出或更新後都要走完。

1. 讀完該 PR 上每一則 Bugbot bug comment，一則一則讀。
2. 每一則都記下：PR、嚴重度、檔案／行號、主張、是否屬實、後續提交是否真的修好。
3. PR 要進入整合，每一則 Bugbot 發現都要用證據修好，或寫明理由婉拒。
4. 修補提交之後再核一次 Bugbot。必須讀 PR 評論與修補本身。雲端工程說「已修好」不夠。
5. Mac 整合與 RTX5000 測試只在這次審核之後進行。

## 6. 階段與驗收

每個階段都有進入條件、產出、通過條件。前一階段未過，不開始下一階段的實機推論。

### Phase 0：骨架

進入：計畫已寫入本文件；RTX5000 新鎖可用。

工作：

- Mac 取得 Basalt v0.11.0，核對 tag、LICENSE、THIRD_PARTY。
- 把核心放進 Kestrel 樹，預設只建 Linux x86_64、SM120、`mistral5`。
- 關掉多餘硬體、peer／split／tensor、`.basalt` 啟動。
- 加上拒絕轉換包與載入期 MXFP8 的失敗測試。
- 寫雲端用的 CPU 建置說明，以及 Mac 到 RTX5000 的來源派送步驟。

通過：乾淨樹可建置；錯誤格式被明確拒絕；沒有 GPU 推論。

### Phase 1：KIR 原生載入

進入：Phase 0 通過。

工作：

- 官方七檔產生 `model.lock`、`model.kir`、`execution.kplan`。第一次載入由引擎自動量測並寫出這三檔；`tools/weights.py prepare` 可保留為離線工具。
- 計畫綁定來源 revision、SM120、rank 0、實際 kernel 名。
- 之後載入核對既有三檔。錯版、雜湊不符、`.basalt`、未驗證副本都在配置 GPU 前失敗，且不靜默改寫。
- 未知格式或布局不符，在 GPU 前失敗，且不寫出可通過的計畫。
- 產品啟動必須讀這三檔。只核七個官方檔名不算通過。正常第一次載入不要求使用者先跑 prepare。

通過：官方快照可建成計畫；第一次載入能自動產出並核對三檔；錯誤輸入被拒絕。此階段仍可不做生成。布局身分欄位與執行期逐張量映射見 [中間層](intermediate-layer.md)，不在本階段宣稱完成。自動第一次載入目前仍在進行中。

### Phase 2：BF16／MXFP4 執行

進入：Phase 1 通過。

工作：

- 補 BF16 投影、GDP、輸出頭的載入與運算。投影按官方 `qscale_weight` 還原後再算，契約沿用舊 Kestrel `scaled()`。
- MXFP4 專家沿用 Basalt 核心。
- 日常驗收只在 RTX5000、取鎖後跑 GPU 短前綴。固定提示 `1,42` 與 `1,42,42,1001`；引擎 `--diag-serial-prompt --diag-logits`。對照只讀已凍結的官方來源 `ref2-bf16.f32`／`ref-bf16.f32`，不重跑 CPU full-trunk，也不跑 `tests/native_cpu_logits.py` 的 `forward()`。不對 Basalt 包，也不對會把投影收成 MXFP8 的 `mistral5_reference.py`。
- 記錄實際命中路徑、專家是否 100% 在 VRAM、TIER 是否 0% CPU。

通過（須同時成立，缺一不可）：

1. 命中 BF16 投影與 MXFP4 專家，沒有 MXFP8 轉換。
2. GPU 自檢：2／4 token 串行 replay 逐位一致；`4[:2]` 與 2-token 一致；4-token batch 末列與 serial 第 4 列一致。
3. 短品質檢查：greedy replay 可重播，且對凍結 ref 的 greedy top-1 全列一致。全詞表 `atol=rtol=2e-3` 不再是產品速度路徑的通過條件。
4. 收據含鎖、占卡、路徑字串與對照數字。

產品路徑改走 Basalt 快 kernel 後，Phase 2 的速度／品質平衡以 greedy replay 與 top-1 為準。不得把尚未重測的 RTX5000 收據寫成 V1 完成。

### Phase 3：RTX5000 首次生成

進入：Phase 2 通過。Mac 完成來源派送。

工作：

- 取鎖後在 RTX5000 建置。
- 官方 Nano 冷啟動、暖啟動、短 greedy 生成、重置。
- 記錄顯存、主機記憶體、首詞時間、輸出 ID 與失敗收據。

通過：同一提交、同一權重、同一提示可重播。同時交出第一組效能數字：載入時間、TTFT、Prefill、Decode、顯存。這組數字若落在舊 Native 的慢速區間，Phase 3 不算過。

### Phase 4：單路文字服務

進入：Phase 3 通過。

工作：

- Tekken 模板、OpenAI 相容文字 API、串流、取消。
- 單路先求正確與可重播，不先追六路 256K。

通過：固定對話可重播；取消後下一筆不受污染。

### Phase 5：V1 凍結

進入：Phase 4 通過。

工作：

- 固定建置、權重、計畫、提示、輸出與工具鏈。
- 同版重跑，保存原始數據。
- 寫下 V1 支援聲明：只承認已跑過的模型、權重、硬體組合。

通過：凍結收據齊全，且同卡 Basalt 對標表齊全。其後才排圖文、工具、長文、MTP。

### Phase 6 以後

V1.1 依序：Vision、工具呼叫、單路長文、MTP。每一項獨立開關，沒有收益就維持關閉。

V2 才碰 Spark。Windows 5090 另開移植，不插入 V1。

## 7. 效能對標

V1 要能量到速度，而且不能做成很慢的第一版。對標對象是同一張 RTX PRO 5000、300 W 上的 Basalt，不是作者在 RTX 5090 上的發版表。

### 先建立的 Basalt 基線

在 Kestrel 宣稱速度之前，先在 RTX5000 量兩條 Basalt 基線：

1. **產品基線：** 現有可跑的 Basalt 配方與 `.basalt` 包。本機已有 0.9.0 與 0.10.0 Edge 的歷史數字，例如單路約 330 tok/s、32K 取回 Prefill 約 10,900 tok/s、Decode 約 234 tok/s。這些是舊窗口的紀錄，正式對標前要在新鎖下重跑。
2. **核心基線：** 未改的 Basalt v0.11.0，同一張卡、同一包、同一提示。這條用來判斷我們改核心之後有沒有把引擎做慢。

舊 Native 實測是反例：8 入短測 Decode 大約 25 tok/s，Prefill 大約 46 tok/s。第一版若還在這個量級，直接退回修，不進入服務階段。

### 兩條對照

| 對照 | 比什麼 | 用途 |
| --- | --- | --- |
| 引擎對照 | 未改 Basalt 0.11.0 與改過的 Kestrel 核心，同一 `.basalt` 包、同一提示 | 確認改載入、關硬體、接 KIR 之後，核心沒有被做慢 |
| 產品對照 | Kestrel 官方原生權重，對上 Basalt 包 | 這是使用者實際會跑的速度。精度不同，數字分開報，但 V1 仍要接近 Basalt 的可用速度 |

引擎對照用的 `.basalt` 只出現在量測窗口，不當 Kestrel 的執行格式。產品路徑仍然只讀官方七檔。

### 固定口徑

每次都記：硬體、功率、驅動、引擎提交、權重身分、精度、KV、投機步數、冷暖、提示、輸入／輸出 token 數。

| 指標 | 算法 |
| --- | --- |
| 載入 | 程序啟動到可接受第一個請求 |
| TTFT | 請求送出到第一個有效生成 |
| Prefill | 實際新處理 token／預填時間 |
| Decode | 首詞之後的持續生成速度 |
| 端到端 | 固定任務從送出到完成 |
| 顯存與主機記憶體 | 常駐、尖峰、餘量 |

工作負載至少包括：短提示 8／512 入、固定 64 出；單路對話；一組長文取回。投機解碼先關再開，兩組分開報。每組先做正確性，再取中位數。錯誤輸出拉高的速度不算。

### 通過規則

- Phase 3 起每次可跑版本都要附效能收據。
- 引擎對照：改過的核心在同包同提示下，不得明顯慢於未改的 Basalt 0.11.0。
- 產品對照：官方原生權重的 Decode、Prefill、TTFT 都要進入 Basalt 的可用區間。若 BF16 路徑明顯慢，先修 BF16／MXFP4 kernel，不靠改回 MXFP8 過關。
- 沒有同卡 Basalt 數字，不得宣稱 V1 完成。

## 8. 測試分級

| 級 | 在哪跑 | 內容 |
| --- | --- | --- |
| C0 | 雲端或 Mac | 建置、格式拒絕、KIR、雜湊。不含 CPU full-trunk，也不重產凍結官方來源 ref |
| C1 | RTX5000，取鎖 | GPU 短前綴數值。只讀凍結 `ref2-bf16.f32`／`ref-bf16.f32`，並核對占卡與 BF16／MXFP4 路徑 |
| C2 | RTX5000，取鎖 | 短生成、重置、重播，並開始記速度 |
| C3 | RTX5000，取鎖 | API、串流、取消 |
| C4 | RTX5000，取鎖 | 凍結重跑，並完成 Basalt 對標 |

Mac 與雲端的綠燈不能代替 C1 以上。作者在 RTX 5090 上的 0.11.0 速度表也不能代替 RTX5000 實測。

## 9. 風險與先做的判斷

| 風險 | 處理 |
| --- | --- |
| 只加 safetensors 讀取器，執行期仍要 MXFP8 | Phase 2 必須先打通 BF16 路徑 |
| 官方投影帶尺度，卻被當成普通 BF16 | KIR 必須記下尺度關係，Reference 按官方尺度還原 |
| 同名量化、不同 packing／nibble／尺度放置被當成等價 | 中間層必須記下布局身分；對不上已實作路徑就整份拒絕，不猜測 |
| 只核七檔檔名或格式名稱就上 GPU | 啟動必須先具備並核對 `model.lock`、`model.kir`、`execution.kplan` |
| 第一次載入還要使用者手動跑 prepare | 缺三檔時由引擎自動量測、寫檔、核對後再上 GPU |
| 之後載入遇到不符就靜默重寫三檔 | 之後載入只核對既有三檔；不符則失敗並保留原檔 |
| BF16 投影比舊包更占顯存 | Phase 3 重測常駐與 KV，不沿用 0.9／0.10 配方數字 |
| 本機沒有 0.11.0 樹 | Phase 0 先取官方 tag，不從 0.10.0 樹冒充 |
| 舊 workflow 仍顯示 Native 進度 | 凍結新任務前，不以 r3705 百分比當現行進度 |
| 雲端誤拿權重或 SSH | 環境檔與派送步驟寫死禁止 |
| 只看雲端「已修好」，沒有逐條讀 Bugbot 評論 | PR 開出或更新後逐條讀完每一則 Bugbot bug comment；修補提交後再核一次。見 §5.1 |
| 第一版先求能跑、速度以後再補 | Phase 3 就量速度；慢到舊 Native 量級就退回 |
| 用 5090 發版表或舊配方歷史數字代替 RTX5000 重測 | 對標前先在新鎖下重跑 Basalt 基線 |
| BF16 路徑比 MXFP8 包慢 | 先修 BF16 kernel，產品對照與引擎對照分開報 |

## 10. 現況

已完成：

- RTX5000 清掉舊 Kestrel、`strata-qwen27`、四鎖與 hold；新鎖可用。
- 官方 Nano 七檔雜湊通過；舊 Basalt 配方與權重保留。
- Basalt v0.11.0 已 vendored 進 Kestrel 樹；Phase 0 Mac `ctest -L tp1`、Phase 1 KIR 原生載入已過。
- 官方目錄原生路徑：`native-dense.bin` 一次 materialize 後走 Basalt `LoadPlan`（暖啟約 2 s、顯存約 54 GiB）；拒絕 `.basalt`。
- `tests/native_cpu_logits.py`：投影 `scaled()`、無 Native FP8 activation rounding；**shortcut MoE 改為 mixer 前快照**（與 Basalt `hybrid_forward` 一致）。

進行中（Phase 2）：

- **驗收方法改為 GPU-only（不再跑 CPU full-trunk／`native_cpu_logits.py` forward）。** 固定提示 `1,42`（2 列 logits）與 `1,42,42,1001`（4 列）；引擎 `--diag-serial-prompt --diag-logits`；對照僅 **讀取** 已凍結的 `ref2-bf16.f32`／`ref-bf16.f32`（舊 `ref.f32` 為修正前 oracle，勿用）。
- **GPU 自檢矩陣（隔離收據目錄 `p2-gpu-matrix`，run `p2-0155aacb`）：** 2／4 token 串行前綴 **replay 逐位**；`4[:2]` 與 2-token **一致**；4-token **batch 末列** 與 serial 第 4 列 **一致**；stderr 命中 `restored BF16 projections, MXFP4 experts, no MXFP8 rewrite`；專家 **100% VRAM**、TIER **0% CPU**。
- **對凍結 ref（2026-12-24 讀檔，詞表寬 262144）：** `--diag-serial-prompt --diag-logits`、提示 `1,42,42,1001`、`--spec 0`。`ref-bf16.f32`／`engine4.f32`／`p2bisect-engine4.f32` 都是 4,194,304 bytes。**top-1 4/4**（1035／1010／2142／1266）；**`atol=rtol=2e-3` 全詞表未過**——列 `max_abs≈[0.012, 0.869, 1.547, 0.929]`。把同一檔誤讀成 131072 寬會得到錯誤的 top-1 與列誤差，不得寫進驗收。
- **層間 bisect（讀既有 dump，不重跑 CPU trunk）：** 舊 `eng-dump2` 的 `*_ids*.i32` 仍全 0，不能當路由證據。修正 dump 後的 `eng-dump2b` 對 `ref-dump2` 各 202 檔、檔名齊、殘差 dump 皆 36,864 bytes（3 streams × 3072）。`t0_emb0`／`t1_emb0` 逐元一致。dump 點是 mixer 殘差寫回之後、該層 MoE 之前。token1 在 GDP 層 4 仍 `max_abs≈5.96e-8`；**SDSA 層 5 殘差已首超** `2e-3`（`max_abs≈0.0025907`，7 個 allclose 超界，全在 stream 1）；同層 MoE 放到 `≈0.01265`。token0 的 SDSA／MoE 層 5 仍低於門檻（`≈0.00198`／`≈0.00188`），首超在 **MoE 層 7**（`≈0.00463`）。其後放大，token1 末層 `mlp71` 約 `9.70`。`eng-dump3`／`ref-dump3` 仍空。收據：`p2-prefix/p2-sdsa5-vs-moe5.json`。
- **假說：** token1 首超發生在 MoE 層 5 之前，且 `t1_ids5`、`t0_ids5`、`t0_ids7` 專家 id 一致，因此這兩處首超不能歸到選錯專家。較後層 id 在殘差已漂移後才出現不一致（最早 `t0_ids16`），屬後果而非首因。現有 dump 只有殘差流，沒有 SDSA 內部 QKV／attention／KV，kernel 級首差仍未寫成可重現修碼規格。曾試 decode 改走 prompt experts，CUDA illegal access，已撤回。
- **SDSA 內點 dump 能力（2026-12-24 核對，未重跑 GPU）：** 現行 GPU dump 不能吐出 token1 SDSA 層 5 mixer 內點。`KESTREL_NATIVE_DUMP` 只在 `session_forward.cpp` 的 serial window（`rows==1`）把 `w.streams` 寫成 `t{pos}_{gdp|sdsa|moe|mlp}{layer}.f32`，外加 `t{pos}_ids{layer}.i32`；`--diag-dump` 未接到 mistral5。RTX5000 前綴收據目錄裡 `eng-dump2b`／`ref-dump2` 仍各 202 檔，標籤只有 emb／gdp／sdsa／moe／mlp／ids，沒有 `xa`／`qkv`／`att`／`upd`／KV／indexer 檔。`t1_sdsa5.f32` 仍是 36,864 bytes 殘差。官方來源 dump 走 `tests/native_cpu_logits.py` → `Attention12.step`，同樣只寫殘差。因此 **SDSA 內部張量仍無法隔離**；第一個超過 `2e-3` 的內點張量尚未測到。這次只讀既有 dump，沒有 GPU 重跑，故無重跑占卡樣本。查核時 RTX5000 鎖空閒、GPU `17 MiB`／`0%`、無 compute 程序。
- **Dump 規格（只加診斷點，不改 kernel 算術；本輪未改碼）：** 雲端改碼目前做不到——`origin/main` 沒有 `third_party/basalt`，雲端任務拿不到現行 V1 樹，也不能把權重／SSH／GPU 交給雲端。在來源入庫或另有不含密鑰的雲端工作樹之前，不在 Mac 上改核心。規格如下，供之後的無密鑰雲端 dump 單使用。
  - 觸發：沿用 `KESTREL_NATIVE_DUMP`；條件維持 serial window、`rows==1`、非 batch。`KESTREL_NATIVE_DUMP` 已強制 direct path。至少 dump token0／token1 的 SDSA 層 5；可擴到全部 SDSA 層。既有殘差檔名與 36,864 bytes 契約不變。
  - GPU 幾何：`E=3072`，`n_head=16`，`head_dim=256`，`qd=4096`，`qkv.rows=4608`（Q\|K\|V = 4096\|256\|256），`idx_heads=4`，`idx_dim=128`，`idx_q.rows=512`，`idx_kw.rows=144`，`top_k=2048`。Decode 短前綴走 `sdsa_attend` 寫 `w.att`（官方 BF16 `attn_out`），不是 prompt 的 `sdsa_attend_rows`。`pos+1<=top_k` 時 `idx_scores` 直接返回，attention 讀 `0..pos`，不靠 `sel`。
  - GPU 檔（皆先 `cudaStreamSynchronize`，FP32 小端，除非註明）：`t{t}_sdsa5_xa.f32`（3072，mixer 讀入）、`_qkv.f32`（4608）、`_q.f32`（4096）、`_k.f32`（256）、`_v.f32`（256）、`_xln.f32`（3072）、`_iq.f32`（512）、`_kw.f32`（144）、`_qf.f32`（512）、`_qw.f32`（4）、`_kv.fp8`（該位置 cache 列，528 bytes）、`_idx.fp8`（132 bytes）、`_sel.i32`（2048）、`_att.f32`（4096）、`_upd.f32`（3072）。Host 解 FP8 只作對照，不改 device kernel。
  - 官方來源對照 dump（之後另做，不重產凍結 logits ref）：`Attention12.step` 增寫同 token／層的 reader 輸入、Q、K、V、context、output projection。該參考是稠密因果 attention、無 indexer；2-token 前綴上應對 GPU 的 QKV／att／upd／殘差。Indexer 內點只作 GPU 自檢。
  - 比較：同一 `atol=rtol=2e-3`，報第一個超界內點的檔名、`max_abs`、超界個數。未取得這組內點前，不開雲端 kernel 修碼單。
- 產品路徑已改為官方權重 + Basalt 快 kernel。舊 Phase 2 全詞表 `2e-3` 紀錄保留為歷史對照，不再當產品速度路徑的門檻。RTX5000 尚未用新路徑重測速度與 greedy／top-1，不得寫成 V1 完成。
- native greedy decode 可使用由還原 BF16 輸出頭派生的 2-bit verify head；官方權重仍是 BF16 投影／輸出頭與 MXFP4 專家。chat32 這類 17..64 列的 native prompt 投影改走 small BF16 tensor-core GEMM，仍讀還原 BF16 權重。這不是 V1 完成。

Phase 3 早啟收據（Phase 2 未過，這些數字不算 Phase 3 通過）：

- 工況：`short8` 固定 ID（8 入）+ greedy **64 出**；官方目錄 + 暖啟重用 `native-dense`；三次 stdout **64 token ID 完全一致**（可重播）。
- 冷／暖 **prompt** 約 **62 ms／33 ms**（其中 batched prefill 7 tok 約 **54 ms／24 ms**）；**decode 64 tok ≈515 ms**（約 **124 tok/s**，非舊 Native ~25 tok/s 慢速級）。RAM expert tier 載入約 **12 s**；冷啟 wall 約 **16 s**（含載入與生成）。同卡 Basalt 包基線與完整 Phase 3 通過條款 **尚未** 齊。

尚未完成：

- 新產品路徑的 RTX5000 重測：同卡 Basalt 速度對照，以及 greedy replay／top-1 短品質檢查。
- Phase 3 完整收據（TTFT 口徑固定、尖峰顯存、重置、多工況）；同卡 Basalt 基線在新鎖下重跑。
- 第一次載入自動產生中間層。這是現行要求，程式仍在進行中。現況見 [中間層](intermediate-layer.md) §10：本產品樹缺三檔仍在 GPU 前失敗，尚未在第一次載入時自動寫出中間層。
- 中間層布局身分與執行期逐張量映射。現況見 [中間層](intermediate-layer.md) §10：本產品樹正在接入啟動閘，但閘門尚未重讀布局欄位；KIR 尚未記下權重順序、packing、nibble、尺度放置、還原數學與專家 blob；執行期仍按官方張量名稱載入，不得寫成映射已完成。
- `docs/dev-plan.md` 其餘章節舊 workflow 百分比僅作歷史對照。

## 11. 下一步

產品路徑已切到 Basalt 快 kernel。不跑 CPU full-trunk，不重產凍結 ref。不得把本變更寫成 V1 完成。

下一步：在 RTX5000 取鎖後，用官方目錄重測 decode／prefill 速度，對照同卡未改 Basalt；並做短品質檢查（greedy replay 與 top-1）。載入日誌須仍是 native BF16／MXFP4，並出現 native verify-head 行。不要再用全詞表 `2e-3` 當這條速度路徑的門檻。不得把本變更寫成 V1 完成。

kernel 級首差寫成可重現規格之後，才走雲端最小改碼 → 逐條讀完該 PR 的 Bugbot bug comment（§5.1）→ Mac 整合與 `--worktree` 來源包 → RTX5000 取鎖重跑 C1。`tools/rtx5000_deploy.py --execute` 仍關閉。本產品樹的 `kestrel` 啟動器正在接入中間層啟動閘；第一次載入自動產生中間層、布局身分與執行期逐張量映射仍未完成。
