# Kestrel 開發計畫（Basalt 核心）

2026-12-24 重做，2026-12-25 按已合併的 `origin/main` `c416726fcbaa14f755f5bf35c40a9234bfb586af` 與 RTX5000 收據 `v1-retest-c416726` 更新現況。舊的從零 Native 路線、四鎖、停測窗口與 `strata-qwen27` 交接都不再作為現行計畫。舊文件與 `.engineering/workflow.json` r3705 只保留歷史證據。本文件是現行計畫。合併在 CPU 單元測試與 Bugbot 通過後自動進行。架構見 [V1 架構](v1-architecture.md)。**V1 尚未完成**：同窗產品 decode 約 138 tok/s，同卡 Basalt 約 217 tok/s。

## 1. 決定

現行版本與 [0.12.0 移植對照](basalt-012.md) 同步。下方標有舊 SHA 的狀態、速度與收據只適用於當時的版本。

執行核心改 **Basalt v0.12.0**，tag 提交 `09a63c28966a905ba28752d74fd99a7ce970c961`，授權 MIT。現有 Kestrel 的 Native CUDA 執行層停用，留作歷史對照。載入、KIR、雜湊與測試契約留下，接到新核心。

不從空白重寫引擎。Basalt 已有 Nano 的分塊、MoE、注意力、服務、工具與 MTP。V1 要補的是官方原生權重、自己的中間層，以及 RTX5000 單卡範圍。

前版紀錄見下文。Mac 已核對 Basalt v0.11.0 樹，提交 `14a54d72`。舊的 0.9.0 與 0.10.0 Edge 自製配方只作對照，不當 V1 核心。留改關見 [Basalt 0.11.0 盤點](basalt-011.md)。

### 1.1 現行主目標與優先級

本輪主開發方向是 **EXL3 底層架構與專用 CUDA kernel**。目標是短、中、長 prefill 到 decode 都能逐級提升。本輪 Dense 起點為已合併 #175 `d61feb3e0d39ddb3ce973e94867cc94abae449de`。保留 #172 的 B 載入及 activation 計時修正，沿用 #173 的 chunk、路由、分流門檻、預設混合路徑及明確 fallback。§2–§8 的官方原生 BF16／MXFP4、其他格式、模型、API、KIR、精度、Vision、MTP 與驗收要求繼續有效。

1. 優先驗證 SM120 Nano uniform EXL3、上下投影 K2=6、768／4096、平方 ReLU。短 prefill、小 expert 和原生 v8 decode 分別以兩個字取得八個 state。中長 prefill 的 64／128／192／256／320 列 pipeline 成對載入 scale 並提早打包。原始 expert 達 2048 列時仍走預設 GEMM，尾段不重新分流。
2. 先核對實際啟動、逐位輸出、獨立參考相對 L2、哨兵和 321 列自驗與失敗回退。再於 RTX5000 同卡同版、相同資料與設定，用未設 `KESTREL_EXL3_CORE` 的同版原路徑分別對照 `short`、`pipeline`、`both`。未知值與不支援配置沿用原路徑。每組用新程序建立圖，合成測試則在同一程序交錯啟動並分開快取自驗。控制組與候選均須暖機，至少七輪交錯取中位數。
3. 逐級判讀 kernel 資源與耗時、各長度的專家層與整段 prefill、TTFT、decode 及端到端結果，分開記錄單項與組合收益、退步和未命中。依 §7 固定條件並保留現有門檻。索引、bank 覆蓋與合成測試不能證明產品加速。實測前維持候選狀態，沒有 RTX5000 收據不宣稱提升。

**Swizzled 下投影混合網格（尚未實機）**

512 列追蹤中 28 層共 1,277 段、110 次下投影啟動。每段 6 CTA，每 SM 受共享記憶體限制僅能駐留 1 CTA。按 110 SM 計，跨容量合併可讓理想波次從 145 降到 82，仍須量測重疊、指令快取與長尾成本。僅 `pipeline`／`both` 通過原 swizzled 資格及 321 列自驗後使用。321 拆成 192 和 129，均為 192 容量，仍驗原同容量核心。混合核心 opt-in 失敗則回原 pipeline 驗證。

下投影保留滿頁，至少兩種容量有尾頁時依容量遞減打包至既有 480 筆參數。混合頁 `wave_down` 每 CTA 按真實 count 選原 64 至 320 特化，單容量頁沿用 `pipelined_product`。不改 chunk、分流、上投影或數值次序。典型未分箱的上述 28 層預估 25 次混合、3 次同容量，另計自驗。分箱計時保持原群組界線。

授權後在 RTX5000 跑 `ctest --test-dir build -R '^sm120-exl3-(core|wave)$' -V`。原 launch_masks 與 41 組 gate 保留。另查 `EXL3 core wave=` 實際啟動及 `EXL3 wave node/check/sample/timing`，以同資料逐容量、混合兩路比較圖參數、重播、逐位、哨兵與八輪交錯時間。合成結果不能取代實際 Prefill 追蹤。

**原生 Decode 與 Prefill 候選**

原生 uniform 也有描述表。載入時逐層核對所有 expert 的型別、連續偏移、大小與上下描述。每個 768 × 4096 三位矩陣佔 1,179,648 bytes，向量起點為 2,359,296，四段 FP16 向量後共 2,378,752 bytes。`short`／`both` 在 SM120 且 SM 數大於 64、有限正 clamp 才專用化 v8 rows。up 6 warps、down 4 warps 的切塊與累加次序不變。小卡原有共享記憶體歸約、混合格式與不相容配置維持 v8。無表者保留原分派。

每個模式重開程序。Session 固定 Decode 模式，圖連同已提交的專用投影對數快取。一般 generate 在第一個有命中的生成視窗取樣同步後記一次。診斷用 `KESTREL_EXL3_CORE_TRACE=1` 逐視窗記錄，正式計時關閉。解析格式為 `EXL3 core decode kernel=v8_k6_2word mode=<short|both> kind=<single|verify|window|mtp_submit> run=<direct|capture_launch|replay> pos=<位置> rows=<列數> projection_pairs=<專用上下對數>`。capture_launch 含首次圖提交，replay 每筆對應一次後續成功提交。只計 output_remaining 正值的生成視窗，排除 prompt 最後一抽與逐字診斷。mtp_submit 另計草稿鏈提交。verify 列數不等於接受數，輸出 token 數依 generate 收據核對。舊 short／pipeline 訊息不能證明 Decode。

#174 的欄置換在 512 至 1M 的 70 組均退步，320 列 local_B 曾為 64／72。新候選保留 Windows 每 lane 八個視窗、Consumer 的 MMA 次序及 cp.async 屏障。64 至 256 列以欄 bit 2 切換組內列 bit 3，寫入時同一 lane 的 16 個元素共用調整。原本相隔四欄的寫入相差 544 words，模 32 重疊，調整後相差 ±8 banks。讀取 warp 的四個相鄰欄共用調整。320 列有 80 個常駐累加值，沿用線性轉置。五桶都用八次 half2 讀取 16 個輸出 scale，FP32 乘法結束即按原捨入打包為八對，縮短跨屏障存活時間。維持 98 KiB 上限、321 列自驗與失敗回退。

RTX5000 待驗 `ctest --test-dir build -R '^sm120-exl3-core$' -V`（`kestrel-exl3-strided-gpu-test --core-ab`）。保留 27 組，另於 rows 適用卡加 7 種列數 × uniform／混合。核對實際上下 kernel、資源、動態 v8 逐位對照、CPU FP64 L2、哨兵、圖重播與七輪交錯中位數。離線編譯資源不代表實機速度。

**原生文字 Dense GEMV 候選**

#175 兩組 Nsight 診斷中，`exl3_dense_1band_smem_multi_kernel<8,16,2>` 約佔圖內 kernel 事件時長總和的 39%～46%。事件可重疊，這個比例不能推算牆鐘或算力佔比。原始碼從 `Session::mx8` 的 `m.is_exl3()` 進入 `exl3_dense.cu`，與 expert v8 分開。舊 `exl3_dense_gemv` 入口固定使用動態版。Session 沿用 #175 的設定與原生 uniform 描述驗證，僅 `short`／`both`、SM120 超過 64 SM、相容 Nano 的 1～4 列文字生成視窗可用專用版。prompt、圖像嵌入、MTP 草稿、寬列和窄尾段維持原路徑。只有相同 K2 的整組 slice 可命中。

依 `native_exl3.cpp` 和 `GdpShape`，3072 輸入允許 GDP [3072, 9216, 4608, 1536]、SDSA [4096, 256, 256]、共享 FFN 4096、早期 FFN 12288 和輸出頭 262144。反向投影允許 1536、4096、12288 到 3072。9216 是 GDP 的 K slice 寬度，未確認 9216 輸入的文字投影。6144 輸入見於 MTP。兩者作負控制。K2=14、10、8 的八個 state 以 7、5、4 bits 前進，最寬 89、75、44 bits。每 lane 從同一 tile 循環取 3、3、2 words，以 32-bit funnel shift 對齊。共用原 8 warps、16 塊分段、屏障、hi/lo、MMA、FP32 歸約、FWHT 和 scale。

`ctest --test-dir build -R '^sm120-exl3-dense$' -V` 獨立執行 42 組合成資料，保留 #175 的 41 組。核對 `EXL3 dense mode=...` 的實際 fn、symbol、fixed、regs、local_B、static_B、dynamic_B、逐位輸出、跨度哨兵、FP64 相對 L2 ≤ 0.002、圖節點與兩次重播。`EXL3 dense timing` 記錄暖機後七輪交錯 CUDA event 的整個 GEMV 圖中位數。

正式 generate 每模式用新程序。診斷設 `KESTREL_EXL3_CORE_TRACE=1` 配合 `nsys profile --trace=cuda --cuda-graph-trace=node`。解析 `EXL3 core dense kernel=window mode=<short|both> kind=<single|verify|window> run=<direct|capture_launch|replay> pos=<位置> rows=<視窗列數> k14=<次數> k10=<次數> k8=<次數>`。各欄計該視窗成功提交的專用 GEMV 核心數，逐 K2 對照 `exl3_dense_window_kernel<14|10|8>` 節點。圖鍵以列碼 65～68 隔開 prompt 最後一抽，成功提交才保存計數，重播取原圖資料，取樣同步成功才報。未開 trace 僅首個命中視窗記一次。未設、未知、`pipeline` 不應出現專用 Dense 核心或此訊息。分開核對 v8、short、pipeline 和 MTP，正式計時關閉 trace 與 profiler。實機驗證和效能判定待 RTX5000 收據。

**原生 Nano 文字 Prefill 還原與消費（基線 #178，本次修正尚未實機）**

唯一基線為 #178 `275e3f99b15b0959b7ab019897d82b1e4dd26fe0`。#175 四份 512 列、spec 2 主模型追蹤各有 264 次 Dense DQ（約 10.19 ms），另有兩次 321 列安全自驗。#178 已有 65/65 逐位與哨兵、182 個受檢節點、3 組極端活化與 11 組 FP64 參考收據。實卡 110 SM、96 MiB L2。512 列對照的 32 組 GDP 合批 DQ 全快，合計省 0.445 ms，隨後同形狀 GEMM 全慢，合計多 0.849 ms，31/32 整段退步。合成 256／257／512 列整段分別退步 6.49／4.04／4.77%，重跑退步 5.92／3.99／4.08%。四片共 108 MiB 超過 L2，還原到消費的間隔也變長。這支持工作集和消費時距的解釋，沒有量到 L2 miss。SDSA 8/8 變快，合成約 +5.5～7.8%，eh 重用約 +33%，FFN 融合約 +2～2.7%。

只在單卡、原生 uniform 描述核實、SM120 超過 64 SM、預設策略的文字批次啟用。以每次產品分條前的列數判定，`KESTREL_EXL3_CORE=short` 到 256 列，`pipeline` 自 257 列，`both` 兩者。未設、未知、圖像、手選 prefill 或 grouped 及不相容配置維持原路徑。沿用既有 chunk、分流、321 自驗與失敗回退。GDP 3072→[3072,9216,4608,1536] 依序在既有 dq_ 還原 18／54／27／9 MiB，每片立即 GEMM。只有 K2=14 的 SDSA 3072→[4096,256,256] 合批，在同一 stream 暫借既有 expert product 區的 27 MiB。完整檢查切片、容量、對齊、互不重疊和原 DQ 可一次容納每片後才合批。逐片保留 trellis、scale、原 GEMM 和 ld。MTP 歷史 eh 6144→3072 在 511 列範例仍切 256／255，僅同次呼叫重用完整 36 MiB，無跨次快取。FFN 直接從 FP32 依序做 cap × tanh、max、平方和 half 捨入。未改 v8、Dense Decode、投機流程和索引。

診斷用 `KESTREL_EXL3_CORE_TRACE=1`，解析 `EXL3 core prefill mode=... pos=... rows=... chunks=... single_dq=... batch_dq=... batch_slices=... reuse_skip=... fused_act=... gemms=...`。最後一欄只計該 pass 成功提交的 Dense EXL3 GEMM 呼叫，含歷史投影，排除 expert 與 321 自驗。上述 512 列、spec 2、both 預期依次為 241、9、27、1、32、269（241 + 27 + 1）。8 組主模型 SDSA 加一組歷史 SDSA。用 `nsys profile --trace=cuda --cuda-graph-trace=node` 核對 `exl3_dequant_kernel<14>` 的 GDP grid.x 依次為 576／1728／864／288，各接一次 GEMM，SDSA 為 864，eh 為 1152。另核對 `exl3_prompt_relu2_half_kernel`。不同長度與模式要個別核實。

**獨立 DQ 與整段對照**

在授權的 RTX5000 驗收環境執行 `ctest --test-dir build -R '^sm120-exl3-(prompt-products|stream|core|dense)$' -V`。保留 prompt-products 13 組 × 5 模式、3 組極端活化、FP64 相對 L2 ≤ 0.002、直接與圖重播、七輪交錯中位數，另獨立逐位檢查舊 GDP 四片合批還原與哨兵。core 41、dense 42 不變。要保留獨立資料流，用 `build/kestrel-exl3-prompt-products-gpu-test >products.log 2>products.err` 和 `build/kestrel-exl3-stream-gpu-test >stream.log 2>stream.err`。

`sm120-exl3-stream` 用完整合成 trellis 與兩段獨立 scale。每種形狀共用輸入和乘法，`immediate` 逐片、`full` 全組、`pairs` 依序兩片一組（SDSA 尾片單獨）、`fixed` 逐片專用 `stream_k14_3072`。後者用二維 grid 直接定位 128×128 tile，沿用相同 FP32 Hadamard、scale 和 half 捨入。GDP 四策略的最大同時還原量為 54／108／72／54 MiB。測試共用足夠容納全組的 bank，`scratch_B` 計實際使用範圍。新變體只在測試內執行。核對 `EXL3 stream kernel` 的實際圖節點、grid、暫存器和 shared，`dq_check` 與 `check` 的逐位和哨兵。兩種形狀各量一次純 DQ（rows=0），再量 32／256／257／512／4096／16384 列的輸入轉型、還原與全部 GEMM。暖後八輪交錯，`sample` 記錄次序與 ms，`timing` 記中位數與相對逐片的倍速。共 448 筆 sample、56 筆 timing。

純 DQ 邏輯流量按每片 K×N×14/16 bytes trellis、2×(K+N) bytes scale 和 2×K×N bytes 寫回加總。GDP 162,852,864 B，SDSA 40,725,504 B。按雙向合計實測 1106.37 GB/s（規格 1344 GB/s），假設全走外部記憶體且各讀寫一次，純傳輸估算分別 147.20（121.17）與 36.81（30.30）µs。快取命中、重讀和運算會改變實際時間。有效 GB/s = dq_B / (ms × 10⁶)，整段有效 TFLOP/s = 2 × rows × K × ΣN / (ms × 10⁹)，分別只讀 dq 與 product 的時間。這些是邏輯指標。正式測速關閉 trace 與 profiler，以完整投影和 §7 同輸入分長度的產品回歸決定是否採用，單獨 DQ 變快不足以導入。

**GDP 晶片內還原與消費（獨立實驗，尚未實機）**

以 #179 的逐片 `immediate` 為基線。授權後在 RTX5000 跑 `ctest --test-dir build -R '^sm120-exl3-consume$' -V`，比較舊 `fused`（64 列）與 `cta128`、`cta256`。後兩者讓 512 threads 共用 128×128 DQ，依序以兩個 64 欄半片做 FP32 累加。每組 3,456 tiles，晶片內方案重做 ⌈列數／CTA 列數⌉ 組。省去 108 MiB FP16 寫回與至少一次等量邏輯讀取，按 1106.37 GB/s 折算約 205 µs。512 列約 58 GFLOP，按 268 TFLOP/s 約 216 µs。這兩項受重疊、L2 與重複解碼影響，不可相加或視為實測節省。

`EXL3 consume` 的 `kernel` 核實符號、資源與幾何，`check` 檢查完整位元、有限值、哨兵及首尾列各片兩端 FP64 參考。32／64／128／256／257／512／4096／16384 列各暖機後交錯八輪，`sample` 和 `timing` 含轉型及四片完整乘法。正的 `delta_us` 表示比同列數基線中位數快。任一位元不同即 `product_bits=ineligible`，即使相對 L2 ≤ 0.002 且實驗完成也不得採用。此實驗與原有驗收分開，未更動產品。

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

官方模型固定為 `mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`。七檔 SHA-256 以 `tests/sm120.sha256` 為準。RTX5000 上只使用雜湊相符的官方副本。另一份雜湊不符的副本不得用於驗收。

官方檔案裡的投影是 **BF16 權重加 FP32 `qscale_weight`**，`params.json` 同時宣告 `fp8_e4m3`、block 32、UE8M0 尺度。專家是 MXFP4。GDP 與輸出頭在官方快照裡保持 BF16。Basalt 轉換器會把這些 BF16 張量收成 MXFP8，執行期 `mx8()` 也拒絕非 MXFP8 的 `output`、`gdp_in`、`gdp_out` 與 FFN。

因此 V1 的精度契約是：

- 專家：MXFP4，位元保持，允許無損重排。
- 投影：保留 BF16 與官方尺度，運算走 BF16 路徑，或先按官方尺度還原再算。禁止為了套用現成 MXFP8 kernel 而重量化。
- GDP、輸出頭：BF16。
- 嵌入、路由、norm、卷積：維持來源型別。
- 官方 Nano 是逐張量混合量化。之後的 NVFP4／EXL3 checkpoint 也可以是混合的。中間層必須逐張量記錄格式與布局。
- 對照時，舊 Basalt `.basalt` 配方只能當另一條精度的效能參考，不能當成同精度正確性基準。
- 速度對標 Basalt。舊 Native 那種每秒二十幾個 token 的解碼不算完成。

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
8. 引擎依中間層紀錄映射後再推論，且僅在每一張量都有已實作格式與相符布局路徑時進行。`c416726` 執行期依 `model.kir` 紀錄映射張量；未知格式或 KIR 與分片不符，在 GPU 前拒絕。
9. 官方 Nano 之後，不同人做的量化模型可能不同；中間層是閘門。
10. 現況必須誠實。`c416726` 已落地第一次載入自動產生中間層，啟動閘會重讀布局身分與逐張量格式，並依 KIR／kplan 選擇映射。執行期載入索引由 KIR 紀錄建成。配方組裝仍按官方 Nano 張量名，不得寫成不依賴官方名稱的通用載入器已完成。見 [中間層](intermediate-layer.md) §10。
11. 官方 Nano V1 仍是原生官方權重，無 `.basalt`，無 MXFP8 改寫。

## 4. 新樹怎麼接

倉庫仍用現在的 Kestrel。建議落點：

| 層 | 來源 | 處置 |
| --- | --- | --- |
| 執行核心 | Basalt v0.12.0 `src/`、`include/`、kernels、serve | 固定版本後修改。只建 `mistral5` 與 `museglimmer` |
| 原生讀檔 | 現有 `src/checkpoint.*`、`tools/weights.py`、七檔清單 | 留下。KIR 改綁新核心，不再寫 `kestrel-sm120/...` |
| 對話與 HTTP | 優先改 Basalt serve；現有 Kestrel chat 測試當契約樣本 | 不把未完成的 Native HTTP 當 V1 服務 |
| Native CUDA | `bench/prefix.cu`、`native_*.cuh`、`kestrel-sm120` | 移出預設建置，不刪歷史文件。改法見 [Native 退役附錄](native-retire.md) |
| 舊配方 | 本機 `basalt-rtx5000-recipe`、`recipe-edge`，遠端 `~/basalt-recipes` | 對照用 |

啟動順序固定為：讀官方目錄 → 拒絕 `.basalt` → 第一次載入且三檔不存在時，量測 checkpoint 並寫入 `model.lock`、`model.kir`、`execution.kplan` → 讀並核對這三檔 → 先核身分與逐張量布局 → 再依 kplan 配置 SM120 與已實作路徑 → 載入 → 生成。之後載入核對既有三檔；錯版、雜湊不符、未知格式或布局不符，都在 GPU 載入前整份拒絕，且不靜默改寫、不寫出可通過的計畫。計畫裡的 kernel 名稱必須是新核心實際路徑。契約見 [中間層](intermediate-layer.md)。

第一個可執行目標叫 `kestrel`。預設命令讀官方目錄，不讀包檔。Basalt 原有的 `serve PACK` 在 V1 關閉。

## 5. 分工與流水線

Grok Build 交由 Cursor Cloud Agent 開發，Codex Desktop／CLI 交由 Codex Cloud 開發。分流與驗收見 [Phase 0 流水線](phase0-pipeline.md#依客戶端選擇開發雲端)。

現行編制見 [AI Lab 編制](lab-staff.md)。Jones 只在本對話提需求。舊八人名單與 Mira 窗口已退役。按需求開研究、工程、整合、實機、驗收，做完即收。

**三端流水線已凍結。** 雲端開發產品與 kernel 碼、寫 CPU 單元測試、寫不含密鑰的文件與規則，然後交出 PR。雲端不拿權重、`.basalt` 包、SSH、GPU，不派送、不取 RTX5000 鎖，也不宣稱 C1–C4 或 V1 完成。每條 Bugbot bug 評論都已讀過，並以對應證據修好或書面說明拒絕之後，PR 自動合併，Mac 再拉取最新 `main`。產品、kernel、引擎建置變更需要實機 GPU 工作。能影響 RTX5000 建置、打包、派送或 GPU 測試的變更也需要；Mac 才打不含權重的來源包並自動派送到 RTX5000。GPU 測試只在擁有者明確要求執行時才開始，之後收收據並取獨占鎖。這包括 `CMakeLists.txt`、`tools/source_pack.py`、`tools/rtx5000_deploy.py`、GPU 對標、`tests/*.cu`，以及 CUDA／GPU 測試來源，例如 `tests/vision_weights.cpp`、`tests/vision_patch.cpp`、`tests/vision_text.cpp`。雲端不能完成 Basalt 引擎建置。說明文字、規則或流程文字變更不需要 GPU 收據，也不取 RTX5000 鎖。Mac 不改產品或 kernel 碼，包括 `third_party/basalt`。RTX5000 只跑取鎖後的 GPU 建置、載入、生成、服務與對標，該項 GPU 工作收據必留。雲端或 Mac 綠燈不能代替 RTX5000 收據。文件與回報不寫 IP、SSH 使用者、金鑰路徑或完整權重路徑。官方權重不進 Git，也不交給雲端。

**文件修改例外：** 只改說明文字、規則與流程文字不需要驗證。這類變更沒有 CPU 單元測試門檻、不做 Mac 整合重測、不需要 RTX5000 GPU 收據，也不取獨占 GPU 鎖。`docs/` 底下的測試夾具、測試會讀的收據，或機器可讀輸入不算純文件；這類檔案變更仍要跑 CPU 套件。`docs/results/t37-sm120.csv` 由 `weight-plan` 與 `weight-benchmark` 讀取，改它仍要跑 CPU 單元測試。程式碼變更仍走雲端單元測試、Mac 整合、RTX5000 GPU 的正常流程。文件 PR 上的 Bugbot 評論仍要讀；文件問題可以在文件裡修好，不需要程式碼或測試證據。

| 角色 | 做什麼 | 不做什麼 |
| --- | --- | --- |
| 雲端工程／研究／離線驗收 | 開發產品與 kernel 碼、寫 CPU 單元測試、寫不含密鑰的文件與規則、交 PR | 不拿權重、`.basalt` 包、SSH、GPU；不派送；不取 RTX5000 鎖；不宣稱 C1–C4 或 V1 完成 |
| 本機 Mac 整合 | 讀完並處理 Bugbot 評論後整合；產品、kernel、引擎建置，或能影響 RTX5000 建置、打包、派送、GPU 測試的變更才打包、派送、收收據 | 不改產品或 kernel 碼，包括 `third_party/basalt`；不代替 RTX5000 跑 GPU 推論；純說明文字、規則或流程文字變更不做 Mac 整合重測，也不取 RTX5000 鎖 |
| RTX5000 實機 | 取鎖後做 GPU 建置、載入、生成、服務、對標，並留收據 | 不恢復舊服務，不跑未取鎖的工作；不為純說明文字、規則或流程文字變更取鎖 |

一輪標準路徑：

1. 雲端工程開發產品與 kernel 碼、跑 C0／CPU 測試，交不含權重與連線資料的候選 PR。不上 RTX5000，不宣稱 C1–C4 或 V1 完成。
2. 每條 Bugbot bug 評論都已讀過，並以對應證據修好或書面說明拒絕之後，Mac 才整合候選。Mac 不改產品或 kernel 碼。說明文字、規則或流程文字不需要驗證：不跑 CPU 單元測試門檻、不做 Mac 整合重測、不取 RTX5000 鎖、不需要 GPU 收據。`docs/` 底下的測試夾具、測試會讀的收據、機器可讀輸入仍要跑 CPU 單元測試。文件 PR 上的 Bugbot 評論仍要讀。見 §5.1。
3. 產品、kernel、引擎建置變更需要實機 GPU 工作。能影響 RTX5000 建置、打包、派送或 GPU 測試的變更也需要，包括 CMake、派送工具、GPU 對標、`tests/*.cu`，以及 CUDA／GPU 測試來源。這時 Mac 才重跑 CPU／整合檢查、做不含權重的來源包，並送到 RTX5000 的隔離目錄。已合併的 `c416726` 含 `third_party/basalt`。Mac 整合只在 §5.1 審核通過後進行。
4. `~/.kestrel/with-lock` 內建置。Phase 2 起在鎖內做 GPU 載入與短前綴對照；Phase 3 起才做正式生成與速度。RTX5000 測試只在 §5.1 審核通過後進行。
5. 收據回到 Mac。失敗保留現場，不自動重跑成長測。
6. 當 PR 的 CPU 單元測試全部通過（或文件修改例外），且 Bugbot 已審查目前 HEAD、沒有未處理發現時，該 PR 自動合併。PR 合併後，刪除該 PR 分支的本機與遠端副本。保留 `main`。永不刪除 `main`。仍有未關閉 PR 或未合併獨有工作的分支不要刪。PR 合併後，Mac 整合步驟拉取最新的 `main`，並自動派送到 RTX5000。RTX5000 上的 GPU 測試只在擁有者明確要求執行時才開始。

Mac 不代替 RTX5000 跑 GPU 推論。雲端環境只提供編譯器與 CPU 測試。雲端或 Mac 綠燈不能代替 RTX5000 收據。官方權重永遠留在 RTX5000 與本機私有位置，不進 Git，也不交給雲端。步驟見 [Phase 0 流水線](phase0-pipeline.md)。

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

- Mac 核對 Basalt v0.12.0，核對 tag、LICENSE、THIRD_PARTY。
- 把核心放進 Kestrel 樹，預設只建 Linux x86_64、SM120、`mistral5` 與 `museglimmer`。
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

通過：官方快照可建成計畫；第一次載入能自動產出並核對三檔；錯誤輸入被拒絕。此階段仍可不做生成。`c416726` 已通過這道產品閘，且執行期依 KIR 紀錄映射張量。布局身分與映射現況見 [中間層](intermediate-layer.md) §10。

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
3. 對凍結 ref：greedy top-1 全列一致，且全詞表 `atol=rtol=2e-3` 通過。
4. 收據含鎖、占卡、路徑字串與對照數字。

Phase 2 未過，不得把 Phase 3 收據當成階段通過，也不得開始 Phase 3／4／5 的正式推進。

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
2. **核心基線：** 未改的 Basalt v0.12.0，同一張卡、同一包、同一提示。這條用來判斷我們改核心之後有沒有把引擎做慢。

舊 Native 實測是反例：8 入短測 Decode 大約 25 tok/s，Prefill 大約 46 tok/s。第一版若還在這個量級，直接退回修，不進入服務階段。

### 兩條對照

| 對照 | 比什麼 | 用途 |
| --- | --- | --- |
| 引擎對照 | 未改 Basalt 0.12.0 與改過的 Kestrel 核心，同一 `.basalt` 包、同一提示 | 確認改載入、關硬體、接 KIR 之後，核心沒有被做慢 |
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
- 引擎對照：改過的核心在同包同提示下，不得明顯慢於未改的 Basalt 0.12.0。
- 產品對照：同卡 Basalt 數字必須量到並分開報。產品路徑保持官方原生 BF16／MXFP4。先前產品口徑寫過：官方 BF16 路徑不必在量化格式不同時對上 Basalt MXFP8 包速度。若 BF16 路徑要修，先修 BF16／MXFP4 kernel，不靠改回 MXFP8 過關。
- 沒有同卡 Basalt 數字，不得宣稱 V1 完成。
- 本輪同窗產品 decode 約 138 tok/s，Basalt 約 217 tok/s。不得把 V1 標成完成。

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
| 本機沒有 0.12.0 樹 | Phase 0 先取官方 tag，不從 0.10.0 樹冒充 |
| 舊 workflow 仍顯示 Native 進度 | 凍結新任務前，不以 r3705 百分比當現行進度 |
| 雲端誤拿權重或 SSH | 環境檔與派送步驟寫死禁止 |
| 只看雲端「已修好」，沒有逐條讀 Bugbot 評論 | PR 開出或更新後逐條讀完每一則 Bugbot bug comment；修補提交後再核一次。見 §5.1 |
| 第一版先求能跑、速度以後再補 | Phase 3 就量速度；慢到舊 Native 量級就退回 |
| 用 5090 發版表或舊配方歷史數字代替 RTX5000 重測 | 對標前先在新鎖下重跑 Basalt 基線 |
| BF16 路徑比 MXFP8 包慢 | 先修 BF16 kernel，產品對照與引擎對照分開報 |

## 10. 歷史快照（`c416726`）

對齊 `c416726` 與 RTX5000 收據 `v1-retest-c416726`。**V1 尚未完成。**

已完成：

- RTX5000 清掉舊 Kestrel、`strata-qwen27`、四鎖與 hold；新鎖可用。
- 官方 Nano 七檔雜湊通過；舊 Basalt 配方與權重保留。
- Basalt v0.11.0 已 vendored 進 Kestrel 樹。PRs 86–108 已合併進 `origin/main`。
- 官方目錄原生路徑：拒絕 `.basalt`；載入日誌為 restored BF16 projections, MXFP4 experts, no MXFP8 rewrite。本輪 KV 為 FP8。
- 第一次載入自動寫出 `model.lock`、`model.kir`、`execution.kplan`、`hash.receipt`。`c416726` 上第一次 `--check` 49.40 s；之後 `--check` 0.614 s；之後短生成 20.48 s。
- 啟動閘重讀布局身分與逐張量格式。未知格式或布局不符會整份拒絕。
- 執行期依 `model.kir` 紀錄映射張量。改過的 kir 在 GPU 前失敗。
- 短 greedy 可重播：prompt 28 ms，prefill 350 tok/s，decode 137.63 tok/s，VRAM 54740 MiB。
- 速度組中位數已量：chat32 prefill 837.84 / decode 138.53；mid512 7405.80 / 138.23；retrieve8190 11126.36 / 135.59。
- 同窗未改 Basalt 0.11.0 decode：short8 216.95；chat32 216.95；mid512 216.22；retrieve8190 209.15。
- 單路文字 API 在預設 Python 3.14.4、未安裝 `regex` 時通過。
- PR 108 接入 4096 寬 BF16 GEMV。同窗 decode 仍約 138 tok/s。
- 32k 與 1M 未在此 SHA 重測。

未滿足：

- 產品 decode 約 138 tok/s，同卡 Basalt 約 217 tok/s。不得宣稱 V1 完成。
- 產品路徑保持官方原生 BF16／MXFP4。先前口徑寫過：官方 BF16 路徑不必在量化格式不同時對上 Basalt MXFP8 包速度。同卡對標數字仍照實記錄。
- 配方組裝仍按官方張量名。`load_order` 已記錄，尚未驅動載入迴圈。
- 「完整 autotuner、NVFP4、EXL3 尚未實作」只描述 `c416726` 當時的範圍。#173 已有 Nano EXL3 執行路徑，現行優先級見 §1.1。
- Vision、工具、長文服務產品驗收、MTP 仍屬 V1.1。

### 歷史（2026-12-25，`67f581f`）

上一窗 `67f581f` 已能短生成、文字服務與同卡對標。當時文字 API 需安裝 `regex`；執行期尚未依 KIR 紀錄重建載入索引。第一次 `--check` 49.75 s；之後 `--check` 0.564 s；短 greedy decode 137.93 tok/s。

### 歷史（2026-12-24，合併前）

下列 Phase 2 數值 bisect 紀錄只描述合併前狀態，不再是現行阻塞。當時全詞表 `2e-3` 未過，文件寫「仍停在 Phase 2」。合併後的產品樹已能短生成、文字服務與同卡對標；現行阻塞是 decode 約 138 對 Basalt 約 217。

進行中（Phase 2，歷史）：

- **驗收方法改為 GPU-only（不再跑 CPU full-trunk／`native_cpu_logits.py` forward）。** 固定提示 `1,42`（2 列 logits）與 `1,42,42,1001`（4 列）；引擎 `--diag-serial-prompt --diag-logits`；對照僅 **讀取** 已凍結的 `ref2-bf16.f32`／`ref-bf16.f32`（舊 `ref.f32` 為修正前 oracle，勿用）。
- **GPU 自檢矩陣（隔離收據目錄 `p2-gpu-matrix`，run `p2-0155aacb`）：** 2／4 token 串行前綴 **replay 逐位**；`4[:2]` 與 2-token **一致**；4-token **batch 末列** 與 serial 第 4 列 **一致**；stderr 命中 `restored BF16 projections, MXFP4 experts, no MXFP8 rewrite`；專家 **100% VRAM**、TIER **0% CPU**。
- **對凍結 ref（2026-12-24 讀檔，詞表寬 262144）：** `--diag-serial-prompt --diag-logits`、提示 `1,42,42,1001`、`--spec 0`。`ref-bf16.f32`／`engine4.f32`／`p2bisect-engine4.f32` 都是 4,194,304 bytes。**top-1 4/4**（1035／1010／2142／1266）；**`atol=rtol=2e-3` 全詞表未過**——列 `max_abs≈[0.012, 0.869, 1.547, 0.929]`。把同一檔誤讀成 131072 寬會得到錯誤的 top-1 與列誤差，不得寫進驗收。
- **層間 bisect（讀既有 dump，不重跑 CPU trunk）：** 舊 `eng-dump2` 的 `*_ids*.i32` 仍全 0，不能當路由證據。修正 dump 後的 `eng-dump2b` 對 `ref-dump2` 各 202 檔、檔名齊、殘差 dump 皆 36,864 bytes（3 streams × 3072）。`t0_emb0`／`t1_emb0` 逐元一致。dump 點是 mixer 殘差寫回之後、該層 MoE 之前。token1 在 GDP 層 4 仍 `max_abs≈5.96e-8`；**SDSA 層 5 殘差已首超** `2e-3`（`max_abs≈0.0025907`，7 個 allclose 超界，全在 stream 1）；同層 MoE 放到 `≈0.01265`。token0 的 SDSA／MoE 層 5 仍低於門檻（`≈0.00198`／`≈0.00188`），首超在 **MoE 層 7**（`≈0.00463`）。其後放大，token1 末層 `mlp71` 約 `9.70`。`eng-dump3`／`ref-dump3` 仍空。收據：`p2-prefix/p2-sdsa5-vs-moe5.json`。
- **假說：** token1 首超發生在 MoE 層 5 之前，且 `t1_ids5`、`t0_ids5`、`t0_ids7` 專家 id 一致，因此這兩處首超不能歸到選錯專家。較後層 id 在殘差已漂移後才出現不一致（最早 `t0_ids16`），屬後果而非首因。現有 dump 只有殘差流，沒有 SDSA 內部 QKV／attention／KV，kernel 級首差仍未寫成可重現修碼規格。曾試 decode 改走 prompt experts，CUDA illegal access，已撤回。
- **SDSA 內點 dump 能力（2026-12-24 核對，未重跑 GPU）：** 現行 GPU dump 不能吐出 token1 SDSA 層 5 mixer 內點。`KESTREL_NATIVE_DUMP` 只在 `session_forward.cpp` 的 serial window（`rows==1`）把 `w.streams` 寫成 `t{pos}_{gdp|sdsa|moe|mlp}{layer}.f32`，外加 `t{pos}_ids{layer}.i32`；`--diag-dump` 未接到 mistral5。RTX5000 前綴收據目錄裡 `eng-dump2b`／`ref-dump2` 仍各 202 檔，標籤只有 emb／gdp／sdsa／moe／mlp／ids，沒有 `xa`／`qkv`／`att`／`upd`／KV／indexer 檔。`t1_sdsa5.f32` 仍是 36,864 bytes 殘差。官方來源 dump 走 `tests/native_cpu_logits.py` → `Attention12.step`，同樣只寫殘差。因此 **SDSA 內部張量仍無法隔離**；第一個超過 `2e-3` 的內點張量尚未測到。這次只讀既有 dump，沒有 GPU 重跑，故無重跑占卡樣本。查核時 RTX5000 鎖空閒、GPU `17 MiB`／`0%`、無 compute 程序。
  - **Dump 規格（只加診斷點，不改 kernel 算術；本輪未改碼）：** 當時雲端改碼做不到——那時的 `origin/main` 沒有 `third_party/basalt`。這是合併前限制；`c416726` 已含 vendored 核心。規格如下，只保留歷史。
  - 觸發：沿用 `KESTREL_NATIVE_DUMP`；條件維持 serial window、`rows==1`、非 batch。`KESTREL_NATIVE_DUMP` 已強制 direct path。至少 dump token0／token1 的 SDSA 層 5；可擴到全部 SDSA 層。既有殘差檔名與 36,864 bytes 契約不變。
  - GPU 幾何：`E=3072`，`n_head=16`，`head_dim=256`，`qd=4096`，`qkv.rows=4608`（Q\|K\|V = 4096\|256\|256），`idx_heads=4`，`idx_dim=128`，`idx_q.rows=512`，`idx_kw.rows=144`，`top_k=2048`。Decode 短前綴走 `sdsa_attend` 寫 `w.att`（官方 BF16 `attn_out`），不是 prompt 的 `sdsa_attend_rows`。`pos+1<=top_k` 時 `idx_scores` 直接返回，attention 讀 `0..pos`，不靠 `sel`。
  - GPU 檔（皆先 `cudaStreamSynchronize`，FP32 小端，除非註明）：`t{t}_sdsa5_xa.f32`（3072，mixer 讀入）、`_qkv.f32`（4608）、`_q.f32`（4096）、`_k.f32`（256）、`_v.f32`（256）、`_xln.f32`（3072）、`_iq.f32`（512）、`_kw.f32`（144）、`_qf.f32`（512）、`_qw.f32`（4）、`_kv.fp8`（該位置 cache 列，528 bytes）、`_idx.fp8`（132 bytes）、`_sel.i32`（2048）、`_att.f32`（4096）、`_upd.f32`（3072）。Host 解 FP8 只作對照，不改 device kernel。
  - 官方來源對照 dump（之後另做，不重產凍結 logits ref）：`Attention12.step` 增寫同 token／層的 reader 輸入、Q、K、V、context、output projection。該參考是稠密因果 attention、無 indexer；2-token 前綴上應對 GPU 的 QKV／att／upd／殘差。Indexer 內點只作 GPU 自檢。
  - 比較：同一 `atol=rtol=2e-3`，報第一個超界內點的檔名、`max_abs`、超界個數。未取得這組內點前，不開雲端 kernel 修碼單。
- Phase 2 **未通過**。全詞表 `2e-3` 未滿足。不得把 Phase 3 早啟收據當成通過。

Phase 3 早啟收據（Phase 2 未過，這些數字不算 Phase 3 通過）：

- 工況：`short8` 固定 ID（8 入）+ greedy **64 出**；官方目錄 + 暖啟重用 `native-dense`；三次 stdout **64 token ID 完全一致**（可重播）。
- 冷／暖 **prompt** 約 **62 ms／33 ms**（其中 batched prefill 7 tok 約 **54 ms／24 ms**）；**decode 64 tok ≈515 ms**（約 **124 tok/s**，非舊 Native ~25 tok/s 慢速級）。RAM expert tier 載入約 **12 s**；冷啟 wall 約 **16 s**（含載入與生成）。同卡 Basalt 包基線與完整 Phase 3 通過條款 **尚未** 齊。

`docs/dev-plan.md` 其餘章節舊 workflow 百分比僅作歷史對照。

## 11. 下一步

先依 §1.1 驗證 EXL3 專用候選。以下為官方 V1 持續追蹤的獨立驗收項目。

V1 仍未完成：`c416726` 同窗 decode 約 138 tok/s，Basalt 約 217 tok/s。產品路徑保持官方原生 BF16／MXFP4，不靠改回 MXFP8 過關。先前口徑寫過：官方 BF16 路徑不必在量化格式不同時對上 Basalt MXFP8 包速度。下一步重跑 [V1 支援聲明](v1-support.md) 的對標表前，先處理仍低於同卡 Basalt 的 decode。不把 32k 或 1M 寫成已在 `c416726` 重測。

中間層後續：載入索引已依 KIR 紀錄映射。配方組裝仍用官方 Nano 張量名；`load_order` 尚未驅動載入迴圈。完整 autotuner 與後續量化格式另開驗收。

核心修改仍走雲端工程 → 逐條讀完該 PR 的 Bugbot bug comment（§5.1）→ Mac 整合與來源包 → RTX5000 取鎖重測。
