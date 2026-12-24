# Kestrel 參考推論引擎

六個引擎提供不同的對照。看單卡 Nano 的完整路徑先讀 Basalt 和 Strata，查長文排名及遞迴拆分讀 TensorFold，查資料搬運讀 Hyperflare，查草稿回退讀 NeuralSplice，查低位元權重與雙機分片讀 REXL3。[工程知識庫](knowledge-base.md)按故障和方法 ID 列出驗證步驟及 Kestrel 的失敗紀錄。

| 問題 | 優先閱讀 | Kestrel 必須自己證明的事 |
| --- | --- | --- |
| L1 矩陣、L2 MoE | [Basalt](#basalt)、[Strata](#strata)、[REXL3](#rexl3) | 無損尺度、專家路由與歸約次序、單列不退步 |
| L3 注意力與 DSA 排名 | [Strata](#strata)、[TensorFold](#tensorfold)、[Basalt](#basalt) | 全歷史因果性、同分順序、精確保底、跨界後連續輸出 |
| L4 DeltaProduct | [TensorFold](#tensorfold)、[Strata](#strata)、[Basalt](#basalt) | 卷積邊界、分塊遞迴和最後狀態逐步一致 |
| L5 GPU 提交與同步 | [Hyperflare](#hyperflare)、[TensorFold](#tensorfold) | 釋放晚於最後讀取，重播與重置不污染下一筆，計時涵蓋等待 |
| L6 原生 MTP | [NeuralSplice](#neuralsplice)、[Strata](#strata)、[TensorFold](#tensorfold) | 關閉組、固定深度與自適應的完整成本，拒絕後下一步等值 |
| V2 分散式推論 | [REXL3](#rexl3)、[Hyperflare](#hyperflare)、[TensorFold](#tensorfold) | 權重與頁所有權、雙端加入、實際傳輸、錯誤排空及降級 |

調校次序以 [Roadmap](ai-lab-roadmap.md#v1-目前的實測順序) 為準。L2 停測，L3–L6 尚未啟動。這些設計可供獨立實作與比對，沒有加入上游程式、模型、執行相依或預設開關。

## 版本對照

時間均為台北。發版及研究提交取自 **2026-12-23 22:44** 的六庫查核。最右欄為 **2026-12-24 09:10** 共用庫該輪收錄的 Git 游標。短碼連到完整 SHA。發版固定對外版本，研究提交固定下文檔案，游標只說明同步到哪裡。三者都可能落後讀者查閱當日的上游。

| 公開倉庫 | 當時正式版與提交 | 研究時主線 | 隔日收錄游標 |
| --- | --- | --- | --- |
| [jesdga95/basalt](https://github.com/jesdga95/basalt) | [v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) · [14a54d72](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6) | [c31a4d04](https://github.com/jesdga95/basalt/commit/c31a4d04fe0d6d16e741544adfb501b4364a59c7) | [13d11c0b](https://github.com/jesdga95/basalt/commit/13d11c0b779ba23742e8a94578ce2666939e2db7) |
| [Niko1221/Strata](https://github.com/Niko1221/Strata) | [v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) · [715c2c3b](https://github.com/Niko1221/Strata/commit/715c2c3b1d19d4b87b1a930e20a3286d25765d11) | [715c2c3b](https://github.com/Niko1221/Strata/commit/715c2c3b1d19d4b87b1a930e20a3286d25765d11) | [b931c306](https://github.com/Niko1221/Strata/commit/b931c30634583e5db46bb8ef95433b13d588c249) |
| [ashhart/TensorFold](https://github.com/ashhart/TensorFold) | [v1.4.9](https://github.com/ashhart/TensorFold/releases/tag/v1.4.9) · [2e284b6f](https://github.com/ashhart/TensorFold/commit/2e284b6f843d9a2ccf9af8be1b7bb5c2e6ae1749) | [449f415a](https://github.com/ashhart/TensorFold/commit/449f415a9b2d336cabe5f77fcc308c2d1dca45a8) | [dfb4483f](https://github.com/ashhart/TensorFold/commit/dfb4483f3dac7bebf9fe2bfe7c3706802d00c1c8) |
| [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) | [v0.7.10](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.10) · [94820e10](https://github.com/NVIDIA/hyperflare-inference/commit/94820e10a32ce33f981276e3a321e67b62901800) | [11149c2c](https://github.com/NVIDIA/hyperflare-inference/commit/11149c2cb2ffa8f1763bb7945b9d45a3577f012e) | [4e6d6132](https://github.com/NVIDIA/hyperflare-inference/commit/4e6d6132939be2e2d032520883cae9939d4153a8) |
| [joshuaswarren/neuralsplice](https://github.com/joshuaswarren/neuralsplice) | [v1.1.0](https://github.com/joshuaswarren/neuralsplice/releases/tag/v1.1.0) · [3cf35b75](https://github.com/joshuaswarren/neuralsplice/commit/3cf35b7526cbc43489611965587bf49a8ccef7da) | [a0e06561](https://github.com/joshuaswarren/neuralsplice/commit/a0e06561221dd4618e96e6f6ed1f88c6aaef39f5) | [17d71c70](https://github.com/joshuaswarren/neuralsplice/commit/17d71c706a5cb3b1987bbcecacb5042e974075b8) |
| [REXL3/REXL3](https://github.com/REXL3/REXL3) | [v0.1.5](https://github.com/REXL3/REXL3/releases/tag/v0.1.5) · [ed252cc2](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) | [875944ea](https://github.com/REXL3/REXL3/commit/875944eaf2bb4d4c898a2467fa2d688e19a48025) | [bbc745b7](https://github.com/REXL3/REXL3/commit/bbc745b7f1a845fa18ee69189b9dcb61e8c5e04a) |

**查核範圍。** 本次離線對到六組發版提交、研究提交與游標的 Git 物件，以及研究提交下的 16 條檔案路徑。共用鏡像只有其中 10 份檔案內容，Strata 的 `ncx_spec2.inc` 另有相同物件的本機副本。Basalt 的 `session_forward.cpp`、`session_prompt.cpp`、`checkpoint_mistral5.py` 和 TensorFold 的 `kernels_seq.zig`、`kernels_dsa.zig` 沿用當時研究摘要，這輪只核到 Git 樹的路徑與物件 ID。發版說明及 PR 狀態亦按原查核時間解讀。

## Basalt

**從 Nano 端到端流程拆出單一變因。** [session_prompt.cpp](https://github.com/jesdga95/basalt/blob/c31a4d04fe0d6d16e741544adfb501b4364a59c7/src/models/mistral5/session_prompt.cpp) 區分短窗和長提示的分派，[session_forward.cpp](https://github.com/jesdga95/basalt/blob/c31a4d04fe0d6d16e741544adfb501b4364a59c7/src/models/mistral5/session_forward.cpp) 將矩陣、卷積準備與遞迴連在一起。[moe_ring.cu](https://github.com/jesdga95/basalt/blob/c31a4d04fe0d6d16e741544adfb501b4364a59c7/src/models/mistral5/kernels/moe_ring.cu) 建立專家分組、位置及權重指標。當兩列同時選中專家 A，運算可重用 A 的權重，但仍要把各列結果按原來的路由順序還原。Kestrel 已觀察到多列改善與單列退步並存，見 [L2 對照](knowledge-base.md#分組命中後仍然退步)。

- **排名反例。** [sdsa.cu](https://github.com/jesdga95/basalt/blob/c31a4d04fe0d6d16e741544adfb501b4364a59c7/src/models/mistral5/kernels/sdsa.cu) 有快速候選與精確回退。[47594035](https://github.com/jesdga95/basalt/commit/47594035629cc3073cafcf865a4cc1d6b95b1af7) 修補抽樣 top-k 清除計數前的等待。驗證時覆蓋同分、尾塊、跨界和候選不足，連續多次查排名與下一步輸出。單次首詞相同不足以排除同步錯誤。
- **資源反例。** [專家放置修補](https://github.com/jesdga95/basalt/pull/4127) 的離線規則對照固定 512 位專家、主卡可放 22、同儕 0、RAM 總槽 600、當下可用 511。主卡／RAM／檔案從 0／511／1 變成 22／490／0。這只驗證配置規則，仍缺相同前綴、SSD 讀取和實際速度配對。
- **精度邊界。** [checkpoint_mistral5.py](https://github.com/jesdga95/basalt/blob/c31a4d04fe0d6d16e741544adfb501b4364a59c7/tools/convert/checkpoint_mistral5.py) 的 GDP 與輸出頭另轉 MXFP8。Kestrel 保留來源混合精度。原機 0.10.0 的[同精度對照限制](native-sm120.md#首次單卡實測)仍在，不能用新版發版數據補足 TASK-041。

[Basalt v0.11.0 發版數據](https://github.com/jesdga95/basalt/releases/tag/v0.11.0)為作者在 RTX 5090、400 W、Nano、INT8 KV、`--spec 4`、自動配置下每版兩次量測。下面單位均為 tok/s。Kestrel 的 300 W、RTX PRO 5000、不同精度與輸入條件不在此表內。

| 作者工作負載 | v0.10.0 | v0.11.0 |
| --- | ---: | ---: |
| 對話解碼 | 270 | 377 |
| 散文解碼 | 274 | 375 |
| 結構化 JSON | 471 | 1,700 |
| 16K 提示 | 12,073 | 14,543 |
| 64K 提示 | 13,821 | 15,845 |

[查 Basalt 的方法與負例](knowledge-base.md#basalt)，特別是 `split-k-revert`、`expert-placement-free-ram` 和 `kv-prefix-page-ownership`。

## Strata

**按輸入形狀決定哪些工作可以合批。** [ncx_expert_grouped.inc](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/nemochonk/ncx/ncx_expert_grouped.inc) 以計數排序整理專家配對，每組最多 16 對。跨列重用需要扣除分組、還原與尾組成本。SM120 路徑涉及啟用值精度選擇，不能沿用它的數值容差。單列、全不同專家、高重疊與不足一組應分開驗。

- [ncx_dsa_prefill.cuh](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/nemochonk/ncx/ncx_dsa_prefill.cuh) 用 11、11、10 位的 radix 選列，最後按位置整理。對 Kestrel，要以完整排序檢查選中集合、邊界同分和因果順序。
- [ncx_gdp_prefill.cuh](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/nemochonk/ncx/ncx_gdp_prefill.cuh) 保存卷積區塊邊界，以 8 個 token 分塊做 Gram 相關的狀態更新。保留逐列參考，核對 7、8、9 列及跨塊續算，避免只看末列 token。
- [ncx_spec2.inc](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/nemochonk/ncx/ncx_spec2.inc) 用信心分桶估計再猜一步的收益。已花的草稿時間與下一次批驗價格都會影響決策，還要檢查 EOS、餘額與失敗後狀態。
- [暫存歸還問題](https://github.com/Niko1221/Strata/issues/10519)顯示借用緩衝時漏記寫入範圍，錯誤可能出現在下一筆。[嵌入複製修補](https://github.com/Niko1221/Strata/pull/10476)要求主機重用前確認兩路複製都完成。兩者都要測取消與重置。

[查 Strata 方法](knowledge-base.md#strata)。`glimmer-graph-parity` 採用另一個公開分支的候選，請沿方法連結查原提交。雙 RTX 3090 的 [PCIe 預填提案](https://github.com/Niko1221/Strata/pull/11172)在隔日查核仍開啟，不能用來估算單卡或 RoCE 的收益。

## TensorFold

**先確認後端、模型家族與切換點。** Nano CUDA 的 [kernels_seq.zig](https://github.com/ashhart/TensorFold/blob/449f415a9b2d336cabe5f77fcc308c2d1dca45a8/zig/src/families/nemochonk/cuda/kernels_seq.zig) 把 DeltaProduct 投影與遞迴分成 QKV、WY、MMA 等步驟。Kestrel 可以分段對照每塊的輸入與輸出狀態。投影合批後還須單獨量遞迴。

- **排名。** [kernels_dsa.zig](https://github.com/ashhart/TensorFold/blob/449f415a9b2d336cabe5f77fcc308c2d1dca45a8/zig/src/families/nemochonk/kernels_dsa.zig) 與 [31747c66](https://github.com/ashhart/TensorFold/commit/31747c6602b8543537d8b1aabf23d3e3e4cc2d57) 的 Metal 路徑以 80 分區、四輪 radix 做精確排名，另有多列評分。分派門檻為 32,768 keys。8K 曲線未覆蓋它，CUDA 也需自行確認分派、正確性和耗時。
- **工作區。** DeepSeek 的 [forward_prefill.zig](https://github.com/ashhart/TensorFold/blob/449f415a9b2d336cabe5f77fcc308c2d1dca45a8/zig/src/families/deepseek_v41/forward_prefill.zig) 在符合 k4、未啟用 `pf_tbo` 等條件下才共用暫存。先查最後讀取和預取流，再決定是否重用。此條件不可直接套給 Nano。
- **草稿。** [autoskip.zig](https://github.com/ashhart/TensorFold/blob/449f415a9b2d336cabe5f77fcc308c2d1dca45a8/zig/src/families/deepseek_v41/draft/autoskip.zig) 依實際成本停用及再次試探。[階梯成本案例](https://github.com/ashhart/TensorFold/commit/903e223f6be6a15e3dfb372da3e7ebd1daab9969)在固定人工成本下，平坦價格選 9 列，跨界加價改選 8 列。這個例子用來驗選擇邏輯，實機價格仍需逐組量。
- **反例。** [Metal 跨版輸出差異](https://github.com/ashhart/TensorFold/issues/11577)記錄 M5 Ultra、EXL3 三題父子版摘要均不同。缺完整生成和單一核心因果證據。即使同版草稿與普通解碼相同，也要保留跨版比較。

[查 TensorFold 方法](knowledge-base.md#tensorfold)，包括 `tp-agree`、`prefill-share` 和 `metal-greedy-reduction-order`。

## Hyperflare

**先判定時間花在等待、複製還是接收。** [transfer.rs](https://github.com/NVIDIA/hyperflare-inference/blob/11149c2cb2ffa8f1763bb7945b9d45a3577f012e/helios/src/offload/transfer.rs) 的 `TimedGate` 把等待從活動時間中分離。多 rank 成功時查最慢端的活動時間，缺少活動讀數而退回總時間時須標記測量來源。若只看到呼叫變長，還無法判斷裝置頻寬下降。

| 應分開記的事件 | 可排除的誤判 |
| --- | --- |
| CPU 讀檔、排隊、取得配額、提交 | 阻塞或檔案描述符不足被算進 DMA |
| 裝置開始與完成、同步、釋放緩衝 | 以入隊時間當作完成，或輸出尚未消費就覆寫 |
| 各 rank 完成、伺服端提交、客戶端接收 | 只取最快端、只看到換行或控制符就宣稱回覆加速 |

[WDDM 案例](https://github.com/NVIDIA/hyperflare-inference/pull/1400)涉及單一複製引擎、等待中的下載與尚未排入的上傳。把事件依賴畫清楚，再測延遲、取消和替代路徑。Windows 上的結果不能推算 Linux 上的效能。[查 Hyperflare 方法](knowledge-base.md#hyperflare)，包含 `transfer-clocks`、`batch-release` 及 `cluster-local-rank-selection`。

## NeuralSplice

**以每輪實際提交量評估草稿深度。** [adaptive_k.zig](https://github.com/joshuaswarren/neuralsplice/blob/a0e06561221dd4618e96e6f6ed1f88c6aaef39f5/layer-splice/native/splice-core/src/adaptive_k.zig) 使用接受情形和整輪牆鐘成本調整 K，收益不足暫停，之後再探測。測量時保留完全關閉、固定 K、自適應三組。每組必須先證明 token、文字、結束原因與下一輪狀態相同。

- **K=0 是狀態轉換。** [PR 333](https://github.com/joshuaswarren/neuralsplice/pull/333) 修正先走一般解碼推進位置後，仍沿用預填時草稿的問題。隔日研究以原作者 RTX 3090、Qwen4-35B-A3B-Compact、INT8 KV 的原始紀錄重算，短題由 6/24 一致變為兩組各 24/24。兩組修補在合成 240K 各 9/9，舊版缺相同長題，不能算長文增益。
- **成本會受偶發停頓影響。** [PR 332](https://github.com/joshuaswarren/neuralsplice/pull/332) 的配對估計取最近五對中位數，至少四對才報價。分開注入一次停頓與持續變慢，避免控制器忽略長期變化。這是控制策略的檢查，未證明 Kestrel 的合適窗口。
- **交接要驗收實際內容。** [深前綴驗證](https://github.com/joshuaswarren/neuralsplice/pull/318)與[截斷回覆處理](https://github.com/joshuaswarren/neuralsplice/pull/336)分別針對深層分派和傳輸完整性。混合模型還要一起復原 KV、DeltaProduct、卷積和提交位置，任一項缺失就須重算。

[查 NeuralSplice 方法](knowledge-base.md#neuralsplice)。`strata-q4-prepared-draft` 依來源歸在此處。Kestrel 已有[短輸出反例](knowledge-base.md#草稿策略的基準)，原生 L6 仍待驗。

## REXL3

**從低位元格式追到每端的實際權重。** DeepSeek V4.1 的 [device.rs](https://github.com/REXL3/REXL3/blob/875944eaf2bb4d4c898a2467fa2d688e19a48025/crates/model/src/families/deepseek_v41/device.rs) 提供裝置端專家與權重布局的參考。核對碼本、尺度、軸序、區段偏移與實際位寬，再確認路由讀取的描述表。半整數位寬可用兩倍位寬 K2 表示，Gate 和 Up 需各自確認步距。

1. 用獨立 CPU 解包對照全零、跨塊末位、等長區段交換及混合位寬。能辨認格式，只證明已通過掃描。
2. 在 384 專家、兩端各 192 的研究案例中，查 191 和 192 交界的全域到本地映射。分列分片、複製、串流及額外預測頭。先對照單端投影與路由，再驗兩端同步、實際傳輸和失敗回收。
3. [PR 252](https://github.com/REXL3/REXL3/pull/252) 的 `c02db626` 候選將 checkpoint 宣告的 524,288 與執行上限 262,144 分開。當時只核到公開修補內容，缺雙槽和逐題完整證據。這兩個長度都不能當作 Kestrel 的可用容量。
4. [Mistral5 TP2 候選](https://github.com/REXL3/REXL3/pull/235)只能提供查核方向。Kestrel 的雙機條件另見[雙 DGX 環境與連線](dual-dgx-access.md)及[架構](architecture.md)。單卡原生 Nano、DeepSeek EXL3 與其他 BF16 封裝分別驗收。

[查 REXL3 方法](knowledge-base.md#rexl3)，優先看 `rexl3-ownership`、`rexl3-identity`、`rexl3-runtime-context-ceiling` 和 `rexl3-prefix`。

## 如何重查來源與更新判斷

1. 本冊取用 12 月 23 日六庫研究及 AI Lab 共用庫 `bc3eed08` 的 `validation/engine-distill/library-round-20261224-0910/receipt.md`。該輪 Git 游標已記錄，兩次同步仍回傳 1，Basalt 有 37 筆、TensorFold 有 40 筆 T-9 紀錄未辨識。保留缺口，不能據此推論所有事件已審完。
2. 已有共用庫的環境可從 Kestrel 根目錄執行 `python3 -B tools/review_prefill.py "$T42_ROOT"`，其中 `T42_ROOT` 指向既有共用庫工作樹。此[唯讀工具](../tools/review_prefill.py)只看 Basalt、Strata、TensorFold 三庫與工具內較早基線。一般模式 0 表示未見變動，1 表示有差異，2 表示無法完整核對。本輪三庫均有變動且缺部分 patch，退出 2。工具不更新游標。
3. 檢查特定來源可在現有 bare 鏡像用 `git --no-lazy-fetch --no-optional-locks -C "$MIRROR" ls-tree "$SHA" -- "$SOURCE_PATH"`。對照上表完整 SHA 和相對檔案路徑，另用 `git --no-lazy-fetch --no-optional-locks -C "$MIRROR" cat-file -e "$SHA:$SOURCE_PATH"` 確認檔案內容物件存在。缺物件時保留未核標記。
4. 更新時先查撤回、反例、修補和實際合入的版本，保留舊觀察點。比較引擎時固定硬體、功率、權重版本、精度、KV、輸入 ID、真正輸出、終止、草稿策略、請求狀態和計時範圍。六庫尚缺同條件的完整橫向量測。將獨立重播的結果按[知識庫紀錄格式](knowledge-base.md#如何補一筆可重播的知識)回饋，不能把不同硬體的數字相除當作加速比。
