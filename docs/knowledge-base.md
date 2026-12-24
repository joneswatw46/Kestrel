# Kestrel 工程知識庫

遇到退步時先按症狀查下表，再用方法 ID 找反例和驗證步驟。**目前只通過 L1 矩陣調校，L2 兩輪未過，末版只建置，維持停測。** 本冊保留研究與實測的適用條件。工程進度看 [Roadmap](ai-lab-roadmap.md)，執行與放行條件看[引擎規劃](engine-plan.md)和[驗證計畫](validation-plan.md)，上游版本及原始碼看[參考推論引擎](reference-engines.md)。

## 從症狀找證據

| 症狀 | 第一個對照 | 延伸查核 |
| --- | --- | --- |
| MoE 命中增加，生成卻變慢 | 分開量多列與單列，按實際分派比耗時 | [L2 兩輪反例](#分組命中後仍然退步)、[專家放置](#basalt) |
| 提示變長，預填越來越慢 | 先找稀疏選列開始前是否已掉速，再查回讀和同步 | [七點曲線](#長文變慢的分界)、[計時](#hyperflare) |
| 第一次正確，取消或換圖後錯誤 | 同一程序 A、B、A 和每次全新程序比，定位第一個不同位置 | [混合狀態](#重用後才出錯)、[影像與圖重播](#strata) |
| 第一名 token 一樣，接續卻分歧 | 先比全分數、路由順序及儲存精度，從下一列往回查 | [跨版等值](#tensorfold)、[推測解碼](speculative.md) |
| 草稿接受率高，牆鐘時間反而增加 | 同一題保留完全停用組，按實際提交量算成本 | [短輸出對照](#草稿策略的基準)、[深前綴與回退](#neuralsplice) |
| 模型可載入，長文或多路卻配置失敗 | 逐機對帳實際配置、預留、峰值及可用頁數 | [容量判讀](#容量與併發)、[格式和分片](#rexl3) |
| 權重打不開或服務回覆不完整 | 分開查檔案額度、讀取、生成、送達、取消與排空 | [描述符](text-fd.md)、[錯誤復原](text-recovery.md)、[串流取消](text-cancel.md) |

## Kestrel 已知案例

### 分組命中後仍然退步

[逐層配對實測](native-sm120.md#逐層配對實測)使用 RTX PRO 5000 72 GB、300 W、SM120 TP1、Nano 95B `8b1fcd46` 原始混合精度。每輪同版 A/B 交替，8 入四對、512 入兩對，固定 64 出。分首次與常駐重置，以下只取**常駐重置**。各輪 24 筆共 1,536 個 ID 都符合參考值，仍須逐項判斷速度。

| 變因 | 8 入／512 入的中位數變化 | 如何決定 |
| --- | --- | --- |
| L1 `7e866a9` 預排尺度 | TTFT −0.803%／−0.856%，Prefill +0.827%／+0.864%，Decode +1.527%／+1.781% | 三項都改善。確認尺度無損，64 個矩陣多用 1,920 MiB。作為 L2 對照 |
| L2 `72e5f37` 同專家配對 | TTFT +3.911%／+4.266%，Prefill −3.835%／−4.092%，Decode −0.115%／−0.218% | 分別命中 581／36,011 對，仍全面退步。未取得各項成本的硬體計數 |
| L2 `a96c479` 每次讀完整位元組 | TTFT −2.244%／−2.123%，Prefill +2.347%／+2.170%，Decode −0.861%／−0.450% | 每筆 1,764 次單列呼叫沒有跨列重用，解碼全部配對變慢。保留 L1 |
| L2 `8e315e1` 單列回到對照核心 | 建置退出 0，`test_exit=null` | 權重核對中止，沒有 GPU 推論或 A/B。`KESTREL_SM120_GROUP` 預設關閉 |

若另獲復測授權，先核實分派與完整輸出，再檢查首詞、預填和持續解碼是否同時改善。對照時按當輪兩臂中位數算 `(B/A − 1) × 100%`。TTFT 越小越好，另外兩項越大越好。禁止把不同輪次的百分比相加。

### 長文變慢的分界

[固定前綴曲線](native-sm120.md#固定前綴曲線)的 `67502d2` 使用 GDP、WARP、每塊 8 列，清空 KV，不復用前綴。七個長度為 8、32、128、512、1,024、4,096、8,192。每個長度各一筆首次和重置，每筆只生成一個 ID。

- 首次主幹在 128、512、8,192 入依序為 44.356、39.7156、19.9177 tok/s。跨過 2,048 才走完整歷史稀疏選列。較短區間已掉速，DSA 無法單獨解釋整條曲線。
- 4,096 和 8,192 入的排名回讀分別為 201,916,416 和 605,749,248 B。每次輸出回讀另計 8 B。應分開記裝置事件、等待、排名回讀及計時外診斷，再以完整排名、同分順序和因果位置核對移除回讀後的結果。
- [主幹計時](../bench/prefix.cu)的 `trunk_tps` 用輸入數除以主幹事件秒數，含流上等待。[請求計時](../bench/native_metrics.hpp)的 `prefill_inclusive_tps` 用輸入數除以 TTFT。載入另列。64 出用首詞後 63 個間隔計 Decode，單輸出沒有可計算的持續解碼率。

### 重用後才出錯

[圖文歷史](vision.md)與[前綴重用](text-prefix.md)要核對實際內容。即使兩題的文字 ID 完全一樣，替換同尺寸圖片仍可能改變第一個可共用的位置。按以下順序縮小範圍。

1. 建立各自乾淨的 A、B 參考。只改一張圖、順序或一個位置，固定模型、模板、adapter、權重與精度。
2. 同槽執行 A、B、A，分別在完整結束、取消、頁界和草稿拒絕後重用。記下已提交位置、快照世代及仍在使用緩衝的工作。
3. 比對注意力 KV、DeltaProduct、卷積狀態和下一列完整 logits。出現第一處偏差時保留該層輸入、路由、尺度與歸約順序。復原不完整時丟棄命中，從乾淨狀態重算。只看到路由器保留前綴不足以計算節省量。

### 草稿策略的基準

[九筆原始計時](results/t37-cpu-policy.csv)在 RTX PRO 5000 72 GB、300 W、Nano 95B、單圖加文字下，每組三次，各提交 12 個 ID。使用已錄提議和 CPU 選深，時間含程序啟動與退出。[測試限制與成本](speculative.md#rtx5000-結果)

| 策略 | 端到端中位數 | 內部解碼中位數 |
| --- | ---: | ---: |
| 關閉草稿 | 9.042 s | 2.073 s |
| 固定深度 3 | 10.141 s | 3.191 s |
| 自適應 | 9.273 s | 2.296 s |

自適應比固定策略省 8.6%，仍比停用慢 2.6%。保留一般解碼。原生 MTP 須另驗。每輪以最終提交數除以整輪牆鐘時間，分項記草稿、驗證、複製、回退、排程及重疊。測首個與中途 K=0、全拒絕、部分接受、全中、EOS 及餘額不足，對照無草稿的下一步，避免只統計命中。

### 容量與併發

RTX5000 分列獨立顯存與主機 RAM。Spark 的 CPU、GPU 共用記憶體，同一配置只計一次。TP2 分 rank 記錄，先找限制較緊的一端。保留理論值、配置器預留、實際在用、取樣峰值和可用頁，標明取樣週期與單位。

- 先從可支配預算扣除常駐權重、工作區、圖、遞迴、卷積、其他服務及安全餘量，再按整頁成本向下取整。已包含在配置池內的部分避免重扣。K、V、尺度、頁表、碎片和共享頁各自對帳。以實際可分配頁數覆核估值。
- 同硬體、權重、品質和延遲要求下，固定上下文增加併發，找可持續路數。再固定併發拉長每路上下文，保留最長合格點及第一個失敗點。同步記 TTFT、每路速率、最長停頓、錯誤與回收。載入成功和單次顯存採樣無法證明[六路各 256K](validation-plan.md#六路各-256k-的容量判定)。

## 方法與反例索引

來源為 AI Lab 共用工程知識庫 `bc3eed08` 的 `lookup --target kestrel`，採用 2026-12-24 台北 09:10 輪。共 **103 項**，其中六個上游來源共 102 項，另有 1 項本地排程經驗。方法 ID 連到一個來源，旁列共用庫記錄的版本指紋 `pin` 前八碼。來源可為較早提交、修補提案或分支，與發版、觀察點及收錄游標分開。未合入的候選和缺少本地物件的版本依原始研究記錄，不能視為目前上游行為。

**紀錄欄依序為通過／失敗／混合的筆數**，依目標與 run 去重。12 項合計 50 筆（30／13／7），含 CPU、合成資料及局部結果，逐筆適用範圍不同。「待驗」為其餘 91 項在這份查詢沒有 Kestrel 目標紀錄。研究重播、其他引擎的通過和 Kestrel 驗收分開。以下是驗證方法，沒有啟用任何候選。

[Basalt](#basalt) · [Strata](#strata) · [TensorFold](#tensorfold) · [Hyperflare](#hyperflare) · [NeuralSplice](#neuralsplice) · [REXL3](#rexl3) · [本地排程](#本地排程)

### Basalt

[引擎資料](reference-engines.md#basalt) · 10 項

| 方法與版本 | 要防的問題 | Kestrel 如何驗 | 紀錄 |
| --- | --- | --- | --- |
| [muse-port](https://github.com/jesdga95/basalt/commit/5d272a8b304dc57021ffc8b32cb2aaf9f8b58d6d) `a4cfc94f` | 文字串流通過只覆蓋一條路徑 | 固定模板與 ID，逐層對 CPU，另驗工具、圖像及續接。 | 5／3／0 |
| [muse-kv](https://github.com/jesdga95/basalt/commit/e89bb6c2bb598cc4eefad1fad39c38011656a238) `a4cfc94f` | 權重量化不會同比縮小全部 KV | 按層分列 K、V、尺度和未量化部分，再核配置實占。 | 待驗 |
| [split-k-revert](https://github.com/jesdga95/basalt/commit/f97b551d54b09c7b19ffc33013d03cba27904546) `a4cfc94f` | 短題沒變，另一格式的長文預填卻退步 | 固定歸約順序，跨分塊寬度、格式與長度測每列誤差及耗時。 | 0／1／0 |
| [scheduler-swap](https://github.com/jesdga95/basalt/commit/1e8f5bf99957cd12030f4aaaa3405a1907bd6d13) `a4cfc94f` | 模型切換排程後可能多付單路成本 | 先比重置、取消與單路延遲，再查混載的停頓。 | 待驗 |
| [peer-budget](https://github.com/jesdga95/basalt/commit/437b32bacc1cf92d14966d8b0cf2aa079c29a03f) `a4cfc94f` | 權重可放，啟動仍可能缺工作區 | 逐裝置核對餘量，加入峰值工作區，測剛好容納及少一頁。 | 待驗 |
| [expert-placement-free-ram](https://github.com/jesdga95/basalt/pull/4127) `18ce7f6e` | 總 RAM 掩蓋當下可用槽不足 | 固定 GPU 上限，改動可用槽，核對專家實際落在 GPU、RAM 或檔案的數量。 | 待驗 |
| [kv-prefix-page-ownership](https://github.com/jesdga95/basalt/pull/2511) `bf6f4dfc` | 部分頁覆寫污染共用前綴 | 在頁界前後縮短再寫入，檢查舊映射、引用計數、遞迴與卷積快照。 | 待驗 |
| [grammar-fallback-observability](https://github.com/jesdga95/basalt/pull/3916) `d2c44949` | 不支援的 schema 可能退回無約束輸出 | 分開驗警告、拒絕和回覆的實際格式，保留不合法工具參數樣本。 | 待驗 |
| [draft-truncation-state](https://github.com/jesdga95/basalt/pull/3382) `3f0deaa1` | 截短後已丟棄的候選仍留在索引 | 在每個拒絕點清查佇列與索引，取消再用時對照新程序下一步。 | 5／1／0 |
| [prompt-reserve](https://github.com/jesdga95/basalt/commit/3bb5ea2ce7cca2a7848c9f372d27fdd9ea9cc025) `a4cfc94f` | KV 與專家常駐擠壓長提示暫存 | 量預填峰值及釋放時刻，再核對保留空間對解碼和選讀的影響。 | 待驗 |

### Strata

[引擎資料](reference-engines.md#strata) · 13 項

| 方法與版本 | 要防的問題 | Kestrel 如何驗 | 紀錄 |
| --- | --- | --- | --- |
| [strata-pool-restore](https://github.com/Niko1221/Strata/commit/04fead52f0d02db8fd803fd8061823343f2bc03d) `5e99cab0` | 借用的暫存歸還不完整，下一筆才異常 | 長文 A、短文 B、再 A，加入取消與只預填，檢查所有寫入上界及有限值。 | 待驗 |
| [strata-image-prefix](https://github.com/Niko1221/Strata/commit/962e75c2b8a55b54828bc4dfb1c5880937021fcf) `5e99cab0` | 相同 token 可對應不同圖片 | 替換或交換等尺寸圖片，從第一個不同影像位置重新計算，對照完整重播。 | 5／0／0 |
| [strata-peer-budget](https://github.com/Niko1221/Strata/commit/962e75c2b8a55b54828bc4dfb1c5880937021fcf) `5e99cab0` | 雙卡不足時可能只有單卡加 RAM 在跑 | 注入配置拒絕，記實際裝置及降級原因，雙卡另驗。 | 待驗 |
| [strata-spec-cost](https://github.com/Niko1221/Strata/commit/3f5560e1cfdced571d88902453067c1e22a56c13) `5e99cab0` | 再多猜一步的邊際收益隨請求而變 | 逐輪記已付草稿時間、接受機率、下一次驗證和回復成本，比每毫秒提交量。 | 待驗 |
| [strata-nvfp4-dequant-revert](https://github.com/Niko1221/Strata/commit/17a2822f15517354f24d9bb75e02f1c5ae6476d9) `17a2822f` | 宣稱逐位等值的快速路徑遭撤回，原因待核 | 保留被撤及恢復版本，以相同格式逐塊核對碼字、尺度及 logits。 | 待驗 |
| [pinned-embedding-copy-fence](https://github.com/Niko1221/Strata/pull/10476) `112694e6` | 非同步複製未完成，主機緩衝已重用 | 延後一路完成事件，交替兩張圖，確認所有複製完成後才能改寫。 | 待驗 |
| [split-gguf-completeness](https://github.com/Niko1221/Strata/commit/715c2c3b1d19d4b87b1a930e20a3286d25765d11) `715c2c3b` | 只找到第一個分片仍可能缺權重 | 在交給載入器前核對全套編號、長度和重複項，測缺末片。 | 待驗 |
| [strata-graph-logit-state](https://github.com/Niko1221/Strata/commit/dcdffb052c29d7268b7ada8e3e761ba32f438170) `dcdffb05` | 相同窗長的不同計算圖共用錯誤狀態 | 切換等寬但不同驗證範圍的圖，逐列核對 logits 與有效範圍。 | 待驗 |
| [strata-graph-logit-state-fix](https://github.com/Niko1221/Strata/issues/10774#issuecomment-7974397691) `1c8ea6eb` | 修補後仍須驗證實際重播的圖與世代 | 比較直接執行、擷取與重播，重現縮容、取樣、復容。沒有圖時只驗隔離。 | 待驗 |
| [glimmer-swa-live-ring](https://github.com/Niko1221/Strata/commit/213074c4da1b9ff1544ee2a85cd7f1c73c6336a3) `213074c4` | 短前綴滑窗下界可能為負 | 分列合法歷史、已初始化上界與真正淘汰位置，核對環形緩衝回繞。 | 待驗 |
| [glimmer-graph-parity](https://github.com/cobra91/Strata-DualGPU/commit/0f81689795962f40b3334f52d00d9cb6c5705876) `0f816897` | 只核對第一名會漏掉圖切換漂移 | 固定圖文及槽世代，比完整 logits、下一步狀態和擴縮前後結果。 | 待驗 |
| [family-context-warning](https://github.com/Niko1221/Strata/commit/c00c783b3e4135e668094ab8594f035ccc50b63e) `c00c783b` | 通用上下文警告蓋過模型家族限制 | 分開核對模型宣告、家族覆寫、實際配置與越界拒絕。 | 待驗 |
| [vision-reader-placement](https://github.com/Niko1221/Strata/commit/7c98495a367b22cd968bb46f0a474058dbaf377b) `7c98495a` | 自動放置可能選到能力不足的裝置 | 在相同圖文下比較顯式與自動選擇、配置峰值、分段和下一步。 | 待驗 |

### TensorFold

[引擎資料](reference-engines.md#tensorfold) · 12 項

| 方法與版本 | 要防的問題 | Kestrel 如何驗 | 紀錄 |
| --- | --- | --- | --- |
| [tp-agree](https://github.com/ashhart/TensorFold/commit/eb96eaf33b80310a434f4936124b5c66c6ef7170) `f9e247ad` | 近同分路由讓各 rank 按不同索引打包 | 逐 token 對 CPU，檢查排序、位移和長度，另驗容量不足的退路。 | 1／1／0 |
| [tp-unwind](https://github.com/ashhart/TensorFold/commit/eb96eaf33b80310a434f4936124b5c66c6ef7170) `f9e247ad` | 正常路徑可用，初始化部分失敗後無法重試 | 分別中斷建立及推進，核對釋放次序與同程序重試。 | 待驗 |
| [prepared](https://github.com/ashhart/TensorFold/commit/cf136927d8c4961403dbfdc906c87d97df5cb34f) `f9e247ad` | 來源缺失時，預處理映像可能過期 | 先對原生載入逐位比對，再測錯版本、缺片與拒用不相符的映像。 | 待驗 |
| [working-set](https://github.com/ashhart/TensorFold/commit/56800b60fc37ce8e982dd9e1a70644cbb647112c) `f9e247ad` | 偶發慢輪可能來自延後配置 | 對齊每輪配置器高水位與停頓，分開記常駐、預留及臨時追加。 | 待驗 |
| [cache-revert](https://github.com/ashhart/TensorFold/commit/a5f518b4834af8b33ef81539a4630707ba05ddd5) `f9e247ad` | 輸出相同仍可能付出更高的淘汰成本 | 先核分岔 logits，再量命中、重新預填和尾延遲，保留撤回前後對照。 | 3／0／1 |
| [metal-greedy-reduction-order](https://github.com/ashhart/TensorFold/pull/11525) `a61028d1` | 同版草稿與純解碼一致，跨版卻漂移 | 同時比父子版、單列和批列，使用 CPU 與原 GPU 路徑找第一處差異。 | 待驗 |
| [draft-verify-staircase](https://github.com/ashhart/TensorFold/commit/903e223f6be6a15e3dfb372da3e7ebd1daab9969) `903e223f` | 批驗跨過 tile 邊界時成本跳升 | 在切換點前後各加一列，記實際分派和提交數，回放下一狀態。 | 待驗 |
| [cpu-pool-generation-reuse](https://github.com/ashhart/TensorFold/commit/b1efbbc91388dc7bd7c3bcf9651209a9d522e13c) `b1efbbc9` | 遲到的工作者可能寫入重用的世代 | 縮短世代計數範圍，延遲舊回呼至重啟後，確認無法提交。 | 待驗 |
| [paired-snapshot-drop](https://github.com/ashhart/TensorFold/commit/ddf68f8f39d87fccd03c70ec7971b3be0e80a854) `ddf68f8f` | 成對快照建立成功，淘汰時卻缺清理空間 | 注入資源不足，核對兩端釋放及下一筆可用空間。 | 待驗 |
| [ssd-pack-pair-publication](https://github.com/ashhart/TensorFold/pull/11391) `51a71cbf` | 資料和清單可能分屬不同世代 | 在兩檔發布中途停止，舊讀者仍須一致，新讀者拒絕混用。 | 待驗 |
| [prefill-share](https://github.com/ashhart/TensorFold/commit/6d33a5337c9cf6d64015590107990f2718eead74) `961e18b7` | 預填和逐步推論可能重複配置工作區 | 標記每個切片的最後讀者，逐流核對完成事件與重用後的狀態。 | 1／0／0 |
| [dflash-boundary](https://github.com/ashhart/TensorFold/commit/1a8f689f6ede06450eab11f617e4c237338f42b3) `87761725` | 草稿邏輯可能綁死某模型的狀態 | 先用單一狀態容器驗重置、拒絕與恢復，再換模型核對邊界。 | 待驗 |

### Hyperflare

[引擎資料](reference-engines.md#hyperflare) · 13 項

| 方法與版本 | 要防的問題 | Kestrel 如何驗 | 紀錄 |
| --- | --- | --- | --- |
| [descriptor-pressure](https://github.com/NVIDIA/hyperflare-inference/commit/9710cadc3e351c947bfcaa06b69e1a068d91a7f1) `bfb4bde5` | 開檔失敗也可能是描述符耗盡 | 區分額度、資料錯誤與系統呼叫，模擬失敗後在同程序重試。 | 1／2／0 |
| [transfer-clocks](https://github.com/NVIDIA/hyperflare-inference/commit/21a18ffb2ea8adff28a959a2c1f9054b59b1e345) `bfb4bde5` | 排隊、同步與傳輸耗時混在一起 | 分開記 CPU 讀取、等待、提交、裝置事件、完成與接收時刻。 | 1／0／2 |
| [batch-release](https://github.com/NVIDIA/hyperflare-inference/commit/bfb4bde50ef2a8424d894a5af4c80b39ee569bb9) `bfb4bde5` | CPU 輸出拖住 GPU 複製配額 | 按最後一次使用事件回收複製緩衝，延遲 CPU 消費並核對下一 token。 | 1／0／0 |
| [wddm-copy-queue-liveness](https://github.com/NVIDIA/hyperflare-inference/pull/1400) `61214eb7` | 共用複製引擎時等待可能擋住解除等待的工作 | 核對上下載入隊順序和依賴。目標沒有相同拓撲就只重播事件順序。 | 待驗 |
| [multirank-grammar-frame](https://github.com/NVIDIA/hyperflare-inference/pull/1364) `e3fd1a29` | 受限取樣狀態在各 rank 分歧 | 逐 token 比較遮罩和選取，注入失敗後確認各端都清除舊狀態。 | 待驗 |
| [memory-topology-slot-fallback](https://github.com/NVIDIA/hyperflare-inference/pull/1359) `1d6fb03d` | 最大併發預留壓縮單路上下文 | 按獨立顯存與共享記憶體分組，少一槽重算每路可用頁。 | 待驗 |
| [serving-plan-live-selector](https://github.com/NVIDIA/hyperflare-inference/pull/1348) `beeae16a` | 離線容量表和實際啟動選項不同 | 固定相同輸入，逐一比對預測配置、實際槽數、保留量和拒絕原因。 | 待驗 |
| [cluster-local-rank-selection](https://github.com/NVIDIA/hyperflare-inference/pull/1255) `5f93a3b2` | 每機只有一張卡也可能組成 TP2 | 對照單機、只到一個 rank、兩端到齊三種結果，核對全域成員。 | 待驗 |
| [vision-worker-drain](https://github.com/NVIDIA/hyperflare-inference/commit/93e364880904bc54a4276884cb95db15ea88933e) `93e36488` | 請求取消後背景影像工作仍在讀取 | 延後完成事件並注入排空失敗，確認舊圖不外洩、資源不提前釋放。 | 待驗 |
| [mapped-host-registration](https://github.com/NVIDIA/hyperflare-inference/commit/22853e7540442a10958619f8ce3394e18d464ea2) `22853e75` | 主機記憶體註冊範圍可能跨越配置 | 逐段核對起訖、配置來源與端點，有圖時再驗擷取及重播。 | 待驗 |
| [vision-contract-rollback](https://github.com/NVIDIA/hyperflare-inference/commit/33021410b8572389d2fa66d41fcac45754c36e56) `33021410` | 前處理和配方辨識一起撤回，原因難分 | 逐一切換輸入格式、影像位置及配方，保留能定位首錯的最小案例。 | 待驗 |
| [h2d-batch-fallback](https://github.com/NVIDIA/hyperflare-inference/pull/1301) `4c89a8c9` | 驅動提供介面，批次搬運仍可能失敗 | 對照逐筆與批次的完成事件、釋放和首步 logits，測退回途中失敗。 | 待驗 |
| [export-fd-preflight](https://github.com/NVIDIA/hyperflare-inference/pull/763) `8fa8a56a` | 預檢通過後仍可能耗盡描述符 | 測額度不足、無 procfs 與競爭失敗，查有無半成品和資源殘留。 | 待驗 |

### NeuralSplice

[引擎資料](reference-engines.md#neuralsplice) · 28 項

| 方法與版本 | 要防的問題 | Kestrel 如何驗 | 紀錄 |
| --- | --- | --- | --- |
| [reflex-depth](https://github.com/joshuaswarren/neuralsplice/commit/c3e39dca311d1faaa8f2d5180ff7b71abea5bda0) `8560b36a` | 低接受率下固定深度浪費驗證 | 先驗混合狀態提交，再比停用、固定、自適應，短輸出不試超出餘額的深度。 | 1／0／4 |
| [managed-reflex](https://github.com/joshuaswarren/neuralsplice/commit/5e11f46d0545baca467a83e52c294a17ce5615ab) `8560b36a` | 受管工作者的草稿成本超過省下的時間 | 逐請求累加草稿、驗證、提交與回復，核對停止草稿後的成本和輸出。 | 待驗 |
| [hybrid-commit](https://github.com/joshuaswarren/neuralsplice/commit/e01f5804f9d555c42393937f3fca4a30a218bee4) `8560b36a` | 輸出截斷時模型可能已推進 | 在每個拒絕位置還原 KV、DeltaProduct、卷積游標，核對補正及下一步。 | 6／5／0 |
| [advisory-budget](https://github.com/joshuaswarren/neuralsplice/commit/81cc4ec953db3ed372de814b6fa1188bdb2378ba) `8560b36a` | 排隊期間外部建議可能過期 | 注入遲到和失聯，以本地時間預算繼續排程，記實際延遲。 | 待驗 |
| [xkv-cost](https://github.com/joshuaswarren/neuralsplice/commit/72000133a103cf11b934e8f2812ff0c76b6d637b) `8560b36a` | 跨機交接可能比完整預填更慢 | 先證明全狀態可重建，再計入序列化、等待、傳輸、復原與失敗重算。 | 待驗 |
| [strata-q4-prepared-draft](https://github.com/joshuaswarren/neuralsplice/pull/333) `912508d9` | K=0 推進後仍取到舊草稿 | 在首輪和中途停用再恢復，檢查預備草稿失效、提交位置和下一步。 | 待驗 |
| [draft-budget-stall-resistance](https://github.com/joshuaswarren/neuralsplice/pull/332) `3579b8ab` | 單次停頓扭曲後續成本估算 | 分別注入尖峰和持續變慢，對照配對樣本的中位數與決策恢復時間。 | 待驗 |
| [native-handoff-cut-reply](https://github.com/joshuaswarren/neuralsplice/pull/336) `83eeae1a` | 截斷的 HTTP 回覆可能被當成完成 | 對照已提交數和實際接收數，截斷須報錯，清理失敗的槽不可重配。 | 待驗 |
| [parity-ledger-retention](https://github.com/joshuaswarren/neuralsplice/pull/324) `a0e06561` | 複製收據改變時間戳，可能讓失敗失效 | 反轉修改時間並重載，保留失敗歷史，核對准入結果。 | 待驗 |
| [receiver-aware-kv-recompute](https://github.com/joshuaswarren/neuralsplice/pull/331) `d3b421dc` | 接收端重算部分 KV 可能破壞混合狀態 | 先對完整預填逐列比對，不支援近似復原的模型須拒絕。 | 待驗 |
| [iq4xs-context-budget](https://github.com/joshuaswarren/neuralsplice/pull/322) `5a0f38d7` | 只看空閒顯存會漏計第二份工作區 | 列出權重、草稿、選讀、遞迴和頁池，測容量未知及少一頁。 | 待驗 |
| [deep-verify-admission](https://github.com/joshuaswarren/neuralsplice/pull/318) `54c7a184` | 短前綴校準漏掉深前綴分派邊界 | 在頁界與快照界前後比每列 logits、拒絕復原及下一 token。 | 待驗 |
| [conductor-committed-row](https://github.com/joshuaswarren/neuralsplice/pull/315) `f615eb96` | 最後一列可能屬於已拒絕的候選 | 分別接受 0、1、K 個，只用已提交列推進，重放遲到的結果。 | 待驗 |
| [metal-verify-row-limit](https://github.com/joshuaswarren/neuralsplice/pull/314) `bf37478d` | 批驗跨列數邊界可能更換演算法 | 用逐列參考比切換前後、尾列和同分項，保留全分數差。 | 待驗 |
| [parked-root-release](https://github.com/joshuaswarren/neuralsplice/pull/316) `73c48cb0` | 快照已釋放但舊配置仍可見 | 給每頁不同標記，測擴充失敗及半寫入，只有完整發布才可復用。 | 待驗 |
| [xkv-q8-rounding-chunks](https://github.com/joshuaswarren/neuralsplice/pull/310) `3c6d49bf` | 分塊編碼減少暫存也可能改變捨入 | 先對比半格和尾組的編碼位元，再量峰值。卷積及遞迴另驗。 | 待驗 |
| [door-abba-contract](https://github.com/joshuaswarren/neuralsplice/pull/309) `78cbfc5d` | 共用記憶體就緒早於實際可服務 | 分開記啟動、可請求、完整輸出與每輪耗時，輪替順序檢查漂移。 | 待驗 |
| [deep-kv-expanded-slots](https://github.com/joshuaswarren/neuralsplice/pull/302) `f71f46b2` | 重用權重時可能覆寫不同迭代的 KV | 按邏輯迭代追蹤槽與寫權，逐步比對 KV、卷積、遞迴。 | 待驗 |
| [managed-reflex-request-memory](https://github.com/joshuaswarren/neuralsplice/pull/303) `9912e9d7` | 新請求重複付出低接受率試探成本 | 查策略記憶是否跨請求污染，核對再試上限及已提交輸出。 | 待驗 |
| [xkv-staged-send-fallback](https://github.com/joshuaswarren/neuralsplice/pull/298) `035e537e` | 退回整批傳送時可能漏掉截斷或背壓 | 模擬慢接收及中止，核對完整狀態，殘缺時從乾淨前綴重算。 | 待驗 |
| [native-offload-parity](https://github.com/joshuaswarren/neuralsplice/commit/86c001226f8c9877fec50741a68846f3e117bf2e) `86c00122` | 探測與接管實際載入位置不同 | 固定權重和終止條件，逐張量核對要求、實際放置及拒絕原因。 | 待驗 |
| [xkv-cold-store-main](https://github.com/joshuaswarren/neuralsplice/commit/4cc5901ea3ec0a517e398d1bb0f10fcff904a51d) `4cc5901e` | 同長度毀損讓冷存部分命中無法交接 | 分別破壞 KV、卷積和遞迴，出站與接收都要能退回全量復原。 | 待驗 |
| [kv-precision-admission](https://github.com/joshuaswarren/neuralsplice/commit/140899ab7ec341f6ac5fc190babac06f851dd62b) `140899ab` | 校準與實際服務的 KV 格式不一致 | 核對兩端格式及世代，拒絕不相容的快取後比完整重算。 | 待驗 |
| [xkv-cold-store](https://github.com/joshuaswarren/neuralsplice/commit/be6e58b434a946d6e2c6c833980a87f609a1b0d6) `be6e58b4` | 程序重啟後磁碟仍有舊狀態 | 重新驗證內容、世代、位置與持有者，換圖後比下一步。 | 待驗 |
| [recurrent-batch-parity](https://github.com/joshuaswarren/neuralsplice/commit/120d66a897006232c7e1dd58738f709637947950) `120d66a8` | 批驗 logits 相同，續步才發生分歧 | 拆開批次內、提交後與下一步，核對三類狀態及實際批次路徑。 | 待驗 |
| [prefix-spill-rollback](https://github.com/joshuaswarren/neuralsplice/pull/272) `ecfcba97` | 單層讀取失敗，其他預讀仍在進行 | 等預讀排空再回收，注入中途失敗，確認沒有發布半份前綴。 | 待驗 |
| [benchmark-receipt-boundary](https://github.com/joshuaswarren/neuralsplice/pull/261) `c882deca` | 各引擎計數與計時範圍不同 | 逐臂記來源、模板、影像、路徑及完成原因，截斷樣本不計配對收益。 | 待驗 |
| [parked-prefix-evidence](https://github.com/joshuaswarren/neuralsplice/pull/256) `12908efd` | 路由記得邊界，頁面卻可能已淘汰 | 核對模型及 adapter 世代，三種狀態實際恢復後才認列命中。 | 待驗 |

### REXL3

[引擎資料](reference-engines.md#rexl3) · 26 項

| 方法與版本 | 要防的問題 | Kestrel 如何驗 | 紀錄 |
| --- | --- | --- | --- |
| [rexl3-trellis](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 位元視窗跨過 tile 尾端 | 用獨立 CPU 解包，比全零、首尾翻轉和跨界碼字。 | 待驗 |
| [rexl3-codebook](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 相同位寬可用不同碼本 | 綁定來源與碼本，測無標記、雙標記及不合法的半整數格式。 | 待驗 |
| [rexl3-scales](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 掃描可辨識，模型綁定仍可能選錯尺度 | 交換 K、N，缺一值或同時提供兩組尺度，核對拒絕位置。 | 待驗 |
| [rexl3-rotation](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 碼字正確但輸出軸順序錯 | 固定尺度以單位向量逐欄比對，再換非均勻尺度。 | 待驗 |
| [rexl3-mixed-gu](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | Gate 與 Up 位寬不同卻共用步距 | 記每個投影的位寬、步距和分派，測非對稱專家與 16、17 列。 | 待驗 |
| [rexl3-half-k2](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 半整數位寬遭截斷 | 以兩倍位寬 K2 表示，測 3、5、7 各自完整、少一字及相鄰格式。 | 待驗 |
| [rexl3-offsets](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 等長區段仍可能讀錯位置 | 核對掃描和載入的配置表，交換等長區段並跨分片測試。 | 待驗 |
| [rexl3-revision](https://github.com/REXL3/REXL3/commit/1affdc16d3cfcce0abef153c79e4d2e032af31e0) `875944ea` | 來源位置移動或固定提交失效 | 以內容摘要核對同檔新址，另換單一分片確認不可沿用。 | 待驗 |
| [rexl3-identity](https://github.com/REXL3/REXL3/commit/ab0e533ec4dcab5da5651c982277a7433375ed28) `875944ea` | 跨啟動拼接收據造成誤判 | 先只移目錄，再分別改執行檔、旗標及權重，檢查證據適用範圍。 | 待驗 |
| [rexl3-build](https://github.com/REXL3/REXL3/commit/cec6fd38de23818dbd05fde81fa45aed03a768fd) `875944ea` | 切換 GPU 後誤用舊 CUDA 物件 | 交替 SM120、SM121 和工具鏈，核對建置鍵與實際分派。 | 待驗 |
| [rexl3-residency](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 檔案大小無法推得執行容量 | 固定長度改常駐專家比例，分列冷熱路由與實際配置。 | 待驗 |
| [rexl3-engram](https://github.com/REXL3/REXL3/commit/b6c43db3d6dc4f2c3933ae4e67fb9906658493c3) `875944ea` | 頁中視圖釋放後仍保留映射 | 區分視圖和原始映射，反覆載入卸載頁首及頁中資料。 | 待驗 |
| [rexl3-rope](https://github.com/REXL3/REXL3/commit/b6c43db3d6dc4f2c3933ae4e67fb9906658493c3) `875944ea` | 共用旋轉表按層重複計費 | 按配置身分去重，固定表長增加層數，再只增加上下文。 | 待驗 |
| [rexl3-fast-bank](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 少數特殊位寬專家讓整層降級 | 加入 5-bit 與串流專家，比全層退回和分開分派的額外成本。 | 待驗 |
| [rexl3-ownership](https://github.com/REXL3/REXL3/commit/b5204348f406bc1bffc6a5c7e0eabc0d75ff530f) `875944ea` | 專家分片重複或遺漏 | 列出持有、複製與合併規則，測 191、192 交界和重複命中。 | 待驗 |
| [rexl3-sink](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 第二個 rank 取到第一端的 sink | 給每個注意力頭不同標記，在 31、32 交界核對全域與本地索引。 | 待驗 |
| [rexl3-transport](https://github.com/REXL3/REXL3/commit/b5204348f406bc1bffc6a5c7e0eabc0d75ff530f) `875944ea` | 設定高速網路，實際可能走備援 | 固定兩個 rank 和訊息大小，核對實際傳輸、兩端計數及回退。 | 待驗 |
| [rexl3-start](https://github.com/REXL3/REXL3/commit/cec6fd38de23818dbd05fde81fa45aed03a768fd) `875944ea` | 失敗被標為啟動完成 | 模擬首次失敗、成功重試及並行啟動，檢查狀態只提交一次。 | 待驗 |
| [rexl3-head](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | TP2 可啟動但輸出異常 | 固定最後正規化結果，替換輸出頭格式，分開對照 TP1、TP2 投影。 | 待驗 |
| [rexl3-vision](https://github.com/REXL3/REXL3/commit/f03606be439ca0ada32a5cba3698ba1b794300c5) `875944ea` | 影像位置正確仍可能辨色失敗 | 先驗範圍與位置，再測純色圖及引用內容，分列拒絕和能力。 | 待驗 |
| [rexl3-routing](https://github.com/REXL3/REXL3/commit/cec6fd38de23818dbd05fde81fa45aed03a768fd) `875944ea` | 文件預設值與實際路由不同 | 比較省略參數、明設 1.0 與 0.85，讀回生效值與選中專家。 | 待驗 |
| [rexl3-context](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 歷史長文數據跨用到另一量化配方 | 固定模型版本、位寬、槽位與命中狀態，缺逐題證據保留未知。 | 待驗 |
| [rexl3-mtp-stream](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 延後配置的草稿跨流讀到舊資料 | 首次與重用各填不同初值，驗完整覆寫、依賴及輸出。 | 待驗 |
| [rexl3-prefix](https://github.com/REXL3/REXL3/commit/ed252cc228da36602f45391f4dd03f776fd2633b) `875944ea` | 頁中復原讓超前一列的草稿錯位 | 在頁界前後一列核對環形緩衝、草稿及頁所有權，再取消重用。 | 待驗 |
| [rexl3-runtime-context-ceiling](https://github.com/REXL3/REXL3/pull/252) `c02db626` | 模型宣告長度高於執行上限 | 分列宣告、允許上限和實際頁池，測尾塊、環形位置及越界拒絕。 | 待驗 |
| [rexl3-draft-tap-ownership](https://github.com/REXL3/REXL3/pull/252) `6491c61a` | 另一槽覆寫延遲提交要讀的中間值 | 交替兩槽並延遲提交，追到最後讀者，再對三類狀態與下一列。 | 待驗 |

### 本地排程

此項來自本地工作負載。保留方法 ID 與查核條件，省略私人來源位置。

| 方法與版本 | 要防的問題 | Kestrel 如何驗 | 紀錄 |
| --- | --- | --- | --- |
| `wake-grid` | 長預填推遲首詞，切得太細會打斷串流 | 按活躍路數分組，分列首詞與最長停頓。單路結果不能推定混載收益。 | 待驗 |

## 如何補一筆可重播的知識

1. 先用 ID 查歷史。具備 AI Lab 共用庫的環境可在 `dgx-inference-engineering` 技能目錄執行下列唯讀查詢。只持有本倉庫時可在本頁搜尋 ID，或從[六個引擎的版本表](reference-engines.md#版本對照)回查。
2. 分列作者主張、程式可見的行為、尚待驗證的推論及不適用情境。優先核對撤回和後續修補。沒有對應能力時只保留負例和測法。
3. 由目標引擎獨立重播，保留失敗、混合結果及未完成的組別。取得驗收依據後，按來源版本、方法 ID、目標及執行識別回寫共用庫，讓原引擎與其他目標都能查回。再次匯入同筆不增加次數。只做離線研究時留在研究紀錄。
4. 更新本頁時重算關聯筆數，保留原判定、反例與適用期限。工程任務和驗收狀態仍由[工程紀錄](../.engineering/workflow.json)管理。

```sh
python3 -B scripts/library.py lookup --target kestrel --brief
python3 -B scripts/library.py lookup --target kestrel --method split-k-revert
```

| 欄位 | 至少保留的內容 |
| --- | --- |
| 來源與問題 | 引擎、方法 ID、版本、提交或提案、受影響路徑、已知撤回和要證偽的假設 |
| 重播條件 | 目標提交、建置與輸入摘要、模型與模板、精度、硬體、功率、路徑開關、實際命中、冷熱狀態、配對順序 |
| 結果 | 原始樣本摘要與可讀位置、首個差異、完整輸出和下一狀態、速度分布、資源、失敗原因、清理結果 |
| 判定 | 保留、撤回或待核，適用模型及範圍、替代解釋、重新驗證的觸發條件。私有原件留在受控收據中 |
