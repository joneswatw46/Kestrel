# Kestrel Inference Engine

[引擎規劃與驗收](docs/engine-plan.md) · [AI Lab Roadmap 與逐層進度](docs/ai-lab-roadmap.md) · [RTX5000 環境與連線](docs/rtx5000-access.md) · [雙 DGX 環境與連線](docs/dual-dgx-access.md)

[工程知識庫與失敗案例](docs/knowledge-base.md) · [六個參考推論引擎與來源版本](docs/reference-engines.md)

Kestrel（紅隼）是 AI Lab 的自研 NVIDIA Blackwell 推論引擎。**V1 完成點是第三階段**，即 RTX PRO 5000 72GB（SM120 TP1）通過完整驗收並凍結可重播的基線。V1 完成後，須另確認穩定多路服務與[服務交接](docs/validation-plan.md#v1-後的服務交接)，才開始單台 DGX Spark SM121 移植。雙 Spark RoCE TP2 與三種配置的同版回歸屬於後續擴充。見[六階段與進度計算](docs/validation-plan.md#里程碑與相依)。

首版以個人日常工作負載取代自製 Basalt 配方為目標。先驗原生 Nano、SM120、FP8 KV、單路 256K、OpenAI 相容 API、工具呼叫與串流。MTP 繼續獨立驗證。通過[自用里程碑](docs/validation-plan.md#自用與完整放行)後仍須通過六路各 256K 及完整單卡驗收。見 [KV 設計與容量](docs/architecture.md#5-自用版與-fp8-kv)及[工期假設](docs/validation-plan.md#單卡工期估算)。

下列兩批描述權重格式。未使用模型的額外相容性按實際需求排入，既定單卡格式驗收仍在移植前完成。大型 EXL3 的完整雙機驗收留在第五階段。現在只[預留 TP2 契約](docs/architecture.md#4-共用核心與-tp2-契約)。

| 批次 | 支援目標 |
| --- | --- |
| 第一批 | 首個原生模型為 NemoChonk Nano 95B，目標是 RTX PRO 5000（SM120）單卡直接載入 Mistral 官方 checkpoint，保留原有混合精度並驗收啟動到首次生成的時間。同批另支援大型模型的既有 EXL3 權重，以雙 DGX Spark（SM121、每台一個 rank）的 DeepSeek TP2 作為首個驗證候選。 |
| 第二批 | 完整支援 BF16、NVFP4 權重，分別驗證模型載入、運算及端到端結果。 |

優先採用合適的現成權重。NemoChonk 驗收從來源檔案直接載入，內部可做保持數值的佈局重排。第一批保留模型必要的 BF16、尺度與累加精度。對其他模型確無合適現成權重才評估既有工具轉換，自研量化暫緩。支援聲明以已驗證的模型、權重版本與硬體組合為準。

快速載入先測原生直讀與索引。若重複佈局轉換或 TP2 分片是主要成本，再驗證可從來源重建的無損快取。是否採用由啟動實測、首次建置成本與權重等價驗證決定。

建議以 C++20 開發主機端核心、CUDA C++ 開發 GPU 核心，CMake 管理建置，Python 用於參考實作、離線檢查和測試。C ABI 留給需要跨語言接入的使用者。

- [架構與技術選型](docs/architecture.md)
- [已驗權重配方與支援邊界](SUPPORTED_MODELS.md)列出 Nano 固定快照、唯讀掃描、準備、預載驗證與冷暖計時條件。
- [跨模型推測解碼](docs/speculative.md)採單路可變長候選。共用 greedy 流程已用只有 KV 的替身驗證。Nano 即時草稿支援主模型兩列及三列 GPU 試算，已驗全收、部分接受、全拒及中止重試。RTX5000 單圖產生 12 個 ID，[分段計時的同版對照](docs/speculative.md#主模型試算回退與重播各花多久)中固定上限 3 和 CPU 自適應的端到端中位數分別比關閉慢 19.85% 和 2.49%，預設維持一般解碼。
- [啟動自動設定與單一 LoRA](docs/startup-lora.md)已在 SM120 的前五層驗證分塊短測、設定重用和合成 adapter 運算。整模流暢度與真實 LoRA 生成待驗。
- [共享專家 FP8 數值驗證](docs/shared-cuda.md)涵蓋第 5 層兩個投影、動態尺度和殘差合併，另保留原 BF16 路徑。
- [Attention FP8 投影驗證](docs/fp8-projection.md)以獨立查表和 FP64 累加核對第 5 層四個投影。
- [短因果 attention FP8 組合](docs/attention-fp8.md)另驗 KV 狀態、三路殘差及重置；其餘層和生成待驗。
- [第 5 層 FP8 block 串接](docs/block-fp8.md)整合 attention、原 routed 分支及 shared FP8，保留各段獨立驗證模式。
- [早期 dense FP8 前綴](docs/dense-fp8.md)接入第 1、3 層來源尺度及 384 組動態 activation，另驗逐層與重置。
- [dense 與首個 MoE block 的共同資料流](docs/prefix-fp8.md)將兩段 FP8 路徑串接，另做組合數值驗證。
- [下一組 DeltaProduct](docs/delta7.md)核對 hybrid 映射，將 checkpoint 第 7 組 mixer 接入共同資料流並驗第四狀態槽。
- [第 7 組 MoE](docs/moe7.md)接入該 mixer 前的 routed shortcut、寫回後的 shared FP8 與 FFN 殘差。
- [第 9 組 DeltaProduct](docs/delta9.md)接入第五個獨立狀態槽，驗證共同前綴、重置及既有模式逐位回歸。
- [第 9 組 MoE](docs/block9.md)接入同組 routed、shared FP8 和 FFN 寫回。
- [第 11 組 DeltaProduct](docs/delta11.md)獨立第六槽，不附加不存在的 FFN。
- [第 12 組 attention](docs/attention12.md)使用獨立 KV，修正 MoE 累加誤差在 FP8 中點放大的問題。SM120 短前綴共 26 個位置及重置通過，整模生成待驗。
- [第 12 組 MoE](docs/block12.md)接到第 13 階段，核對 attention 前路由、寫回後的 shared 與合併殘差。六段共 26 個位置逐層比對與重置通過。
- [混合層完整前綴](docs/hybrid-forward.md)在 SM120 以舊 RMSNorm 基準驗證 72 階段，原六段與新增兩段共 30 位置逐層及重置通過。
- [文字 logits 與固定長度生成](docs/text-logits.md)採用官方文字 RMSNorm 設定，38 個位置的 72 階段、全詞表 logits、top-1、greedy 回饋與重置通過。
- [純文字首答與重啟](docs/text-recovery.md)以固定 Tekken 詞段核對續寫，新增 9 個位置及中斷程序後的再生成通過。
- [同程序取消與重播](docs/text-cancel.md)在首個及第三個 ID 後取消，驗證下一筆與重播原提示的狀態隔離。完整 tokenizer 與對話模板待驗。
- [生成期間開檔額度不足](docs/text-fd.md)記錄 EMFILE 反例與 `--step` 的 `resume` 控制方式，區分單筆失敗和整個程序退出。
- [Tekken v15 分詞與單輪對話](docs/text-chat.md)以官方 tokenizer 核對 UTF-8 切分、合併順位和預設設定，從文字輸入接到 SM120 固定長度生成。
- [無圖文字基線](docs/text-baseline.md)量測含分詞及模板的冷暖首個 ID、主機記憶體與顯存，另核對視覺張量定位和對話取消後的完整重播。
- [P0 Vision 圖文資料流與顯存預算](docs/vision.md)已核對有界 RGB8／RGBA8 PNG 解碼、像素、單輪圖文模板、逐圖 patch 座標和佔位。[單輪圖文 prefill](docs/vision.md#task-009-單輪圖文-prefill) 可在 SM120 以 `--image-chat` 產生固定長度的 ID。
- [動態視覺權重](docs/vision.md#3-dynamic-vision)已在 SM120 載入與消費測試中核對整組回讀、兩路共用、取消排空和文字生成中的預算拒絕與重載。此組動態載入測試未啟用 MTP。
- [原生多輪圖文重播](docs/vision.md#task-009-指定回覆的原生多輪重播)以 `--image-history` 接收指定的歷史回覆。六組三輪歷史共 200 位置已核對 72 階段、全詞表與重置。
- [實際首答與跨輪狀態回復](docs/vision.md#task-009-生成結束與跨輪狀態回復)在 SM120 生成至 EOS，取正文回填並追加第二張圖。兩輪共 439 位置通過完整數值比對，回復 KV 游標與 DeltaProduct 狀態後和獨立重播逐位相同。尚未驗收回答語意或 MTP。
- [現有引擎證據與專案缺口](docs/gap-study.md)
- [P0 優先驗證計畫](docs/validation-plan.md)

## CPU 原生載入原型

M1 已驗固定版四份 header 與兩組真實張量。CPU 建置需要 C++20、CMake 3.20+、提供 CMake config 的 simdjson，測試另需 Python 3.9+。

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j 4
ctest --test-dir build/release --output-on-failure
```

CTest 使用離線合成資料。官方片段重播、CLI 與分段計時見[原生載入驗證](docs/native-loader.md)。

[T-37 CPU 載入對照](docs/load-comparison.md)比較原生直讀、指定張量的索引快取與 MXFP4 尺度預排。選讀快取縮短了本機片段載入，尺度預排未見穩定增益。實驗工具預設關閉，`kestrel-inspect` 仍從原檔讀取。

## RTX PRO 5000 全量載入

[SM120 實機驗證](docs/sm120.md)涵蓋官方四片來源的完整權重上傳、裝置回讀及 MXFP4 專家解碼。可選的 `KESTREL_SM120` 預設關閉。文字驗證工具按需讀取所選專家，尚未將全權重駐留與首次生成合併量測。

[文字逐層驗證](docs/text-prefix.md)可透過固定 token 在 SM120 上核對前五個子層的 embedding、三路殘差、DeltaProduct 和 dense FFN，並分別驗證第 5 層的短上下文 attention、MoE 路由及[所選 MXFP4 專家運算](docs/moe-routed.md)。[第 5 層整合](docs/moe-block.md)另驗共享專家及兩分支殘差寫回的 BF16／FP32 參考路徑；全模型、官方 FP8 算術及端到端生成仍待驗證。

Vision 列入 P0 第一批 Nano 95B。單路短文字、主機端前處理與動態視覺權重已有實測。[原生 CUDA Vision Encoder](docs/vision.md#task-008-逐圖核對-30-層-vision-encoder) 已在 SM120 逐圖核對 30 層輸出，包含 1540×1540 最大圖、圖序交換與單圖重播。短序列測試已將 2×2 patch 合併、3072 維投影接入文字 prefill，雙圖換序共 112 個位置的 72 階段、全詞表與重置通過。單圖和多圖問答、多輪、連續多圖工具呼叫 24/24、圖文混載後的文字回歸與六路各 256K 均為[待驗目標](docs/validation-plan.md)。
