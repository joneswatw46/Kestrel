# P0 優先驗證計畫

依序取得下列證據。這次交付完成文件和來源整理，各實驗待執行。

| 順序 | 工作與依賴 | 通過證據 |
| --- | --- | --- |
| 1 | 第一批。分別固定 NemoChonk 92B 與大型 EXL3 候選的來源 ID、revision、授權、索引與 tokenizer。92B 身分核實後才進入其端到端驗收。 | 每個 tensor 可追到 dtype、shape、offset、尺度、來源與分片。破損、缺 shard、未知格式明確報錯。EXL3 使用合適的現成權重。 |
| 2 | 第一批。建立 SM120/121 建置與數學基線，先做 CPU 載入測試。 | 保存工具鏈、fatbin target、實際 dispatch。驗證 NemoChonk 原生混合精度及 EXL3 的最小 GEMM/解碼，涵蓋 scale、tail、NaN 與邊界 shape。BF16 fixture 可作參考。 |
| 3 | 第一批首個原生模型。SM120 直接載入 NemoChonk 來源 shards，先跑短文字單路，再加入長上下文與並行。依賴 1、2。 | 固定 token 逐層比對與定位第一個 logits 分歧，確認載入前後的 packed values、尺度及 BF16 tensor 數值。記錄冷熱載入、prefill、decode、host/device 峰值與卡外 staging。驗證取消、資源不足與重啟後可接下一筆。 |
| 4 | 第一批大型 EXL3。SM121 跨機 TP2 先跑小型 BF16 參考，再載入既有 DeepSeek EXL3。依賴其權重清冊及步驟 2，通訊小測可與步驟 3 平行。 | 固定 rank/網路配置，驗 all-reduce、all-gather、單 rank 故障的有界退出。比對參考與 TP2 的分片重組和固定 token，保留兩 rank 的首個分歧及資源釋放證據。 |
| 5 | 第一批。凍結步驟 3、4 基線，配對品質、效能與穩定性。 | 每筆記錄引擎和權重 revision、prompt/tokenizer、上下文、輸出長度、seed、cache、並行、功耗限制、driver 和拓撲。比較冷熱載入、TTFT、prefill/decode、吞吐、p95/p99 間隔、峰值與錯誤率。重播混載、取消、超限、重啟、rank 失聯及兩輪品質案例。 |
| 6 | 第二批。完整 BF16、NVFP4 權重支援，各選一個已固定版本的現成 checkpoint。 | 分別驗證來源載入、算子精度、端到端生成與效能，按支援硬體收據驗證 dispatch。回歸第一批 NemoChonk 及 EXL3 的載入、數值與穩定性。 |

優先比較同權重、同算術或明確量化差異的參考。上游配方可另報完整配置結果。品質固定模板與 token，涵蓋短提示、多輪、長上下文與並行時的輸出一致性。速度目標在取得可比基線後決定。若出現 NaN、模型行為回歸、跨槽污染、失去 rank 後無法清理，先停止性能調校並重播最小反例。
