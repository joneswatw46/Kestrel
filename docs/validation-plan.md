# P0 優先驗證計畫

依序取得下列證據。這次交付完成文件和來源整理，各實驗待執行。

| 順序 | 工作與依賴 | 通過證據 |
| --- | --- | --- |
| 1 | 無 GPU 核對現成權重與格式。先固定 NemoChonk 與 DeepSeek 候選的 repo revision、授權、索引和 tokenizer，列出 NVFP4、BF16 的參考 fixture。 | 每個 tensor 都能追到 dtype、shape、offset、尺度、來源與分片。破損、缺 shard、未知格式明確報錯。若確無合適現成權重，保存候選淘汰原因、既有轉換工具版本和預期精度影響。 |
| 2 | 取得雙平台建置與數學基線。CPU 載入測試可獨立進行。取得設備時才核驗 SM120/121 kernels。 | 保存工具鏈、fatbin target、實際 dispatch。分開驗 BF16、EXL3、MXFP4、NVFP4 的最小 GEMM/解碼，涵蓋 scale、tail、NaN 與邊界 shape。容差依獨立參考與 dtype 預先登記。 |
| 3 | SM120 NemoChonk 短文字單路，逐步加入長上下文與並行。依賴 1、2。 | 同 token 序列逐層比對，固定語料檢查第一個 logits 分歧。記錄 cold/warm 載入、prefill、decode、host/device 峰值，驗證卡外 staging。取消、資源不足與重啟後都能接下一筆請求。 |
| 4 | SM121 跨機 TP2 小型 BF16 參考，再跑 DeepSeek EXL3。通訊小測可與步驟 3 平行。 | 固定 rank/網路配置，逐項驗 all-reduce、all-gather 及單 rank 故障的有界退出。比對單卡或 CPU 參考與 TP2 的分片重組及固定 token，保留兩 rank 的首個分歧和資源釋放證據。 |
| 5 | 凍結基線後做配對品質、效能及穩定性。依賴 3、4。 | 每筆記錄 engine/weight revision、prompt/tokenizer、上下文、輸出長度、seed、cache、並行、功耗限制、driver 和拓撲。比較 cold/warm 載入、TTFT、prefill/decode 和總吞吐、p95/p99 間隔、最長停頓、host/device 峰值與錯誤率。重播長短混載、取消、超限、重啟、rank 失聯及兩輪品質案例。 |

優先比較同權重、同算術或明確量化差異的參考。上游配方可另報完整配置結果。品質固定模板與 token，涵蓋短提示、多輪、長上下文與並行時的輸出一致性。速度目標在取得可比基線後決定。若出現 NaN、模型行為回歸、跨槽污染、失去 rank 後無法清理，先停止性能調校並重播最小反例。
