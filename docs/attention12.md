# 第 12 組 attention 前置參考

PR #24 之後先核對來源 12 的四份投影、尺度與 connection，建立可重用的短因果 CPU oracle。使用明確的合成三路殘差，固定 atol=rtol=2e-4，七個位置驗有限輸出、reset 逐位、漏權重捨入、漏 activation 捨入、清空 KV 與混入第 5 組 KV 的反例。這些輸入不是共同 forward 的第 11 組輸出，不宣稱整層或 CUDA 驗收。

計畫及設計自審：接續 CUDA 時，Layer 應以顯式 mixer 類型選投影形狀，Session 為每個 attention 分別保存 keys、values 和 position。reset 必須把所有 cursor 歸零，第 5 組原路徑逐位不變。不能只把 `index == 5` 改成同時接受 12，否則兩層將共用 KV。第 11 組沒有 FFN，後面直接進第 12 組，該組自己的 routed shortcut 仍在 mixer 前讀。先驗第 12 組 mixer，再接同組 MoE；長文 sparse indexer、logits 與生成仍待驗。

借用 Basalt 的算子／狀態分離、TensorFold 的相同長度不代表相同內容，以及 Hyperflare 的有界載入原則。競爭解釋為來源 FP8 邊界錯誤或跨層 KV 污染，以上各自的反例須可辨，失敗保留並回到設計。沿用原四鎖與隔離入口，Basalt 停止。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/attention12_ref.py "$CHECKPOINT"`。

2026-12-21 在 RTX5000 原四鎖入口執行 CPU 參考，`basalt-pgelfq82` build/test exit 0：七位置、64,512 個值有限，reset 重播逐位一致；漏權重／activation 捨入各 7/7，清空 KV 6/7 可辨（首位置沒有歷史）。保留相同 KV 長度但混入第 5 組內容的反例可辨，補足只驗游標長度的缺口。未使用 CUDA 或共同前綴輸入；這不是 CUDA、整層或整模等價證明。成功 scratch 已移除，Basalt inactive/disabled/Restart=no，顯存 17 MiB。

下一段從此 worktree 接 Layer 類型與獨立 KV 配置，再由完整 CPU 前綴餵本 oracle 核對裝置結果。TASK-005 尚未驗收。
