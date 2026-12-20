# 第 12 組 attention 與 FP8 邊界調查

PR #24 之後先核對來源 12 的四份投影、尺度與 connection，建立可重用的短因果 CPU oracle。使用明確的合成三路殘差，固定 atol=rtol=2e-4，七個位置驗有限輸出、reset 逐位、漏權重捨入、漏 activation 捨入、清空 KV 與混入第 5 組 KV 的反例。這些輸入不是共同 forward 的第 11 組輸出，不宣稱整層或 CUDA 驗收。

計畫及設計自審：接續 CUDA 時，Layer 應以顯式 mixer 類型選投影形狀，Session 為每個 attention 分別保存 keys、values 和 position。reset 必須把所有 cursor 歸零，第 5 組原路徑逐位不變。不能只把 `index == 5` 改成同時接受 12，否則兩層將共用 KV。第 11 組沒有 FFN，後面直接進第 12 組，該組自己的 routed shortcut 仍在 mixer 前讀。先驗第 12 組 mixer，再接同組 MoE；長文 sparse indexer、logits 與生成仍待驗。

借用 Basalt 的算子／狀態分離、TensorFold 的相同長度不代表相同內容，以及 Hyperflare 的有界載入原則。競爭解釋為來源 FP8 邊界錯誤或跨層 KV 污染，以上各自的反例須可辨，失敗保留並回到設計。沿用原四鎖與隔離入口，Basalt 停止。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/attention12_ref.py "$CHECKPOINT"`。

2026-12-21 在 RTX5000 原四鎖入口執行 CPU 參考，`basalt-pgelfq82` build/test exit 0：七位置、64,512 個值有限，reset 重播逐位一致；漏權重／activation 捨入各 7/7，清空 KV 6/7 可辨（首位置沒有歷史）。保留相同 KV 長度但混入第 5 組內容的反例可辨，補足只驗游標長度的缺口。未使用 CUDA 或共同前綴輸入；這不是 CUDA、整層或整模等價證明。成功 scratch 已移除，Basalt inactive/disabled/Restart=no，顯存 17 MiB。

原生候選已加入 `--attention12`：Layer 顯式保存 dense、DeltaProduct、attention 類型；來源 5 與 12 分別配置 KV、容量和游標，reset 歸零全部游標。來源 11 後直接進來源 12，尚未追加來源 12 的 MoE。

2026-12-21 原四鎖隔離 `basalt-a339uuun`，CUDA 13.2 Release 建置通過並確認 `sm_120.cubin`；完整 CPU 前綴比較在第 4 個 token（position 3）失敗。固定 `atol=rtol=2e-4` 下有 4,430/9,216 值超標，最大絕對差 0.00465905。沒有放寬門檻或合併候選；此 run 缺完整報告，原始 test.log 與 scratch 保留。

分離實驗 `basalt-qrwtwu_r` 沿用同一已建置二進位，`tests/attention12_cuda.py` 以裝置來源 11 殘差為輸入，獨立重算來源 12 的 CPU attention。12 位置、110,592 值符合原門檻，最大絕對差 4.01598097e-7；reset 逐位一致，漏權重捨入、漏 activation 捨入、清空歷史分別 12/12、12/12、9/12 可辨。這證明擷取輸入下的局部運算，不能取代完整 CPU 前綴等價。十五種既有模式在九位置及 reset 下逐位不變，Linux CTest 6/6、本機 4/4 通過。完整前綴仍失敗，build/test=0/1；五類證據完整，入口已清理 scratch，report SHA-256 `3c7949ecfe77e572fb4a396a2155f0f09e2369972012021df5b5310f4fb8f0f2`。

定位實驗 `basalt-ejxwktql` 保留失敗斷言：前四個 token 的來源 11 殘差最大差分別為 1.09141526e-6、5.79905402e-7、8.73171498e-7、7.58636657e-7；用同一 CPU reader 比較兩份殘差，動態 FP8 捨入後不同的輸入值數為 0、0、0、2。這直接支持上游微差跨過 FP8 邊界的解釋；上游第一個差異算子及完整精度契約仍待定位，不能據局部通過宣稱累積等價。

診斷過程另有 `basalt-e12iuxlp` 的 trace reshape 寫錯（49，正確為 45）及 `basalt-jj8kkbhp` 的非阻塞鎖拒絕 exit 42；都未當作模型結果。修正測試 shape 後才取得上述局部結果，鎖持有測試退出後才重跑定位，歷史收據保留。

重播局部檢查：`OPENBLAS_NUM_THREADS=4 python3 -B tests/attention12_cuda.py build/gpu/kestrel-prefix "$CHECKPOINT"`。完整比較：`OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --attention12`，目前預期重現 position 3 失敗。技能回饋：逐層誤差小於門檻不保證下一個 FP8 算子仍連續；保留完整前綴與擷取輸入兩種對照，後者不能替代前者。這是 Kestrel 的獨立反例，不是上游引擎實測。

下一段先記錄兩個捨入分歧的座標與尺度，沿前綴回查 FP32 儲存與 reduction 邊界，修正有證據的精度契約差異後重跑原失敗、鄰近 token 及未見序列。PR #25 保持草稿，不接後續 MoE，TASK-005 尚未驗收。
