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

本輪診斷計畫與自審：保留完整前綴原斷言、CUDA 執行檔與全部門檻，只擴充失敗前的觀測。逐階段比較 CPU 結果轉 FP32 與裝置儲存的位元，另以「CPU 原殘差／只將最後殘差轉 FP32／裝置擷取殘差」三份輸入經同一 reader、動態尺度及獨立查表，比較分歧座標。若第二份已重現分歧，支持最後寫回儲存；只有第三份分歧則需回溯更早算子。這項對照不替換原 oracle，也不把擷取輸入當累積驗收。

2026-12-21 RTX PRO 5000、CUDA 13.2 Release，原四鎖隔離 `basalt-6uid4xk_`，重用候選 SHA-256 `a3206cefebb97bccbf7b03bee6741efea0b86584b761883e4e9ab31951e5f770`。build/test=0/1，原 position 3 的 4,430/9,216 超標與最大差 0.00465905 完整重現；新增診斷正常完成，失敗未轉為通過。report SHA-256 `8060da39247dd48ca4d1b7264d276c8f3f143de6caf0efb23b493b314d903a5b`，五類證據與 manifest 保存，scratch 由入口移除。

| position 3 座標 | 32 值組號 | CPU／裝置 reader 輸入 | 共同尺度 | CPU／裝置捨入輸出 |
| --- | --- | --- | --- | --- |
| 558 | 17 | -0.9687501192092896／-0.9687498807907104 | 0.0078125 | -1.0／-0.9375 |
| 716 | 22 | 0.6562498807907104／0.6562501192092896 | 0.00390625 | 0.625／0.6875 |

兩組尺度相同，分別跨過 -0.96875 與 0.65625 中點。只將 CPU 最後殘差轉 FP32 時，position 0–3 的捨入分歧皆為零；裝置擷取輸入則為 0、0、0、2。這否定「只補最後一次 FP32 cast 就能解決」的假設。position 3 embedding 逐位相同，第一個 mixer 寫回後已有 4,231 個 FP32 值不同，最大絕對差 2.93812034e-8；至來源 11 為 7,803 個值不同、最大差 7.58636657e-7。計數是位元不同的元素數，不是個別 bit 數。此結果只定位到第一個可觀測階段，尚未區分其中 reader、投影儲存、convolve、DeltaProduct reduction 與 writer；不能推定最早 kernel 錯誤。

下一段需在第一個 mixer 的上述邊界增加中間值觀測，以同一擷取輸入和獨立精度參考逐段區分 FP32 狀態／非線性與 reduction 的影響，再決定修正位置；不猜測改成全 FP64、不移動捨入中點、不放寬門檻。Basalt、TensorFold 的狀態分離與 Hyperflare 的有界資源原則仍沿用；本輪新增的 Kestrel 反例是「最後殘差 cast 不足以修復跨層 FP8 分歧」，不是三個上游引擎的實測結論。

第一個 mixer 觀測設計與自審：以 `KESTREL_MIXER_TRACE` 明確指定診斷檔案，只觀察第零狀態槽的 reader、QKV 投影、gate、decay/beta、convolve、DeltaProduct 前後 state、query reduction、gate norm 與 output，保持 stdout 與原 kernel 算術。每次同步回讀只保留單個有界 buffer；診斷可能改變耗時，因此不作效能證據。`tests/mixer_boundary.py` 使用相同裝置輸入、FP64 獨立計算各運算，分開核對 state update 與 query reduction，以否定「第一差異只在 writer」或「全由上游輸入傳遞」的解釋。state 參考使用擷取的前狀態，不把這項局部診斷當累積等價；原完整前綴斷言仍重跑並保留失敗。原序列、相鄰前綴、未見序列及 reset 均覆蓋，不改 CUDA 算術及門檻。

2026-12-21 RTX5000 四鎖隔離 `basalt-ww4mqko3`：CUDA 13.2 Release 建置及 Linux CTest 6/6 通過。新增診斷的 12 位置與 reset 通過，原完整前綴 position 3 仍為 4,430/9,216 超標、最大差 0.00465905，因此整個 run 為 build/test=0/1。五類證據完整、scratch removed；report SHA-256 `656cf869ce929a2aeed941147fe0723b4131ea602ef59a6f5b0b7afc64d257cd`。

| 相同輸入下的第一個 mixer 邊界 | 12 位置 FP32 儲存值不同總數 | 最大絕對差（未 cast 的 FP64 參考） |
| --- | ---: | ---: |
| reader | 0 | 2.28051534e-7 |
| QKV projection | 0 | 1.41950309e-6 |
| gate projection | 0 | 4.74326763e-7 |
| decay/beta projection | 0 | 7.81655515e-7 |
| convolve＋SiLU＋Q/K normalize | 118,191 | 1.19194403e-7 |
| DeltaProduct state update | 1,359,100 | 8.65508224e-8 |
| query reduction（擷取更新後 state） | 11,644 | 8.87099309e-9 |
| gate norm | 10,662 | 1.72815760e-6 |
| output projection | 0 | 2.37201604e-7 |
| writer | 0 | 1.06568273e-8 |

所有相同輸入局部比較符合原 `atol=rtol=2e-4`。零計數表示 FP64 計算轉 FP32 後逐位一致，並非與未 cast 的 FP64 零誤差。convolve 的歷史使用擷取的 raw projection；state update 使用擷取的更新前 state，query reduction 另使用擷取的更新後 state，避免把狀態誤差誤判為 reduction。這否定只有 writer 才產生微差的解釋，並在顯式 FP32 儲存的相同輸入實驗中把最早差異縮到 convolve 複合算子。但完整 oracle 保留 FP64 跨算子資料，因此仍不能從此表推定跨層 FP8 中點分歧全由 convolve 造成，也不能據此改寫 oracle 或宣稱 kernel 錯誤。

接續驗證應先拆出 convolve 的加總、SiLU、Q/K normalize 與 FP32 儲存，並分離完整 oracle 跨邊界保留 FP64 的影響；每次只改一個有證據的精度邊界，再重跑原失敗、鄰近及未見序列。局部參考通過和累積失敗必須並存。這是對 Basalt 算子／狀態分離方法的 Kestrel 反例回饋，未聲稱三個上游引擎執行過本測試。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/mixer_boundary.py build/gpu/kestrel-prefix "$CHECKPOINT"`。診斷檔為 little-endian FP32，欄位順序與固定大小由測試的 `FIELDS` 定義；只適用本版固定 geometry，不作正式輸出介面。

回歸隔離 `basalt-4l11w1eo` build/test=0/0：16 種模式（含未驗收的 attention12）在八位置與 reset 下，與新增觀測前的候選逐位一致；另驗 trace 開／關 stdout 相同及診斷檔大小。這證明行為保留，不代表 attention12 數值等價。Linux CTest 6/6、本機 4/4、Python 語法與差異檢查通過。report SHA-256 `5ebe3816aaaa84abd58216b48fb1d8ecf1a75b75eb5d6f43cfe238cf3898daf5`；保存執行檔 `/home/msz/Kestrel/artifacts/mixer-0118/kestrel-prefix`，SHA-256 `a97c85ce4f09bdc6bf8f34be3441fd9153a0c6708c66b077fb5cdd54122729e3`。兩次入口 scratch 均清理；測後無相關程序或鎖持有者，顯存 17 MiB，Basalt inactive／disabled／Restart=no。PR #25 保持草稿，TASK-005 及完整文字生成仍未驗收。
