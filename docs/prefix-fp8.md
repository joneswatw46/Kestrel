# Dense 前綴與第 5 層 FP8 block 共同資料流

在分段算子及 dense 前綴驗證後，`--prefix-fp8` 同時啟用早期 dense、attention 和 shared 的既有來源尺度路徑。保留 routed BF16 與 MXFP4，不替沒有來源 qscale 的張量套用相鄰算術。既有九個模式保持各自的行為。

計畫與設計審查：只組合既有 dispatch，使用同一份官方來源及第 5 層 reader 時機。重用 dense 獨立查表及 FP64 reference，讓 block oracle 從新的 dense 前綴狀態計算路由、attention 與 shared，固定 2e-4 混合門檻，驗逐層、shared 和最後寫回；同時驗 reset 逐位、提前 shared reader 與漏 routed 反例。回歸 dense oracle、此前八模式逐位、CTest。分段通過可能因 FP8 捨入邊界或路由翻轉在組合時失敗；失敗時保留收據，定位第一個偏離層，不能放寬門檻。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --prefix-fp8`。本模式僅到第一個 MoE block；其餘層、logits 與生成仍待驗。

2026-12-21 RTX PRO 5000 72GB、300 W、CUDA 13.2 Release、NumPy 2.5.3、OPENBLAS_NUM_THREADS=4，四鎖隔離收據 `basalt-0m0l_nlk` build/test exit 0：12 個位置共 884,736 個值通過，最終寫回最大絕對差 6.91389718e-7，shared 36,864 值最大差 2.56825297e-6，reset 逐位一致。提前 reader 與漏 routed 反例各 12/12 可辨，7 種非法輸入拒絕。dense 14 個位置及三反例回歸通過，原八模式逐位不變，CTest 6/6；scratch 已移除，Basalt 保持停止。

下一段先核對 hybrid 執行階段與 checkpoint 分組，再擴展狀態槽。官方 params 宣告 72 層，但索引與四份 header 沒有 `layers.6` 或 `layers.8`；第 7 層含 DeltaProduct 與 MoE 張量，只有 shared 的兩個來源尺度。缺少 qscale 不能當作層存在的證據。不能把第 5 層 attention 的結構及尺度硬套到所有奇數層。錯誤假設與修正見 [下一段參考](delta7.md)。
