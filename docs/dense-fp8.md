# 前五層 dense FFN FP8 前置參考

第 5 層 block 通過後，接續核對第 1、3 層 dense FFN 的四個來源 qscale_weight。重用來源索引與查表捨入，不產生新權重。先建立獨立 CPU 組合參考：固定 [1,42]，從既有前五層 BF16 參考取得 dense 輸入，兩投影間保留 capped squared ReLU，來源權重捨入與動態 activation 各自施加。漏權重捨入、漏 activation 捨入的對照都須以既有 2e-4 混合門檻識別。

本段僅是下一個裝置實作的前置參考，尚未把早期 dense FP8 接入 CUDA 或取代既有前綴。固定 [1,42] 不足以驗收狀態、整層或生成。接續 CUDA 時須核對 12288 維輸入的 384 組動態尺度，不能沿用只有一個 128-thread block 的小向量 dispatch；並維持舊模式、重置及獨立逐值參考。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/dense_fp8.py "$CHECKPOINT"`，限官方快照所在設備。

2026-12-20 RTX5000 原隔離入口的 CPU 參考（非 GPU 算子），收據 `basalt-59rk4z77` build/test exit 0。四矩陣各 37,748,736 值套既有來源尺度後，與 BF16 原值不同的數量依序為 35,473,267、35,474,813、35,576,364、35,580,261。每層兩個位置，漏權重與漏 activation 捨入兩種反例各 2/2 可辨；原 shared CPU oracle 的三種反例仍各 12/12 可辨。沒有產生量化權重或執行 dense CUDA。

接續位置：`feat/t37-dense-fp8`。下一步在獨立模式加入第 1、3 層來源尺度、384 組 dispatch 與獨立逐層／reset 對照，之後才把完整前綴接到第 5 層 block；不以本段 CPU 成績驗收 TASK-005。
