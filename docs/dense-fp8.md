# 前五層 dense FFN FP8 前置參考

第 5 層 block 通過後，接續核對第 1、3 層 dense FFN 的四個來源 qscale_weight。重用來源索引與查表捨入，不產生新權重。先建立獨立 CPU 組合參考：固定 [1,42]，從既有前五層 BF16 參考取得 dense 輸入，兩投影間保留 capped squared ReLU，來源權重捨入與動態 activation 各自施加。漏權重捨入、漏 activation 捨入的對照都須以既有 2e-4 混合門檻識別。

本段僅是下一個裝置實作的前置參考，尚未把早期 dense FP8 接入 CUDA 或取代既有前綴。固定 [1,42] 不足以驗收狀態、整層或生成。接續 CUDA 時須核對 12288 維輸入的 384 組動態尺度，不能沿用只有一個 128-thread block 的小向量 dispatch；並維持舊模式、重置及獨立逐值參考。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/dense_fp8.py "$CHECKPOINT"`，限官方快照所在設備。

2026-12-20 RTX5000 原隔離入口的 CPU 參考（非 GPU 算子），收據 `basalt-59rk4z77` build/test exit 0。四矩陣各 37,748,736 值套既有來源尺度後，與 BF16 原值不同的數量依序為 35,473,267、35,474,813、35,576,364、35,580,261。每層兩個位置，漏權重與漏 activation 捨入兩種反例各 2/2 可辨；原 shared CPU oracle 的三種反例仍各 12/12 可辨。沒有產生量化權重或執行 dense CUDA。

接續位置：`feat/t37-dense-fp8`。下一步在獨立模式加入第 1、3 層來源尺度、384 組 dispatch 與獨立逐層／reset 對照，之後才把完整前綴接到第 5 層 block；不以本段 CPU 成績驗收 TASK-005。

## CUDA 前綴整合

`kestrel-prefix --dense-fp8 CHECKPOINT ID [ID|reset ...]` 在獨立模式中接入第 1、3 層的四個來源尺度矩陣。保持第 0、2、4 層 DeltaProduct 與三路殘差，兩投影間仍為 capped squared ReLU。權重依來源尺度作 E4M3 捨入，activation 每 32 值動態捨入，投影以 FP64 累加再落回 FP32；這是數值驗證實作，尚非官方 Tensor Core GEMM。第二投影輸入 12,288 維，使用三個 128-thread block，涵蓋全部 384 組。

設計沿用既有逐層、等末 token 異前綴與 reset 契約，新增模式保持原有八種模式的 dispatch。`tests/dense_cuda.py` 用獨立查表與 NumPy FP64 reference 驗證四組序列，含邊界 token、重複 token、未用於前置參考的 token；固定門檻 abs ≤ 2e-4 + 2e-4 × abs(reference)。漏權重捨入、漏 activation 捨入，以及只處理前 128 組的反例均須可辨。這沿用 Basalt 的算子／狀態分開驗證方法；不能由局部算子通過推論整模生成已正確。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/dense_cuda.py build/gpu/kestrel-prefix "$CHECKPOINT"`。第 5 層 block 與早期 dense FP8 的共同資料流、其餘層、logits、tokenizer 與生成仍待驗。

2026-12-21 RTX PRO 5000 72GB、300 W、CUDA 13.2 Release、NumPy 2.5.3、OPENBLAS_NUM_THREADS=4，原四鎖隔離收據 `basalt-o2rxcfgy` build/test exit 0：14 個位置共 774,144 個值通過，最大絕對差 6.46377111e-7，reset 逐位一致，三反例各 14/14 可辨，6 種非法輸入皆拒絕。與既存 `block-fp8-9kxae1sr` 比較，原八模式各九個位置的所有輸出逐位不變，CTest 6/6 通過。入口完成 scratch 清理，Basalt 保持 inactive、disabled、Restart=no。
