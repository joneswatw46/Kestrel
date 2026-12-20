# 短因果 attention FP8 組合

沿用 TASK-005 的固定來源、已收斂逐層設計與四投影算子證據，新增獨立 `--attention-fp8`。前五層仍為既有 BF16 參考，以 FP64 reader、投影及殘差核對；第 5 層按來源尺度捨入 wq/wk/wv/wo，三個輸入投影共用同一次動態 activation 捨入，FP32 KV 按位置保存，FP64 softmax 與加權後落回 FP32，再捨入 context 交給 wo。最後寫回三路殘差。此模式不包含 routed 或 shared FFN，也不與 LoRA 或啟動調校組合。

設計審查固定：沿用 2048 token 容量上限及 reset，同步預設 stream 保護 KV 消費順序；FP64 softmax 的 shared memory 為每 block 16 KiB，低於裝置預設上限。原 attention、route、experts、block、shared-fp8 模式須與既有執行檔逐位一致。獨立 CPU oracle 從同序列前五層取得輸入，驗證完整三路殘差（abs ≤ 0.0002 + 0.0002 × abs(reference)），不以裝置中間輸出作預期值。測固定序列、同末 token 不同前綴、reset 重播、無效輸入；漏捨入與清空 KV 反例必須可辨。未驗超過 top-k 的稀疏 attention、其餘層、logits 或生成，也不聲稱官方 GEMM 等價或速度。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/attention_fp8.py build/gpu/kestrel-prefix "$CHECKPOINT"`。

2026-12-20 RTX PRO 5000 72GB、300 W、CUDA 13.2 Release、NumPy 2.5.3，隔離收據 `basalt-bnn822sw` build/test exit 0：16 個位置、1,032,192 個值通過，最後殘差最大絕對差 8.630e-7 以內；原七 token reset 重播逐位一致。漏權重捨入、漏 activation 捨入各 16/16，逐步清空 KV 11/16 超界（五個首 token 沒有歷史，因此一致）。同末 token 的兩個不同前綴可區分。七組非法輸入拒絕，含 2049 token 超限。

一般、attention、route、experts、block、shared-fp8 六個既有模式在固定十位置含 reset 的輸出，均與上一版執行檔逐位相同。shared block 與 CTest 6/6 回歸通過。沒有驗證新模式 2048 位置的整段逐值參考、長文或生成，也尚未把此模式與 routed/shared FFN 串接。
