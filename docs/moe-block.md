# 第 5 層三路殘差整合

依 DES-005 接續 [routed 專家](moe-routed.md)，保持其 shortcut 讀取時機。`--block` 在前五個子層後先完成 routed 計算，再做第 5 層短因果 attention 及殘差寫回，從新殘差讀 shared expert 的輸入。4096 維共享專家用來源 BF16 權重、FP32 activation 及 capped squared ReLU。與 routed 的 3072 維結果相加後，使用 FFN retention/write 各一次寫回。這是 BF16/FP32 參考算術，未套來源 qscale 的 FP8 運算，不能宣稱與官方量化執行等價。

設計自審：重用既有算子、所有權及 Session.reset，所有單 token routed 與 shared 工作區都會覆寫；KV 受原 2048 位置守衛保護。原輸出模式保留。新模式每 token 輸出 8×3×3072 個 FP32，依次為 embedding、前五層、attention 寫回、FFN 合併寫回。原始權重與中間值只留設備端。

驗證固定七 token、[0,42] 及 [137,8191,65537]；逐 token FP64 參考分別取 attention 前/後的殘差計算兩支。embedding 至 attention 沿用既有參考，最後一列逐項 abs≤0.0002+0.0002×abs(reference)，重置後逐位一致。負對照將 shared reader 提前及遺漏 routed 支路必須超界。超限 2049 位置與六種無效序列在載入前拒絕。回歸原四模式與 CTest。所有實機測試沿既有隔離入口與四把鎖，無新部署。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT"`，沿用 SM120 官方快照與建置。2026-12-20 RTX PRO 5000、300 W、CUDA 13.2、Release、NumPy 2.5.3 實測：12 個位置、884,736 個 FP32 值通過逐項對照，FFN 合併寫回最大絕對誤差 1.69109e-6。原七 token 重置重播逐位相同；提前讀 shared 與漏 routed 的負對照各在 12/12 個位置可區分。7 組非法／超限輸入正確拒絕。原模式、attention、route、experts（FD64）與 CTest 5/5 皆通過。未測 2048 位置的完整 block 逐值參考，也未驗 logits 或生成。

執行檔 SHA-256：`fde0896c64b3cc49ac06cd02821d7e73d695a3a6e071aaa5cc4c9ae0b03cffe4`。隔離收據 `/home/msz/.dgx-inference-tests/basalt-mi2okt32/receipt.json`，build/test exit 0。
