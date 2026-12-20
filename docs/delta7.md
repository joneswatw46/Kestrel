# Checkpoint 第 7 層 DeltaProduct 接續

PR #18 完成 dense FP8 與首個 MoE block 組合後，本段先驗 checkpoint 第 7 層的來源及 CPU 狀態參考。該層 attention 沒有 qscale_weight，shared 則有兩個，不能套用第 5 層 attention FP8 契約。

`tests/delta7_ref.py` 將第 7 層 BF16 attention 張量在記憶體內交給既有獨立 DeltaProduct reference，不重寫來源。以固定七個 token 驗有限輸出與 fresh/reset 重播，等長等末 token 的異前綴及單 token 無歷史為負對照，固定 2e-4 混合門檻。此處輸入仍是 embedding，尚未接到第 5 層 block 殘差，不能驗收共同 forward。

接續 CUDA 需核對 hybrid pattern 與 checkpoint 名稱的映射，將固定三個 DeltaProduct cache 槽改為四槽，確保 reset 清除新槽；在第 5 層 shared 寫回後接入後續 DeltaProduct，逐層對照這份獨立參考並核對原十種模式。若層結構、張量形狀或反例不成立，先回到設計處理，不能只增加 loop 深度。

首輪 `basalt-aa6pwha3` 因誤將缺少的 `layers.6` 當作下一個 DeltaProduct，在來源存在性檢查失敗，test exit 1，scratch 保留。四份 header 與 index 均無該前綴；params 的 hybrid pattern 在 `*` 後為 `E`，下一組 `M/E` 張量在 `layers.7`。不能由沒有 qscale 推論該來源存在。完整執行映射仍需對照官方實作，再擴 CUDA。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/delta7_ref.py "$CHECKPOINT"`。本段 CUDA、post-block 組合、其餘層及生成仍待驗，因此保留草稿。

2026-12-21 修正後的原四鎖隔離收據 `basalt-l38dw_sl` build/test exit 0，CPU reference 七個位置 129,024 值均有限、重播逐位一致，異前綴與無歷史反例可辨，17 個 BF16 attention 張量讀取成功。沒有執行該層 CUDA。成功入口 scratch 已移除，首次失敗 scratch 保留供追查；Basalt 保持 inactive/disabled/Restart=no，顯存 17 MiB，無測試或鎖持有者。
