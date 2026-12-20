# Checkpoint 第 7 層 DeltaProduct 接續

PR #18 完成 dense FP8 與首個 MoE block 組合後，本段先驗 checkpoint 第 7 層的來源及 CPU 狀態參考。該層 attention 沒有 qscale_weight，shared 則有兩個，不能套用第 5 層 attention FP8 契約。

`tests/delta7_ref.py` 將第 7 層 BF16 attention 張量在記憶體內交給既有獨立 DeltaProduct reference，不重寫來源。以固定七個 token 驗有限輸出與 fresh/reset 重播，等長等末 token 的異前綴及單 token 無歷史為負對照，固定 2e-4 混合門檻。此處輸入仍是 embedding，尚未接到第 5 層 block 殘差，不能驗收共同 forward。

接續 CUDA 需核對 hybrid pattern 與 checkpoint 名稱的映射，將固定三個 DeltaProduct cache 槽改為四槽，確保 reset 清除新槽；在第 5 層 shared 寫回後接入後續 DeltaProduct，逐層對照這份獨立參考並核對原十種模式。若層結構、張量形狀或反例不成立，先回到設計處理，不能只增加 loop 深度。

2026-12-21 映射核對及設計收斂：官方參考固定 `16916ca8d880553d3fa46e40715654c1b6d2f2c3`，[`layer_pattern.py`](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/common/layer_pattern.py) 將 `M`／`*` 各建一個 mixer block，隨後 `-`／`E` 歸入該 block。[`model.py`](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/model.py) 的 `map_ml5_weight_name` 再按 sublayer index 查 block，並映射同組 attention／FFN 名稱。兩檔 SPDX Apache-2.0，倉庫 LICENSE 已核對；此處只借用命名與階段契約，沒有複製實作。pattern 的 5/6 為 `*E`，7/8 為 `ME`；所以第 5 組的 shared 寫回後，下一個 mixer 讀第 7 組 attention，第 7 組自己的 MoE 尚未包含。

本段計畫：新增獨立 `--delta7`，重用 `--prefix-fp8` 整段和既有 DeltaProduct 算子，配置四個狀態槽且 reset 全清，保留舊模式預設三槽。獨立 CPU 從完整前綴與 MoE 參考殘差計算新 mixer，不以裝置輸出餵 oracle。預先固定 2e-4 混合門檻，驗三組共 12 位置、逐層、shared、新 mixer、重置逐位一致與非法輸入；逐步清空新狀態、略過 mixer 為負對照。Basalt 的算子／狀態分離原則在此用於區分輸入錯誤與狀態污染；TensorFold 的同程序復原原則以 reset 後重播檢驗；Hyperflare 的有界開檔方式沿用既有 `experts.load`，不增加長期張量映射。兩個競爭解釋為第 7 組輸入殘差時機錯誤，或第四槽重用／漏 reset；第一個偏離位置與 reset 對照分辨兩者。未通過則保留收據，不放寬門檻。回歸原十模式逐位與 CTest。

首輪 `basalt-aa6pwha3` 因誤將缺少的 `layers.6` 當作下一個 DeltaProduct，在來源存在性檢查失敗，test exit 1，scratch 保留。四份 header 與 index 均無該前綴；params 的 hybrid pattern 在 `*` 後為 `E`，下一組 `M/E` 張量在 `layers.7`。不能由沒有 qscale 推論該來源存在。完整執行映射仍需對照官方實作，再擴 CUDA。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/delta7_ref.py "$CHECKPOINT"`。本段 CUDA、post-block 組合、其餘層及生成仍待驗，因此保留草稿。

2026-12-21 修正後的原四鎖隔離收據 `basalt-l38dw_sl` build/test exit 0，CPU reference 七個位置 129,024 值均有限、重播逐位一致，異前綴與無歷史反例可辨，17 個 BF16 attention 張量讀取成功。沒有執行該層 CUDA。成功入口 scratch 已移除，首次失敗 scratch 保留供追查；Basalt 保持 inactive/disabled/Restart=no，顯存 17 MiB，無測試或鎖持有者。

`OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --delta7` 驗證共同 CUDA 路徑。2026-12-21 RTX PRO 5000 72GB、300 W、CUDA 13.2 Release、NumPy 2.5.3，四鎖入口 `basalt-dl7rv0lx` build/test exit 0：前綴與首個 block 的 884,736 值、shared 的 36,864 值及第 7 組 mixer 的 110,592 值均通過獨立參考。新 mixer 最大絕對差 1.00160296e-6，reset 後逐位一致；逐步清空狀態反例 9/12 可辨（三個首 token 沒有歷史），略過 mixer 12/12 可辨。七組非法輸入拒絕，原十模式各九位置含 reset 與 PR #18 來源重建的執行檔逐位一致，CPU 前置參考回歸與 CTest 6/6 通過。成功 scratch 已由入口移除；Basalt 維持停止。

本段只到第 7 組 mixer 寫回，尚未執行同組 MoE、其餘 block、logits 或生成。下一段在第 7 組 mixer 前讀取 routed shortcut，mixer 後讀取 shared，接入該組來源的尺度；不能讓路由改讀 mixer 後的殘差，也不能套用第 5 組 attention FP8。
