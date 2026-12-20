# Hybrid checkpoint 映射前置驗證

PR #20 後的下一段先驗 metadata，不把張量組號當連續 forward 層號。延續官方固定版本的 pattern 語意：`M`、`*` 建 mixer，`-` 的 dense 使用自身 sublayer index，`E` 的 FFN 張量存於前一個 mixer 的來源組。先列出完整 72 階段、40 mixer 和 44 個實際來源組，再核對必需投影、connection、512 專家及尺度形狀。不讀權重 payload、不新增量化、不執行其餘層 GPU。

設計自審：單次開啟四份 header，與獨立 index 的張量集合比對；每個 stage 記錄來源組與 DeltaProduct 狀態槽。原缺失 `layers.6`、把 DeltaProduct 當 attention、遺失 mixer 投影、遺失 shared 尺度為反例。任何不符都保留失敗收據，先修正映射設計，再進入通用 forward。此檢查不涵蓋 sparse indexer 算術、完整 dtype 數值、來源 SHA 重驗、logits 或生成。

重播：`python3 -B tests/hybrid_map.py "$CHECKPOINT"`。2026-12-21 在 RTX5000 原四鎖入口做 CPU metadata 驗證，`basalt-nbpmpwhx` build/test 0。補強反例後再於 `basalt-vet6159y` build/test 0，固定有效 pattern 及張量形狀，只把第 7 組重編為缺失第 6 組，避免第一種反例只由 pattern 計數錯誤攔截。最終 72 階段、40 mixer、32 DeltaProduct 槽、44 來源組、58,436 個張量條件通過，四反例均拒絕；不讀 payload、不執行新增 GPU forward。兩輪成功 scratch 已清理，Basalt inactive/disabled/Restart=no。

下一步為 `(9,M,source9,slot4)`、`(10,E,source9)`、`(11,M,source11,slot5)`、`(12,*,source12)`、`(13,E,source12)`。應先擴可選深度與按 mixer 分配的狀態槽，逐層核對第 9 組；第 11 組沒有 FFN，不能無條件追加 MoE。第 12 組需要自己的 KV 狀態，不能共用第 5 組 cursor 或 keys。完整 forward 與 TASK-005 待驗。
