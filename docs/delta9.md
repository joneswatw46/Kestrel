# 第 9 組 DeltaProduct

延續 PR #21 的完整來源映射，本段限定 stage 9 的 mixer，接在第 7 組 MoE 寫回之後，不包含第 9 組 MoE。計畫重用原 Layer、Session 及獨立 CPU mixer；新增 `--delta9`，第五狀態槽獨立配置並由 reset 清空，保留原十二模式。CPU oracle 從完整前綴與第 7 組 MoE 自行算出輸入，不使用 GPU 中間值。

設計自審：來源 9 對應 Delta slot 4；此映射只適用本段，不延伸成一般的 source/2 規則。三組共十二位置固定 atol=rtol=2e-4，逐層與最後殘差比對、同程序 reset 逐位重播、非法輸入與既有十二模式逐位回歸。競爭解釋為前層殘差錯誤或狀態槽污染；以首個偏離層、清空狀態與略過 mixer 的反例區分。借用 Basalt 的算子／狀態分離、TensorFold 的同程序復原及 Hyperflare 的有界映射原則，保持既有 expert reader 生命週期。不複製上游程式。四鎖與隔離入口維持不變，Basalt 停止。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --delta9`。

2026-12-21 RTX PRO 5000 72GB、300 W、CUDA 13.2 Release，四鎖隔離 `basalt-hz3hxucm` build/test exit 0：新增 110,592 值符合獨立 CPU 參考，最大絕對差 1.10298669e-6；reset 重播逐位一致。清空第五槽反例 9/12 可辨（首 token 無歷史），略過 mixer 12/12 可辨。既有全部逐層參考通過，十二模式各九位置與 PR #20 來源重建執行檔逐位相同，非法輸入七組拒絕，Linux CTest 6/6、本機 4/4 通過。成功 scratch 由入口移除，Basalt inactive/disabled/Restart=no。

本段確認來源組號與槽號不同；完整 hybrid 映射仍是後續擴層的依據，不採用 source/2 作通用規則。下一段接第 9 組自身 MoE，再到沒有 FFN 的第 11 組及獨立 KV 的第 12 組。完整生成及 TASK-005 尚未驗收。
