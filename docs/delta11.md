# 無 FFN 的第 11 組 DeltaProduct

接續 PR #23，完整 hybrid 映射的 stage 11 為 M、source 11、slot 5，後面直接是 stage 12 attention；不可套用前兩組的 MoE 結尾。本段新增 `--delta11`，只在第 9 組 FFN 寫回之後跑該 mixer，配置六個獨立 DeltaProduct 槽並保留全部 reset。原十四模式維持不變。

計畫及設計自審：重用 Layer 與 Session，獨立 CPU 從前綴、MoE7、mixer9 和 MoE9 自行計算輸入，再讀來源 11 的原始張量；不使用裝置輸出。固定 atol=rtol=2e-4，三組十二位置逐層、reset 逐位、七組非法輸入，清空新槽與略過 mixer 為反例。競爭解釋為上游殘差錯誤或第六槽污染，以第一偏離層與 fresh/reset 對照區分。沿用三引擎既有狀態分離、同程序復原與有界開檔原則。四鎖隔離，Basalt 停止。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --delta11`。

2026-12-21 RTX PRO 5000 72GB、300 W、CUDA 13.2 Release、NumPy 2.5.3，隔離 `basalt-i5hq59x_` build/test exit 0：新增 110,592 值符合獨立 CPU 參考，最大絕對差 1.10225365e-6。reset 逐位一致，清空第六槽 9/12、略過 mixer 12/12 可辨；七組非法輸入拒絕。完整前綴逐層回歸與十四模式各九位置逐位比較均通過，基準為 PR #23 來源重建。Linux CTest 6/6、本機 4/4 通過，成功 scratch 已清理，Basalt inactive/disabled/Restart=no。

接續第 12 組前，必須將 attention 種類與來源組號解耦，為它配置獨立 keys、values、position 並 reset；只換權重但沿用第 5 組 cursor 或內容是明確反例。先驗該組來源尺度與短因果 CPU 參考，再整合共同 forward。此處未包含第 12 組 attention、後續層、logits 或生成；TASK-005 尚未驗收。
