# 第 7 組 DeltaProduct 與 MoE 組合

接續 PR #19，限定同組 MoE，不擴展其餘 mixer。重用 routed BF16 投影、原 MXFP4 專家及來源尺度 shared FP8；第 7 組 attention 不新增 FP8 捨入。Router、Experts、Shared 接受 checkpoint 組號，預設仍為 5。新增獨立 `--block7`，在第 7 組 mixer 前保存 routed 結果，mixer 寫回後才讀 shared，再做一次 FFN 殘差寫回。

計畫及設計自審：CPU 從完整前綴與兩個 mixer／第一個 MoE 的獨立參考算出輸入，再讀第 7 組原始張量計算 top10、MXFP4 和 shared，固定 2e-4 混合門檻。測三組 12 位置、重置逐位、新 shared 與完整殘差、七組非法輸入。延後 routed reader、提前 shared reader、漏 routed 為反例。若失敗，先按 reader 時機與 FP8 邊界兩種解釋定位，不使用裝置輸出替代共同 oracle。沿用四鎖隔離，Basalt 停止。原十一模式逐位、CTest 回歸。只借用既有 Basalt 算子與狀態分離、TensorFold 同程序復原與 Hyperflare 有界映射的驗證原則，不複製上游程式。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --block7`。2026-12-21 RTX PRO 5000 72GB、300 W、CUDA 13.2 Release、NumPy 2.5.3，四鎖隔離 `basalt-9yc0uioz` build/test exit 0：第 7 組最後殘差 110,592 值、shared 36,864 值通過，最大絕對差分別為 9.78709614e-7、1.60560012e-6；完整 reset 重播逐位一致。三反例各 12/12 可辨，七組非法輸入拒絕。此前前綴、block、第 7 組 mixer 的獨立逐層參考均回歸通過；十一種既有模式各九位置含 reset 與 PR #19 來源重建執行檔逐位相同，Linux CTest 6/6 通過。入口已移除成功 scratch，Basalt 維持 inactive/disabled/Restart=no。

此段未包含 checkpoint 第 9 組及後續層、logits 或生成，TASK-005 仍未驗收。下一段先完整核對 hybrid pattern 與 44 個實際張量組，避免沿用曾經錯誤的連續 checkpoint 層號假設，再擴第 9 組與其餘 mixer。
