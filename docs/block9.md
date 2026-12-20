# 第 9 組 MoE

接續 PR #22 的 mixer 9。本段限定同組 routed shortcut、原 MXFP4 專家、shared FP8 和一次 FFN 殘差寫回，新增 `--block9`。保留原十三模式；不包含 stage 11、12、logits 或生成。

計畫及設計自審：重用 Router、Experts、Shared 的來源組參數；獨立 CPU MoE 參考增加來源組參數，預設仍是 7。完整 CPU 前綴產生 mixer 前後殘差，routed 讀 mixer 前、shared 讀 mixer 後。固定 atol=rtol=2e-4，三組十二位置逐層比對、reset 逐位、十三模式回歸與七組非法輸入。延後 routed、提前 shared、漏 routed 三反例須可辨；否則回到 reader 時機與 FP8 邊界兩種解釋定位。沿用既有三引擎的狀態分離、同程序復原和有界讀取原則，不複製上游。原四鎖隔離，Basalt 維持停止。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --block9`。

2026-12-21 RTX PRO 5000 72GB、300 W、CUDA 13.2 Release、NumPy 2.5.3，隔離 `basalt-k0krgq3j` build/test exit 0。第 9 組最後殘差 110,592 值、shared 36,864 值符合獨立 CPU 參考，最大絕對差分別 1.29764812e-6、1.54227018e-6。reset 逐位一致，三個 reader／漏 routed 反例各 12/12 可辨；七組非法輸入拒絕。既有前綴逐層參考通過，十三種模式各九位置與 PR #22 來源重建執行檔逐位一致。Linux CTest 6/6、本機 4/4 通過；成功 scratch 已移除，Basalt inactive/disabled/Restart=no。

下一步 stage 11 的 DeltaProduct 使用第六槽，沒有 FFN；stage 12 的 attention 必須另配 KV。不能因前兩組皆接 MoE，就把這個順序套到所有 mixer。TASK-005 與完整生成尚未驗收。
