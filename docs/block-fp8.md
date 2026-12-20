# 第 5 層 attention 與 shared FP8 串接

接續兩段已通過的數值驗證，新增 `--block-fp8`，把短因果 attention 四個 FP8 投影和共享專家 FP8 投影串在同一個第 5 層 block。routed 分支仍在 attention 前取 shortcut，原 BF16 down/up、MXFP4 所選專家維持既有算術；shared 在 attention 寫回後取值，兩支相加後只做一次 FFN 寫回。前五層仍為 BF16 參考，不能宣稱整模官方精度。

設計審查：重用 `--attention-fp8`、`--shared-fp8` 已驗證的配置與 kernel，只增加兩者同時啟用的模式，不改既有模式。獨立 CPU 組合參考使用查表捨入、FP64 attention 與現有 routed/shared oracle；沿用 2e-4 混合門檻、12 個位置、reset、提前讀 shared／漏 routed 反例及 7 組非法輸入。既有七模式須逐位不變。失敗必須保留，不放寬門檻或用裝置中間值代替預期值。

```sh
OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --block-fp8
```

2026-12-20 RTX PRO 5000 72GB、300 W、CUDA 13.2 Release、NumPy 2.5.3、OPENBLAS_NUM_THREADS=4，隔離收據 `basalt-9kxae1sr` build/test exit 0：12 位置、884,736 個前綴與殘差值通過，FFN 最終寫回最大絕對差 1.012e-6；36,864 個 shared 值最大絕對差 2.100e-6。七 token reset 重播逐位一致，提前 shared reader／漏 routed 各 12/12 可辨，七組非法輸入拒絕。獨立 attention/shared 回歸與 CTest 6/6 通過。

前六個既有模式對照先前保存的 shared 執行檔，逐位一致；補充隔離收據 `basalt-7p0rp34r` 重建 PR #15 的 attention 來源，只核對第七個 `--attention-fp8` 模式，固定十位置含 reset 的 2,322,432 bytes 也逐位相同。本次候選保存在設備私有 `Kestrel/artifacts/block-fp8-9kxae1sr`，SHA-256 `4e0534a5feb5d89b5d70bf0a0993137dfc1de61ac2902fa164d34ddb4d73f917`。

前五層的來源 header 另查到第 1、3 層 dense FFN 的 w1/w2 共四個 qscale_weight（形狀 12288×96、3072×384），下一段須補足其 FP8 算術。目前完整 block 通過不代表這四個早期投影已使用官方量化，也不代表完整文字生成。
