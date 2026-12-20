# 來源 12 的 MoE 與第 13 階段

接續 [來源 12 attention](attention12.md) 的 TASK-005、DES-005。先驗 `--block12` 的兩條分支，再向後延伸。依 [hybrid 映射](hybrid-map.md)，第 13 階段是來源 12 的 E，沿用同組權重。router 和 routed experts 讀第 11 階段輸出，shared expert 與 writer 讀第 12 階段輸出。重用已驗證的寬累加與原尺度、六個 DeltaProduct 槽和兩組獨立 KV。原來的 45 列後追加 shared 一列與殘差三列，每列仍有 3,072 個 FP32 值。

設計自審將驗證分開。沿用既有 attention12 累積與局部測試，另從官方 embedding 逐段重算每個 token，將 CPU 參考在 attention 前、後的殘差分別交給 MoE。擷取的 CUDA 輸出只供比對與失敗定位。使用原三段和後加三段，固定 `atol=rtol=2e-4`，檢查有限值、重置重播、錯誤路由時點、提早讀取 shared、漏掉 routed 和無效 token。以前一版執行檔逐位驗證舊模式和新模式的前綴，避免將回歸誤判為新增算子問題。若出現 FP8 邊界差異，記錄第一處失敗與同輸入控制。測試只涵蓋短前綴，不涵蓋後續層、logits 或整模生成。

## 重播與結果

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python -B tests/hybrid_map.py "$CHECKPOINT"
python -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --attention12
python -B tests/prefix_replay.py build/gpu/kestrel-prefix "$CHECKPOINT" --block12
python -B tests/attention12_cuda.py build/gpu/kestrel-prefix "$CHECKPOINT"
```

2026-12-21，RTX PRO 5000 72 GB、300 W、CUDA 13.2、Release、SM120，沿用官方 checkpoint。六段共 26 個位置，不含重播。逐層比對通過，來源 12 shared 的 79,872 值最大絕對差 7.03353726e-6，三路寫回的 239,616 值最大絕對差 1.09316105e-6。三種反例各可辨 26/26，七種無效輸入均拒絕，重置後全部 49 列逐位相同。來源 12 attention 另以原三段累積及擷取輸入分開核對，最大絕對差分別為 8.58041046e-7 和 4.74785276e-7。

原四鎖隔離 `basalt-7u60gs52` build/test=0/0，Linux CTest 6/6、本機 4/4。對照 PR #25 的 `basalt-l8qetow7`，十位置含不同長度的重置序列 `1 42 42 1001 reset 0 42 reset 1 42 42 1001`，16 種既有模式及新模式的前 45 列逐位相同。實測 54 份原始碼與測試檔逐一核對摘要，執行檔 SHA-256 `23cc38c0469abf9da7c871f56b0be4ffc41a2ded28a8c9a950865bb1a1fb026f`，報告 `75df6d4e4bc5ad622b4f1a4c99c95bd76a1453b3b38b817fbf73c0d4cf299585`。

同入口 `basalt-bd55qnmj` 僅以 CPU 核對後續映射，build/test=0/0，報告 `d8ca31867534cdc450ba432609143010cb043a7d080f3df856343ebf09aa4a2e`。第 14、16、18、20 組需用 DeltaProduct 槽 6、7、8、9。第 20 組沒有 MoE，第 21 組使用第三份獨立 KV。原來的 `index / 2` 到第 14 組就會跳過槽 6，必須改以有效 mixer 數配置。這份 metadata 驗證尚未執行後續層。兩輪收據與五類證據齊備，scratch 已清理，Basalt 維持 inactive/disabled/Restart=no。
