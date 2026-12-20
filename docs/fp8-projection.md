# 第 5 層 attention FP8 投影

延續 TASK-005 shared FP8 分段，先驗證 attention wq、wk、wv、wo 的來源尺度與裝置投影，再接回 attention。官方固定快照中的 routed down/up 沒有 qscale_weight，維持既有 BF16 路徑，不能因為相鄰共享專家使用 FP8 就套用同一契約。

本段重用 `kestrel-fp8` 的 E4M3 捨入和逐 32 值動態 activation。新增 `--project COLS`：原有 count、FP32 weight、每 32 值一個來源尺度後，再傳 COLS 個 FP32 activation；輸出 count/COLS 個 FP32 投影值。使用 FP64 累加再落回 FP32，隔離 GEMM 累加與捨入的影響，不代表官方 FP8 Tensor Core 算術。只在裝置與程序記憶體內運算，不寫出新權重。

設計審查：沿用最多 16M 權重值的驗證上限，檢查完整整數、32 值分組、矩陣整除、有限輸入、正二次方來源尺度、截斷及多餘資料；原有兩種傳輸保持不變。採獨立查表捨入與 NumPy FP64 dot，比對門檻預先固定為 abs ≤ 0.0002 + 0.0002 × abs(reference)。四矩陣各用固定種子、跨組尺度的輸入、相反數與零，逐程序重播須逐位一致。錯誤對照為漏權重捨入、漏 activation 捨入、組尺度倒序；每個非零輸入都必須能識別。此段不改 prefix、attention 或 block 模式。

```sh
OPENBLAS_NUM_THREADS=4 python3 -B tests/fp8_projection.py build/gpu/kestrel-fp8 "$CHECKPOINT"
```

回歸原權重捨入、動態 activation、shared FP8 block 及 CTest。實測僅透過 RTX5000 原四鎖與隔離入口，測後維持 Basalt 停止。完整 attention、其餘層、logits 與文字生成仍待驗。

2026-12-20 RTX PRO 5000 72GB、300 W、CUDA 13.2、Release、NumPy 2.5.3、OPENBLAS_NUM_THREADS=4，隔離收據 `basalt-v0rqhgdh`：四矩陣共 23,040 個輸出值通過，最大絕對差 3.609e-6 以內；三種錯誤對照各 8/8 超界，13 組非法參數／資料皆拒絕，重播逐位一致。權重捨入、4,817 組動態 activation、shared block 的 884,736 個值與重置回歸均通過，CTest 6/6。動態極值測試保留既有 NumPy 溢位警告，投影輸出均有限。

首輪 `basalt-v4swfmsf` 的投影與權重驗證通過，但回歸配方錯把 checkpoint 傳給只收 binary 的 activation 腳本，test exit 2，缺少最終證據，scratch 依入口規則保留。只修正配方後重跑成功；不將首輪當作完整驗收。這也說明單一算子通過不足以宣稱整輪回歸成功。
