# Shared FP8 組合參考：進行中

延續 TASK-005 已合併的權重與動態 activation 算術，下一段接入第 5 層 shared w1／capped squared ReLU／w2。先建立獨立參考，之後才將 CUDA shared 投影改成可選 FP8 路徑；原 BF16 `--block` 保留。

`tests/shared_fp8.py` 重用前六層 FP64 參考的殘差、來源 BF16 權重和 qscale。reader/RMS 後取 FP32 輸入，依已驗每32值尺度捨入；w1、w2 各用來源尺度捨入，再以 FP64 dot 作累加參考。兩投影間的 capped squared ReLU 結果取 FP32 後再做動態捨入。這明確定義了參考中的 cast 位置，還不是官方 GEMM 累加精度或 CUDA shared 組合驗證。

自審保留 shortcut 讀取時機、共享 reader 在 attention 寫回之後，以及 routed 分支原有責任；本段不修改這些路徑。先推翻三種候選捷徑：漏掉權重捨入、漏掉 activation 捨入、提前讀取 shared 殘差。採原固定七 token、[0,42]、[137,8191,65537]，用現有 abs≤0.0002+0.0002×abs(reference) 門檻判斷能否識別負對照。

2026-12-20 RTX5000 隔離入口，NumPy 2.5.3、OPENBLAS_NUM_THREADS=4：12 個位置的三種錯誤對照均 12/12 超界；各自最大絕對差為 0.408269718、0.338426890、15.0448883。這些是與錯誤對照的差異，不是 CUDA 誤差或品質成績。參考輸出均有限。未執行 CUDA shared 組合、重置或 logits，不能據此驗收 TASK-005。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/shared_fp8.py "$CHECKPOINT"`。原四把鎖與隔離入口，run `basalt-wixnc_nr`，build/test exit 0，本機收據 `build/shared.json`，scratch 由入口清理。沒有寫出任何權重或 activation 副本。

接續位置：新增可選 shared FP8 模式；重用已驗的權重捨入及 activation 算術、每次覆寫工作區，先與本參考核對 shared 輸出，再驗與 routed 合併後的殘差、重置逐位一致及原五模式回歸。遇 rounding threshold 差異須檢查 cast 與累加，不能放寬既有門檻。其餘層、官方 GEMM 與生成仍待後續驗證。
