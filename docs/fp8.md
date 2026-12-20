# 官方 FP8 執行路徑：進行中

延續 TASK-005、DES-005，[第 5 層參考](moe-block.md)完成後，先補足官方量化算術再擴層。官方 8b1fcd46 params 指定 E4M3 權重與動態 activation、每 32 個輸入值一組、UE8M0 尺度。先重用來源 qscale_weight，驗執行時捨入，不重做量化、寫出衍生權重或使用 Basalt pack。

目前實作 `tests/fp8_weights.py` 是獨立 CPU oracle：以 E4M3FN 有限值表及鄰值距離選取、同距取偶、飽和 448，保留 signed zero，依來源 F32 正二次冪尺度還原。已自審幾何、非有限值及非法尺度的拒絕。這不是 CUDA 實作，也還沒驗 activation 動態尺度。參照 Basalt a4cfc94f（MIT）的 mistral5_reference.py 及 checkpoint_mistral5.py 核對契約，演算法以獨立查表實作，未移植其位元編碼。

2026-12-20 RTX5000 隔離環境、NumPy 2.5.3，執行 `OPENBLAS_NUM_THREADS=4 python3 -B tests/fp8_weights.py "$CHECKPOINT"`：254 個正負有限值、252 個正負同距點、飽和、signed zero 和五組非法尺度測試通過。來源共享專家的兩矩陣各 12,582,912 個值，套用既有尺度的 FP8 執行時捨入後：

| 矩陣 | 與 BF16 有差的值 | 最大絕對差 | RMS 差 |
| --- | ---: | ---: | ---: |
| w1 | 11,840,728 | 0.0078125 | 0.000497057 |
| w2 | 11,844,606 | 0.01953125 | 0.000498608 |

這個反例否定「BF16 原值直接運算即可代表官方 FP8」；它只比較數值表示，不是生成品質或速度結論。未產出任何模型副本。收據 `/home/msz/.dgx-inference-tests/basalt-ddsf7r63/receipt.json`，build/test exit 0，Basalt inactive、disabled、Restart=no，顯存 17 MiB。

下一段明確範圍：先在 CUDA 驗相同有限值、同距點與來源 shared 矩陣的逐值捨入及還原，再接回投影；固定 activation 動態尺度的參考與邊界後才能比對整層。不可用本 CPU oracle 的通過宣告官方 SM120 FP8 已完成。之後再擴展其餘層、最終 logits 與 greedy 生成。現有 BF16/FP32 四模式及 --block 均須保留作定位對照。
