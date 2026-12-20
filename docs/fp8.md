# 官方 FP8 權重捨入驗證

延續 TASK-005、DES-005，[第 5 層參考](moe-block.md)完成後，先補足官方量化算術再擴層。官方 8b1fcd46 params 指定 E4M3 權重與動態 activation、每 32 個輸入值一組、UE8M0 尺度。先重用來源 qscale_weight，驗執行時捨入，不重做量化、寫出衍生權重或使用 Basalt pack。

目前實作 `tests/fp8_weights.py` 是獨立 CPU oracle：以 E4M3FN 有限值表及鄰值距離選取、同距取偶、飽和 448，保留 signed zero，依來源 F32 正二次冪尺度還原。已自審幾何、非有限值及非法尺度的拒絕。這不是 CUDA 實作，也還沒驗 activation 動態尺度。參照 Basalt a4cfc94f（MIT）的 mistral5_reference.py 及 checkpoint_mistral5.py 核對契約，演算法以獨立查表實作，未移植其位元編碼。

2026-12-20 RTX5000 隔離環境、NumPy 2.5.3，執行 `OPENBLAS_NUM_THREADS=4 python3 -B tests/fp8_weights.py "$CHECKPOINT"`：254 個正負有限值、252 個正負同距點、飽和、signed zero 和五組非法尺度測試通過。來源共享專家的兩矩陣各 12,582,912 個值，套用既有尺度的 FP8 執行時捨入後：

| 矩陣 | 與 BF16 有差的值 | 最大絕對差 | RMS 差 |
| --- | ---: | ---: | ---: |
| w1 | 11,840,728 | 0.0078125 | 0.000497057 |
| w2 | 11,844,606 | 0.01953125 | 0.000498608 |

這個反例否定「BF16 原值直接運算即可代表官方 FP8」；它只比較數值表示，不是生成品質或速度結論。未產出任何模型副本。收據 `/home/msz/.dgx-inference-tests/basalt-ddsf7r63/receipt.json`，build/test exit 0，Basalt inactive、disabled、Restart=no，顯存 17 MiB。

## CUDA 逐值對照

本段沿用上述設計，僅加入 `kestrel-fp8` 驗證執行檔和 `tests/fp8_cuda.py`。CPU 查表與 CUDA intrinsic 採不同演算法；競爭解釋為「來源 BF16 可直接當作 FP8」與「需先依既有尺度捨入」。來源矩陣中改變的值可否決前者，有限值、同距點及其相鄰 FP32 值可推翻錯誤的捨入方式。非單位尺度檢查比例還原。自審確認沒有修改既有 prefix、權重載入或狀態路徑，輸入的幾何、有限值和尺度在配置 GPU 前檢查，GPU buffer 用既有 RAII 回收。

CUDA 使用 [NVIDIA FP8 conversion API](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP8__MISC.html) 的 E4M3、nearest-even 和 SATFINITE。驗證傳輸為同機原生端序的 count、FP32 值及每 32 值的來源尺度，輸出只經 pipe 回 CPU；模型和中間值均留設備端。此工具上限 16,777,216 個值，用於有界矩陣比對，不是正式模型 API。

2026-12-20，同一 RTX5000、CUDA 13.2、Release：兩個 shared 矩陣各 12,582,912 個值與 CPU 參考逐位相同，各自第二次程序重播逐位一致。768 個測試位置（含補齊）涵蓋所有有限值、正負同距點、正同距點兩側相鄰值、飽和和 signed zero，單位及非單位尺度兩組均逐位相同。五種非法尺度和 NaN 輸入拒絕，CTest 5/5 通過。來源矩陣仍能識別 BF16 bypass 反例。未量測速度。

重播沿 SM120 建置：`OPENBLAS_NUM_THREADS=4 python3 -B tests/fp8_cuda.py build/gpu/kestrel-fp8 "$CHECKPOINT"`。原四把維護鎖與 `inference-remote-test.py` 入口保留；build/test exit 0、scratch 已按入口清理，本機收據 `build/cuda-fp8.json`，run `basalt-x1qdcx6x`，報告 SHA-256 `ae3a73e9669f1e827511639196e346ba9a5de7c61bf82234eafa58e4a2b2f585`。執行檔 SHA-256 `914c4f51f0e4fdfdc20c124a9a5eb8b97708c69a1434068b2927ee135b9b53ee`。測後 Basalt inactive、disabled、Restart=no，顯存 17 MiB。

通過範圍僅為執行時來源尺度的權重捨入與還原，還沒接回投影、動態 activation 或官方 FP8 GEMM。下一段先固定 activation 動態尺度的參考與邊界，才能比對整層；之後擴展其餘層、最終 logits 與 greedy 生成。TASK-005 尚未驗收。現有 BF16/FP32 四模式及 --block 保留作定位對照。
