# 同一程序取消一筆文字請求

TASK-005 沿用 DES-005 的單路順序、官方快照、[文字逐層基準](text-logits.md)和[固定詞段](text-recovery.md)。原本的 SIGTERM 測試會銷毀程序及 CUDA context。這裡讓同一份權重、同一個 Session 和同一組狀態配置在取消後繼續處理下一筆。

## 介面與重播

依 [SM120 隔離條件](sm120.md)建置並核對七份來源檔案。以下指令在首個 ID 後取消第一筆，第二筆完成四個 ID。

```sh
printf 'cancel\nnext\nnext\nnext\n' | build/gpu/kestrel-prefix --step 4 "$CHECKPOINT" 1 2599 9056 1398 10188 1460 reset 1 17 42
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python -B tests/text_cancel.py build/gpu/kestrel-prefix "$CHECKPOINT"
python -B tests/text_logits.py build/gpu/kestrel-prefix "$CHECKPOINT"
python -B tests/text_recovery.py build/gpu/kestrel-prefix "$CHECKPOINT"
```

`--step N` 一開始就驗證所有請求以及每筆提示加 N−1 個回饋 ID 的容量。每個 ID 一行。除最後一個 ID 外，每次由 stdin 讀取一行 `next` 或 `cancel`。前者將剛輸出的 ID 送回模型，後者捨棄尚未生成的部分。取消會清空各層 K、V 儲存區。兩種結束方式都歸零 KV 游標、DeltaProduct 和卷積歷史，待裝置完成後輸出 `cancelled` 或 `done`，才處理後續提示。缺少指令、未換行或未知指令均以錯誤結束整個程序。原有 `--greedy` 不讀 stdin。

可將 `KESTREL_STEP_TRACE` 指到本次隔離 scratch 中的新檔案，逐位置寫出與 `--logits` 相同的二進位列。測試另跑一遍未啟用追蹤的路徑，避免額外的同步讀取掩蓋輸出或重置問題。這是預先列出提示、在 ID 邊界協作取消的單路驗證，未測 prefill 中斷、執行中的 kernel 搶占或並行服務。

## 設計與反例

借用 Basalt v0.10.0 的 KV 狀態對照、TensorFold 1.4.6 的失敗後復用和 Hyperflare bfb4bde5 的中止後資源交還思路。只借用驗證方法。輸出控制若漏掉中止，下一行或實際執行的位置數會出錯。若只是先前狀態滲入下一筆，ID 仍可能相同，因此每一筆也要從空狀態另起程序逐位比對完整前綴、末端隱藏向量及全部分數。

同一次程序依序跑 A 首 ID 取消、B 完成、A 第三個 ID 取消、B 完成、A 完成。兩次取消均不消耗剛輸出的 token。A 和 B 的完整生成歷史另由 CPU 從 embedding 獨立推進，核對 72 階段和全詞表，沿用 `atol=rtol=2e-4`、第一名完全相同與重置逐位一致的條件。取消的兩段只取已執行的前綴。既有 47 個位置另跑原測試，A 的九個位置只計一次。

## 2026-12-21 實測

RTX PRO 5000 72 GB 單卡、300 W、CUDA 13.2 Release、官方 8b1fcd46 的七份來源摘要通過。每筆最多生成四個 ID。下表列出同一程序內的實際順序，啟用和停用追蹤的兩次執行輸出相同。

| 請求 | 提示 ID | 已輸出的 ID | 結束 | 實際位置數 |
| --- | --- | --- | --- | ---: |
| A | 1 2599 9056 1398 10188 1460 | 13125 | cancelled | 6 |
| B | 1 17 42 | 1323 1266 1468 1080 | done | 6 |
| A | 同上列 A | 13125 1046 3339 | cancelled | 8 |
| B | 同上列 B | 1323 1266 1468 1080 | done | 6 |
| A | 同上列 A | 13125 1046 3339 1460 | done | 9 |

五筆 35 位置的追蹤與各自從空狀態執行的 `--logits` 逐位相同，沒有額外位置。未追蹤時由 Python 寫入取消指令前至讀完回覆的兩次間隔為 0.083 和 0.063 ms，追蹤時為 0.077 和 0.063 ms。只計已到達 ID 邊界後的控制往返及清理，不含等待該 ID 的時間。樣本不足以估計尾延遲。

兩段完整歷史共 15 個位置，72 階段、全詞表第一名 15/15、重置和兩項負對照通過。末端隱藏值最大絕對差 3.184101e-6，3,932,160 個 logits 最大絕對差 9.32022999e-7。單步生成不需額外指令。EOF、缺行尾的 `next`、未知指令均在第一個 ID 後以錯誤退出，沒有繼續下一筆。另在本機重播這五筆的輸出，分別注入多餘 ID、錯誤結束標記、B 的第二個 ID 污染、截斷最後一行及結束後殘留輸出，比對器均拒絕。

第一次建置 `basalt-r626mukb` 的 CTest 6/6 通過。摘要步驟的 `tests/*` 也選到 `__pycache__` 目錄，建置腳本退出 1，未進入生成測試。依入口規則保留該次 scratch。重跑指定 `.cpp`、`.py` 與 `.sha256` 檔，核對全部 62 個建置輸入，未更動程式或驗證門檻。
