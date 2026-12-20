# 生成期間的檔案描述符不足

TASK-005／DES-005，沿用 [單路逐步生成](text-cancel.md)及同一組 A、B 提示。RTX PRO 5000 72 GB、300 W、CUDA 13.2 Release，官方 8b1fcd46，按需讀取所選專家。這項測試只對本次建立、已載入模型且正在等控制指令的子程序設定 `RLIMIT_NOFILE` 軟上限。保留硬上限、其他程序及系統設定。

## 原始反例

Hyperflare 的 descriptor-pressure 提醒開檔失敗須與缺檔分開處理。TensorFold 的 tp-unwind 提醒要在資源初始化之後另測失敗。Kestrel 的 `tests/fd.cpp` 已能在 CPU 重用 Checkpoint，但無法證明生成時能重用已寫入部分狀態的 Session。因此沿用 Basalt 的空狀態對照，檢查取消本身與下一筆的讀取邊界。

在 PR #30 執行檔收到 A 首個 ID 13125 後，分別傳送 `next` 或 `cancel`，生成上限為兩個 ID。限制組的子程序軟上限降為 0，直到退出。只要單獨取消仍開啟下一個權重檔案，便應和繼續解碼一樣遇到 EMFILE。若後面有 B 才出錯，須核對取消已回覆，失敗來自下一筆。

| 控制 | 後續 B | 限制新開檔 | 首 ID 後的輸出 | 結果 |
| --- | --- | --- | --- | --- |
| next | 有 | 否 | 1046、done、1323、1266、done | 退出 0 |
| cancel | 無 | 是 | cancelled | 退出 0 |
| next | 無 | 是 | 無 | EMFILE，退出 1 |
| cancel | 有 | 是 | cancelled | EMFILE，退出 1 |
| cancel | 有 | 否 | cancelled、1323、1266、done | 退出 0 |

四鎖收據 `basalt-zxpu1p64` 0/0 表示五組觀測符合預測。兩筆 EMFILE 都讓整個程序退出，當時尚無同程序復原。報告 SHA-256 為 `609b94045a7cc3646293aa57c586120f395bfd76711f1b49f515f1f40875742b`，重播腳本保存在該次建置配方中。

## 第一版仍會退出的反例

初版僅捕捉讀取專家時的 EMFILE，仍在零額度下執行 CUDA 清理。收據 `basalt-rsftlxwe` 為 0/1，正常 53 位置及 20 種舊模式通過。A 解碼時中斷後能恢復，但取消 A 再進入 B，開啟追蹤時在錯誤標記前收到 EOF。這次測試沒有保留該子程序的 stderr，不能直接推斷原因。

保留執行檔 `a1673b3431ae9cf78e03184eab9b42ad91b2d169162444b80db763f896bdc11f` 並補收錯誤。收據 `basalt-rsafvd3d` 仍為 0/1。先開追蹤重播三次，三次都完成。接著未開追蹤也發生 EOF，子程序退出 1，CUDA 回報 `OS call failed or operation not supported on this OS`。追蹤不是失敗的必要條件。只在 Checkpoint 讀取處分類錯誤無法涵蓋整個程序的開檔額度耗盡。這兩次未定位到確切的 CUDA 呼叫。

## 復原契約與驗證

只有 `--step` 在推進 token 時遇到 EMFILE 且仍有下一筆提示才走復原路徑。每次推進前先以 `dup` 短暫複製標準輸出描述符並立即釋放，檢查當下能否再配置一個描述符。檢查失敗時避免發出該位置的 GPU 工作。若推進期間的檔案讀取另遇 EMFILE，亦交給相同處理流程。這不是額度預留，無法保證之後的開檔一定成功。

收到 `error EMFILE` 表示該筆請求失敗，呼叫端須丟棄其未完成回答。呼叫端恢復可用檔案額度後送一行 `resume`。程序此時才清空 KV、重置所有 DeltaProduct 狀態及卷積歷史，等待裝置完成，跳過失敗提示的剩餘部分，從下一筆重新開始。程序最終退出 0 仍須逐筆檢查終止標記。最後一筆、CUDA 錯誤、其他資源錯誤與不支援互動的模式維持原退出規則。若收到錯誤後未明確恢復，程序以錯誤退出。

每次推進前記住可定位的逐步追蹤檔位置。若在讀取專家時失敗，將寫入位置退回該 token 的起點。下一筆首個完整位置會覆蓋不含 logits 的部分列。完整程序成功後才可讀取檔案。以獨立程序的 A 六個提示位置、B 六個完整位置、A 九個完整位置逐位比對，任何截斷、額外值或殘留都判失敗。

在 [原隔離環境](sm120.md) 執行以下指令。測試中的兩個失敗點分別為 A 的首個生成 ID 送回模型時，以及取消 A 後進入 B 的第一個位置時。恢復後同一程序都要完成 B 和 A。另驗最後一筆及錯誤的復原指令。

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python -B tests/text_fd.py build/gpu/kestrel-prefix "$CHECKPOINT"
python -B tests/text_cancel.py build/gpu/kestrel-prefix "$CHECKPOINT"
python -B tests/text_logits.py build/gpu/kestrel-prefix "$CHECKPOINT"
python -B tests/text_recovery.py build/gpu/kestrel-prefix "$CHECKPOINT"
```
