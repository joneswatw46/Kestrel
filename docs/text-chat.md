# Tekken v15 分詞與單輪對話

TASK-005／DES-005。在 [SM120 隔離環境](sm120.md)使用 Nano 95B 官方 `8b1fcd46` 和原始 `tekken.json`。沿用 [文字讀出](text-logits.md)的 72 階段、文字 ε = 1e-5、單路 greedy 和重置。單筆請求只有一則 user 文字，採預設模型設定。尚未處理多輪歷史、工具、圖像、停止詞與完整回答解碼。

## 為什麼要檢查輸入 ID

固定 [mistral-common 1.13.1](https://pypi.org/project/mistral-common/1.13.1/) 與 [tiktoken 0.12.0](https://pypi.org/project/tiktoken/0.12.0/)，讓官方 `MistralTokenizer.from_file` 直接讀同一份 checkpoint 詞表。兩個假設對 `aab` 有不同預測。

| 切法 | 不含 BOS 的 ID | 前兩個生成 ID |
| --- | --- | --- |
| 先合併順位較前的 ab | 1097 1419 | 1010 1284 |
| 先取左端最長的 aa | 13401 1098 | 1010 1284 |

兩段都能解碼成相同文字，提示末端 262,144 個分數卻全部不同，最大絕對差 13.0817685。官方結果為第一列。保留第二列作負對照。單驗生成結果會誤放行錯誤切法。沿用 Basalt 的空狀態比對與 TensorFold 逐項核對有序輸入的做法。Hyperflare 的開檔反例也適用於詞表，無法讀取就報錯，不可改用其他來源。重播另保留 [EMFILE 與取消回歸](text-fd.md)。

官方 `encode_chat_completion` 在 BOS 後先寫入 ID 36、以一般文字編碼的 `{"reasoning_effort": "high"}` 和 ID 37，再以 3 和 4 包住使用者文字。空字串保留邊界。出現在文字內的 `[INST]` 編成 1091、213975、1093。對照收據為 `basalt-wiq4kphm` 和 `basalt-yc17trr9`。先前兩種純文字切法的收據為 `basalt-nu63f0zo` 和 `basalt-dp31nqud`。

## 原生入口

在原本的 SM120 建置選項上加 `-DKESTREL_TEKKEN=ON`。需要具備 Unicode 支援的 PCRE2 8-bit 開發套件。預設關閉。載入時先對同一份記憶體內容核對詞表長度及 SHA-256，再解析詞條和編譯切分規則。每段以 byte 為單位，按順位合併相鄰片段，同順位先取左側。一般詞條加上 1000 的偏移。控制 ID 只由模板產生。

```sh
B=build/gpu/kestrel-prefix
"$B" --encode "$CHECKPOINT" 'aab' 'The capital of France is'
"$B" --encode-chat "$CHECKPOINT" 'aab' '你好'
"$B" --chat 2 "$CHECKPOINT" 'aab' '你好' 'aab'
```

每個文字參數獨立成一筆，保留空白與換行。參數透過作業系統傳入，不能含 NUL。請只用公開測例。前兩個模式只輸出含 BOS 的 ID，無需啟動 CUDA。最後一個模式每筆印出指定數目的生成 ID，筆間清除狀態。輸入加實際回饋位置上限 2048。若設置 `KESTREL_STEP_TRACE`，請指定新的暫存檔，格式與 `--logits` 相同。非零退出須丟棄輸出。

## 驗證方式

先依原流程核對七份來源摘要。官方參考只在隔離的測試用 Python 環境執行。使用既有 NumPy 參考獨立驗證生成。每個新增位置從 embedding 起算，沿用 `atol=rtol=2e-4`、全詞表第一名一致、所有結果有限及重置逐位相同。另將對話 A、B、A 的每一列和分開啟動的程序逐位比對，避免相同首詞掩蓋狀態污染。

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
"$ORACLE_PYTHON" -B tests/tekken.py "$B" "$CHECKPOINT"
python -B tests/text_chat.py "$B" "$CHECKPOINT"
python -B tests/text_fd.py "$B" "$CHECKPOINT"
python -B tests/text_cancel.py "$B" "$CHECKPOINT"
python -B tests/text_logits.py "$B" "$CHECKPOINT"
python -B tests/text_recovery.py "$B" "$CHECKPOINT"
```

## 2026-12-21 實測

RTX PRO 5000 72 GB、300 W、CUDA 13.2 Release、PCRE2 10.46。先在 PR #31 的執行檔上，用官方編碼固定輸入。四鎖收據 `basalt-rzwtykl7` 0/0。接著在 `84d4a8f` 直接輸入 UTF-8，核對 67 份建置輸入及七份官方來源摘要。兩者均保留原數值門檻。

| 檢查 | 結果 |
| --- | --- |
| 所有小寫三字母組合 | 17,576 筆、49,652 個 ID 與官方相同 |
| 27 個邊界與 512 個固定種子混合文字 | 純文字 12,030、單輪對話 19,576 個 ID 均相同 |
| 缺參數、非法 UTF-8、超長輸入或回饋、詞表截斷或等長破壞 | 7 個反例均退出 1，無輸出 |
| `--chat 2` 輸入 aab、你好、aab | 三筆均為 34 1073，重播共 53 位置與新程序逐位相同 |
| 新兩筆對話 18＋17 位置，加兩種純文字切法各 4 位置 | 43 個位置的完整前綴及重置通過。11,272,192 個 logits 最大絕對差 8.98348461e-7，第一名 43/43 |

對話的兩個生成 ID 只涵蓋開頭。17,576 筆與 539 筆兩種模式的測例只檢查分詞；表中的四條歷史才進入 SM120。重播和獨立執行不重複計入前綴位置數。不同正規表示式引擎的 Unicode 資料版本可能不一致，以上結果限於實測輸入。

原有 15＋38 位置、兩種切法 8 位置、對話 35 位置合計 96。完整 72 階段及重置通過，25,165,824 個 logits 最大絕對差 9.49317549e-7，第一名 96/96。另驗首個與第三個 ID 後取消重播 35 位置，兩種 EMFILE 復原各 21 位置，交替追蹤 8/8，SIGTERM 後重啟、八個截斷點與 20 種舊模式均通過。合成 FP8 極值測試仍有兩則 NumPy 乘法與轉型溢位警告，位元一致。Linux CTest 6/6，預設 CPU 建置 4/4。

四鎖收據 `basalt-cq5rdkil` 0/0，暫存已清除。執行檔 SHA-256 為 `604a2f0777ee091b359fe08a801605019e9ed5fac418022a8ebf7b96787fdc4b`，報告 SHA-256 為 `84dcecfb4b53a834383dc1b38db117ef2b43495b6d9bc5b3971ddaa888163314`。本次重啟時間沿用固定 ID 測法，未計入對話分詞。
