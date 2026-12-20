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
