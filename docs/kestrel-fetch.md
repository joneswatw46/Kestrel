# kestrel-fetch：下載權重並核對官方參數

`tools/kestrel-fetch` 從 Hugging Face 下載一個模型倉庫，邊下載邊核對雜湊，並寫出 `kestrel-source.json`。若下載的不是官方權重，它會沿模型卡的 `base_model` 往上找官方倉庫，只取參數與執行所需的小檔，預設不下載上游權重。

雲端測試用假的 HF 回應，不連網。本工具只用 Python 標準庫。倉庫沒有把 `huggingface_hub` 列為依賴，因此不加新套件。

目標目錄一律由參數指定。不要把機器路徑寫進倉庫。

## 用法

```sh
python3 -B tools/kestrel-fetch download --repo ORG/NAME --dir DIR
python3 -B tools/kestrel-fetch download --repo ORG/NAME --dir DIR --revision REV
python3 -B tools/kestrel-fetch verify --dir DIR
```

- `--repo`：Hugging Face 倉庫 id，格式 `ORG/NAME`
- `--revision`：分支、標籤或提交；省略則用倉庫預設分支。工具會解析並釘住完整 commit sha
- `--dir`：本機目標目錄
- `--with-upstream-weights`：額外下載官方上游權重。預設只取上游的 `generation_config.json`、README 與缺少的小檔
- `--endpoint`：覆寫 `HF_ENDPOINT`

閘道倉庫從環境變數 `HF_TOKEN`（或 `HUGGING_FACE_HUB_TOKEN`）讀 token。日誌與錯誤訊息不會印出 token。

下載可續傳。未完成的內容寫在 `*.kestrel-partial`，核對通過後才原子改名成最終檔。雜湊或大小不符會立刻失敗，不留下半成品最終檔。

`verify` 離線重讀目錄裡的 `kestrel-source.json`，核對已記錄檔案、補齊檔與若有建立的 `generation_config.json`。

## 核對規則

- LFS 檔：內容 SHA-256 必須等於 HF 回報的 LFS oid，大小必須相符
- 非 LFS 檔：內容必須符合 git blob id；若回應帶 ETag，也一併核對
- 完成後 sidecar 記下每個檔的路徑、大小與 SHA-256

## 官方參數

工具讀倉庫自己的 `generation_config.json`，取出實際存在的欄位：`temperature`、`top_p`、`top_k`、`min_p`、重複／存在／頻率懲罰、`eos`／`bos`／`pad` id、`max_new_tokens`。沒寫的欄位不補。

若 README 寫了建議取樣（含 thinking / non-thinking 預設），工具盡力抽出，標成 `source: readme` 並附上原文摘句。不會發明數值。

非官方權重（微調、去審查／abliterated、EXL3／GGUF 等量化、合併）會沿 `base_model` 與 `base_model_relation` 遞迴走到原始發布者，或走到沒有衍生關係的官方倉庫。官方發布者自己的 checkpoint 即使模型卡寫了 `base_model`，只要沒有量化、微調、合併這類關係，仍算官方，取樣參數以該倉庫為準。官方發布者自己的 NVFP4 倉庫，例如名稱含 NVFP4 但沒有 `base_model` 的 checkpoint，仍算官方。社群量化若模型卡寫了 `base_model`，仍會往上找官方參數。sidecar 記錄完整鏈：repo、commit sha、relation。Hub 若把改名或轉移後的倉庫解析成另一個 id，往上找時以解析後的 id 為準。鏈走不通時，`upstream.resolved` 為 false，並寫明原因，例如 `missing base_model`。真有祖先環時也一樣，即使另一個父倉庫已走到官方倉庫。

若下載倉庫自己的 `generation_config.json` 與上游不同，兩份都保留，並在 `sampling.generation_config_differs` 標出差異。已存在的檔不會被覆寫。

## 缺檔時補齊

下載後若模型目錄沒有 `generation_config.json`，工具依序從上游官方 `generation_config.json`、官方 README、本倉庫 README 收集**實際找到**的值，寫出新的 `generation_config.json`。每個值在 sidecar 裡記錄來源 repo、檔名與 commit sha。找不到任何值就不寫空檔。

同一時間，若本機缺少執行所需的小檔（tokenizer、chat template、`config.json`、視覺 preprocessor／processor 設定等），且這些檔不是權重，就只從選定的官方上游複製並核對，不從其他合併父倉庫補檔。補齊紀錄在 `supplements`。再次下載同一目錄時，先前建立的 `generation_config.json` 與補齊檔仍記在 sidecar 裡，`verify` 會繼續核對。

目標是：這支工具加上後續第一次 `.kestrel` 轉換之後，推論不再需要回頭讀原始權重目錄以外的來源。`.kestrel` 打包器應跟隨 `sampling.packer_preference`：只有該欄為 `official_upstream` 時才採用 `sampling.official`。非官方終點倉庫的參數不會寫進缺失的 `generation_config.json`，也不會當成補齊來源。

## `kestrel-source.json` schema v1

檔名固定為模型目錄下的 `kestrel-source.json`。`schema` 為 `kestrel-source`，`schema_version` 為 `1`。之後若不相容再升版本。

主要欄位：

| 欄位 | 意義 |
| --- | --- |
| `repo` / `commit` / `requested_revision` | 下載的倉庫與釘住的 sha |
| `official` / `classification` | 是否官方，以及判定理由 |
| `files` | 該倉庫下載檔的路徑、大小、sha256、LFS／git 身分、核對結果 |
| `verification` | 下載或離線核對結果 |
| `upstream.chain` | 上游鏈，每跳含 repo、commit、relation |
| `upstream.resolved` / `reason` | 鏈是否走完；失敗原因 |
| `sampling.downloaded` | 下載倉庫的參數與 README 摘錄 |
| `sampling.official` | 官方上游參數與 README 摘錄 |
| `sampling.packer_preference` | 打包器應優先採用的來源。非官方且找到的上游倉庫本身判定為官方時為 `official_upstream`，即使 `upstream.resolved` 為 false。非官方終點倉庫不會當成官方取樣來源 |
| `sampling.temperature` 等平坦欄位 | 打包器直接讀的取樣值，來自 `packer_preference` 指向的那一份，只含實際找到的鍵 |
| `sampling.generation_config_differs` / `differences` | 本倉庫與上游 generation_config 是否不同 |
| `sampling.created_generation_config` | 若新建了參數檔，記下每個值的來源 |
| `supplements` | 從上游補來的小檔及其 repo／commit／sha256 |

官方上游的 `generation_config.json` 原文另存在 `upstream/generation_config.json`。

## 測試

```sh
python3 -B tests/test_kestrel_fetch.py
```

`ctest -L tp1` 會跑同一組測試。測試涵蓋雜湊不符、續傳、quantized → finetune → official 鏈、缺少 `base_model`、generation_config 差異、README 抽取，以及沒有參數檔時從上游建立。
