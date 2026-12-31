# Muse DFlash2 雙目錄中間層

本文件記錄 Muse 目標目錄加上官方 assistant 目錄的產品契約。它不改 Nano V1 聲明。

## 1. 產品路徑

產品載入兩份官方目錄：

- 目標：`meta-models/Muse-Glimmer-1.5-30B-NVFP4` revision `10be8b0abc62ea899ac715f7d9ad29517b203604`
- Assistant：`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` revision `29586efd3008f8df8f0c6fd573ec283e3cd85e43`

啟動使用顯式 `--assistant DIR`。轉換後的 `.kestrel` 若已裝入 assistant，載入該包時可省略 `--assistant`。不從目標目錄的 `dflash.*` 檔名偵測 drafter。產品路徑不讀 `.basalt`，不把 drafter 寫進目標 checkpoint，不在載入時呼叫 `convert.py`，也不重量子化 assistant。

Assistant 官方四檔：`config.json`、`hf_quant_config.json`、`model.safetensors`、`model.safetensors.index.json`。架構是 `DFlash2DraftModel` / `qwen3`，153 張量，前綴 `candidate_selector` / `fc` / `hidden_norm` / `layers` / `norm`。投影為 W4A16_NVFP4 group 16；selector、conv、norm 為 BF16。沒有 `dflash.*` 名稱，也沒有 `input_scale`。Drafter 沒有自己的 embedding／head，讀目標的。幾何為 5 層、hidden 6656、vocab 202048、block 16、taps 1/13/25/37/49。

已在持有官方副本的機器上重算並釘選：

| 檔案 | bytes | SHA-256 |
| --- | ---: | --- |
| `config.json` | 1473 | `f9fc7c8777e92da5c9802b34b0940f57500080cb78f413ac59a867b2c6e45b53` |
| `hf_quant_config.json` | 333 | `fcb7a7553b54ad019a26b22b97ec0adac44c7144d0504f1f1ff124e17acfb397` |
| `model.safetensors` | 1,870,223,840 | `afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe` |
| `model.safetensors.index.json` | 9831 | `0d7703c703be551e4c570f26189fc97e44ab3d14f13a5d4ec10f80feb0c37bc2` |

## 2. 中間層

第一次載入只在兩份身分都核過之後寫 `model.lock`、`model.kir`、`execution.kplan`。

- `model.lock` 記錄目標與 assistant 兩個來源。
- `model.kir` 記錄官方名稱、`source` 為 `target|assistant`、shard、dtype、shape、offset、size、format、`layout_path`。
- 官方 `fc.weight` 保持一顆 `[H][5H]` 張量；`layout.assistant.realize.fc` 記錄依 64-value groups 切成 `dflash.fc.0..4`。
- `load_order` 先目標 header 順序，再 assistant header 順序。
- `layout_id` 與 `content_id` 包含 assistant。
- Assistant 核過之後，kplan 可寫 `kernels.dflash = basalt.museglimmer.dflash2`、`defaults.dflash = true`、`defaults.spec = 16`。
- `hash.receipt` 覆蓋兩組檔案。

之後載入重核兩份身分。目標-only 計畫與目標+assistant 計畫是不同身分。既有目標-only 快取不得靜默升級。缺 assistant、錯 assistant、未知格式、錯 taps、錯張量數，都在 GPU 前失敗，且不寫出可通過的計畫。

KIR 保持官方名稱。載入配方映射到既有引擎名，與目前文字／視覺映射到 `blk.*` / `v.*` 同一層：

- `layers.L.self_attn.q_proj` 等 → `dflash.blk.L.*`，NVFP4_PLANES 打包與目前 Muse 原生載入相同
- `fc` 切成 `dflash.fc.0` .. `dflash.fc.4`
- selector／conv／norm 保持 BF16 bytes；二維 BF16 矩陣以引擎 GGUF 順序存放（shape 反轉）

然後重用既有 `load_drafter()`、`drafter.cpp` 與 DFlash2 kernels。

## 3. `--spec`

Muse `--spec` 接受整數 0..16。

| 值 | 行為 |
| --- | --- |
| 省略，且 assistant 已核過 | 16 |
| 省略，且沒有 assistant | 0 |
| 0 或 1 | 關閉草稿 |
| 2..16 | 起草，verify window 等於該值 |
| 負數、非整數、大於 16 | 失敗 |
| `>= 2` 且沒有已核 assistant | 失敗 |

不採用 Basalt 的 warn-and-disable。目標-only Muse 在沒有 `--assistant`、也沒有 `--spec >= 2` 時仍可載入。Nano MTP 維持自己的 0..4 範圍。

## 4. 支援聲明

Mac CPU：`ctest --test-dir build/cpu` 含 `muse-nvfp4`、`muse-native`、`muse-http`、`muse-dflash`、`text-service`。覆蓋 153 張量索引、官方 5-tap `fc` realize 成 `dflash.fc.0..4`、雙來源第一次／之後載入、缺／錯 assistant、未知格式、tap 不符、目標目錄 stray `dflash.*`、`.basalt`、計畫記錄 drafter 但目錄消失、HTTP／launcher 在雙目錄省略 `--spec` 時預設 16、HTTP 在載入進度洗掉診斷尾之後仍露出引擎 `drafter-load:` 行、缺 drafter-load 證據時不得報 `spec=16 dflash=assistant`、目標-only Muse 回歸、Nano spec 回歸。

RTX5000、Basalt pin `v0.11.0` / `14a54d72362ff3c92d15acc19fd3054cf20bc3b6`，維護鎖窗口內：

- 缺 assistant、錯 assistant（僅 config）、改過的 `model.kir`：非零退出，GPU 維持 17 MiB。
- 雙來源第一次 `--check` 15.658 s，寫出 lock／kir／kplan／hash.receipt；assistant 153 張量；kplan `kernels.dflash = basalt.museglimmer.dflash2`、`defaults.dflash = true`、`defaults.spec = 16`。`layout_id` `574cc661f1aa34bde88e0c314fe11a44163d2ea38efde275776c9435e1f94202`，`content_id` `33db6578fdde3a9256bef0db210062d4614dc8796422fde51c72f1626811ba30`。
- 之後 `--check` 0.066 s，重用雜湊收據。
- 目標-only `--check` 在獨立空快取通過；目標-only `layout_id` `4bfdb1261ae4fea9590334142e5fd253b5d18129926d9a3fca0476ac77d534d1`，與雙來源不同。官方目標目錄上既有的目標-only 計畫未被改寫。
- greedy、提示 1 個 token、`--max-new 16 --temperature 0`：目標-only spec 0、雙來源 spec 0、雙來源 spec 16、未改 Basalt 0.11.0 pack `--drafter` spec 0 與 spec 16，五路 16 個 ID 相同：`24 372 1045 262 220 1226 1606 5051 19218 26 372 847 1806 6279 262 5693`。
- 產品 spec 16 accept：`windows 6 of 2.50 tokens: 9 of 90 drafts accepted; draft 2.40 ms, verify 14.35 ms per window`。Pack spec 16 accept：`9 of 90`，draft 2.94 ms，verify 14.40 ms。
- 對照用 pack 由未改 Basalt 0.11.0 `convert.py --drafter` 產生，只作比較，不是產品載入格式。
- 複核窗口再次確認缺／錯 assistant 與改過的 `model.kir` 非零退出，GPU 維持 17 MiB；之後 `--check` 0.064 s。
- HTTP serve：省略 `--spec` 且 assistant 已核過時 ready 行列出 `spec=16`；`--spec 0` 列出 `spec=0`；`--spec 2` 且沒有 assistant 在載入前失敗。已核 assistant 且 `spec >= 2` 時，ready 之後必須印出引擎 `drafter-load:` 行；引擎 READY 但沒有這項證據則拒絕啟動，不得只報 `spec=16 dflash=assistant`。同一則 `Hi`、temperature 0、max_tokens 128 的 greedy 回覆在 spec 16 與 spec 0 相同。Muse 先寫 reasoning，128 token 內 `content` 仍可為空。
- HTTP spec 16 占用 18094 MiB，spec 0 占用 15990 MiB，差額 2104 MiB，對應已載入的 drafter。
- 產品雙來源 `--spec 8` greedy 16 個 ID 與 spec 0 相同；accept `windows 7 of 2.14 tokens: 8 of 49 drafts accepted`。
- `--vision` 加省略 `--spec`（即 16）的 HTTP 圖像請求通過，reasoning 判定 1×1 紅圖為紅；其後文字請求仍可用。
- 同一 HTTP spec 16 行程上第二輪 `Continue.` 通過。
- 雙來源 dense image 的 125 顆 `dflash.*` 實現張量、1,870,207,648 bytes，與對照 pack 逐位元組相同。對照 pack 仍不是產品載入格式。

上述窗口內，雙目錄 Muse DFlash2 的載入身分閘、spec 0／8／16 greedy 正確性、HTTP serve、vision 加 draft、多輪與 realize-vs-pack 位元組對照已有收據。Nano V1 聲明不變。
