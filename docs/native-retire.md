# Native 執行層移出預設建置

本附錄只寫改法。現在的 `CMakeLists.txt` 還沒改。Phase 0 改骨架時按這裡做。不刪歷史文件，也不刪 `bench/`、`native_*.cuh`。

## 1. 現況

預設建置已經不編 Native CUDA。`KESTREL_SM120` 預設 `OFF`。打開後才會出現：

- `kestrel-fp8`
- `kestrel-prefix`（`bench/prefix.cu`）
- `kestrel-sm120`（`bench/full.cpp`、`bench/decode.cu`）
- SM120／KV／Vision 的 GPU 測試

`kestrel-sm120` 目前只負責載入核對，不是 V1 執行核心。`tools/weights.py` 仍把計畫寫成 `kestrel-sm120/E2M1-UE8M0`，載入核對也還找 `kestrel-sm120`。

預設仍會建的 CPU 目標：

- `kestrel`：`checkpoint`、`layout`、圖檔布局
- `kestrel-inspect`

這些留下，接到新核心。

## 2. Phase 0 改法

1. 新增預設 `ON` 的說明：預設建置不含 Native CUDA。
2. 把 `KESTREL_SM120` 改名或加別名 `KESTREL_NATIVE`，預設仍 `OFF`。歷史對照要重跑舊 Native 時才打開。
3. 預設目標改成之後的 `kestrel` 執行檔。在核心尚未接入前，預設仍只建 CPU 載入庫與 inspect。
4. `weights.py` 的 kernel 名先改成待綁定，不再寫死 `kestrel-sm120/E2M1-UE8M0`。真正 kernel 名等新核心路徑出現再填。
5. 舊 Native 測試標成 `native-history`，預設 `ctest` 不跑。
6. 文件與收據繼續指向舊路徑，不當 V1 通過條件。

## 3. 不做的事

- 不刪 `bench/prefix.cu`、`native_*.cuh`、舊 CSV。
- 不把 Native 短測速度當成 V1 基線。
- 不在 Phase 0 打開 GPU 推論。
