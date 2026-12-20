# M1 · NemoChonk CPU 原生載入驗證

## 1. 來源與範圍

以 [Mistral Nano 95B Preview 固定版本](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07) 為基準。模型適用該版 [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/LICENSE.md)。本實驗僅作內部評估。部署、散布或商用前另核對適用條件。程式庫不含權重、tokenizer 或第三方 pack。

測試直接從此 revision 取得 params、index、四份 header 與第一個 shard 的三段 payload。先前本機 734979ee 的 params 和四份 header 逐位元相同，沒有據此推論其他檔案相同。Basalt pack、GGUF 與第三方量化版不在本次驗證範圍。

## 2. 重播與使用

先依 README 建置。離線 CTest 用兩個合成 shard 交叉存放權重和尺度，包含特殊 BF16 位元、不同列的尺度、未縮放投影，以及 22 個破損輸入。缺檔、少列整個 shard、重名、越界、重疊、長度溢位、未知 dtype、錯誤設定及缺少或不相容尺度都須非零退出。Release 與 Debug 加 AddressSanitizer／UndefinedBehaviorSanitizer 各通過兩套測試。

如需真實片段，使用支援稀疏檔案的本機檔案系統和 curl。下列第一條命令只下載缺少的固定片段，第二條可離線重跑。快取含模型資料，請留在本機。程式逐段比對 SHA-256，測試期間在暫存目錄建立四個等長稀疏檔，邏輯大小約 63 GB，僅寫入 header 與選定範圍。未提供的區域不可用於推論。

```sh
python3 tests/official.py build/release/kestrel-inspect build/sample --fetch
python3 tests/official.py build/release/kestrel-inspect build/sample
```

已有完整來源時，將 CHECKPOINT 指向靜態、可信任且含 params.json、consolidated.safetensors.index.json 和所有 consolidated shards 的目錄。CLI 不驗證全檔雜湊或來源身分，讀取期間不得更換檔案。指定單一張量時，請預留該張量、尺度與往返暫存所需主機記憶體。

```sh
build/release/kestrel-inspect "$CHECKPOINT" list
build/release/kestrel-inspect "$CHECKPOINT" check layers.12.experts.0.w1.weight
build/release/kestrel-inspect "$CHECKPOINT" check layers.12.attention.indexer.wq_b.weight
```

- list 每列依序為名稱、shard、dtype、儲存 shape、檔案絕對 byte offset、byte 數與對應尺度名稱，以 tab 分隔。檢查編號、總長、連續區段及索引雙向覆蓋，無需讀取 payload。
- raw NAME 輸出單一張量的二進位內容。blocks NAME 僅接受 MXFP4 權重，逐列將每組 16 個 U8 原始 bytes 與其後 1 個 UE8M0 組成 17 bytes，保留 nibble 順序。兩種模式均將模型資料送至標準輸出，限本機管線使用。
- check NAME 讀取指定張量及對應尺度，只輸出統計。MXFP4 會逆重排並比較兩組位元。BF16 投影依層型與角色配對每 32 值的 F32 qscale_weight，原樣讀取。roundtrip=n/a 表示未做重排。此處不計算 FP8、不重新量化，亦不驗證模型數學。

## 3. 實測收據

2026-12-20，Apple M4 arm64、macOS 27.2.1、本機檔案系統、AppleClang 21、CMake 3.31.6、simdjson 4.2.4、Python 3.14、Release。Python 獨立比對四份 header 與索引全部 60,861 筆、合計 63,283,851,710 payload bytes 的位置及尺度欄位。實際逐 byte 比對 5,013,504 bytes，包含下列兩組各自的權重與尺度。另以 Python 獨立比對全部 17 個交錯位置，確認樣本中 UE8M0 無 255、F32 尺度均為正的二次方冪。

先執行列表、原始讀取和交錯比對，接著每組各啟動五個新程序。下表是各階段中位數，單位 ms。OS 檔案快取已預讀，未清除或鎖定。steady_clock 從 CLI 內建立索引前開始，讀取含開檔與 buffer 分配，逆排含位元比較。各次原始數值由重播命令輸出。

| 第 12 層選樣 | 權重 + 尺度 bytes | 建索引 | 讀取 | 交錯 | 逆排及比對 |
| --- | ---: | ---: | ---: | ---: | ---: |
| experts.0.w1 | 1,572,864 + 98,304 | 72.257 | 0.417 | 0.103 | 0.165 |
| attention.indexer.wq_b | 3,145,728 + 196,608 | 70.741 | 0.680 | 不適用 | 不適用 |

只測本機片段。尚無完整讀取、實體磁碟冷啟動、H2D、GPU、KV、首次生成或整機容量數據。據此無法決定是否建索引快取或離線 pack。下一輪依[驗證計畫](validation-plan.md)在完整來源量測。
