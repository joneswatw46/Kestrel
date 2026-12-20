# T-37 · CPU 原生直讀、索引快取與 MXFP4 尺度預排

**建議將 B 帶進完整來源驗證，保留 A 作為預設與參考。** 在第 12 層的三組固定樣本中，B 命中可略過全部 JSON 解析及位置表建置。C 省下的尺度重排只約 0.04 ms，增加的快取讀取和校驗成本抵銷了收益。現階段不投入整模尺度副本或完整 expert pack。

## 1. 比較條件

2026-12-20，Apple M4 arm64、macOS 27.2.1、APFS 本機 SSD、16 KiB 頁面、AppleClang 21、CMake 3.31.6、simdjson 4.2.4、OpenSSL 4.1.0、Python 3.14、Release。同一執行檔、單程序單執行緒載入，每次重新啟動。沿用 [M1 固定來源與授權範圍](native-loader.md)，只在本機暫時評估。見[原始 138 筆紀錄](results/t37-m4.csv)。

- 從 mistralai/NemoChonk-Nano-95B-A7B-Preview 的 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 取得 params、index、全部四份 header 及四段實際資料。以 SHA-256 比對後建立私有稀疏檔。來源 metadata 為 11,904,209 bytes、60,861 筆。原始 payload 僅取 6,684,672 bytes，沒有讀取未填入的區域。
- 三路均選 layers.12.experts.0 的 w1 與 w2，以及 layers.12.attention.indexer.wq_b。各 expert 原始權重 1,572,864 bytes，尺度各 98,304 bytes。投影保留 3,145,728 bytes BF16 與 196,608 bytes F32。
- A 每次走 M1 解析與校驗，依選讀計畫取原檔。B 首次同 A，再持久化三組張量的讀取位置與形狀。C 額外保存兩份排好的尺度。A、B 在讀取後即時重排，C 命中後直接讀預排尺度。三路的 packed 權重與 BF16、F32 均來自原檔。
- 依 [Mistral 16916ca 的來源排列](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py#L58-L158)自行實作單一 expert 的實體順序 [N/128, G/4, 32, 4, 4]，G=K/32，僅接受對齊矩陣。w1 的 [4096,24] 和 w2 的 [768,128] 在 row 33、group 5 都對應位置 533。M1 的 17-byte 交錯保持獨立。

## 2. 首次使用、冷暖與重建

主指標 spawn_ready_ms 從 Python 呼叫 Popen 前到收到 C++ 載入完成訊號，包含程序建立、必要校驗、選讀、重排及需要時的快取發布。輸出雜湊計算及 Python 對照在訊號之後。下表單位 ms，各欄獨立取中位數，暖讀 p95 取排序第 29 筆。

| 方案 | 首次無產物，冷頁 6 次 | 冷頁 6 次 | 暖頁 30 次 | 暖頁 p95 | 損毀重建，冷頁 6 次 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 原生 | 91.33 | 90.77 | 81.17 | 86.69 | 無產物 |
| B 索引 | 92.99 | 8.84 | 5.89 | 6.47 | 92.76 |
| C 索引加尺度 | 93.14 | 9.53 | 5.92 | 6.61 | 91.80 |

六輪依序走 A/B/C 各種排列，每輪用新快取目錄，先無產物、再既有產物、再破壞雜湊重建，最後五次暖頁輪替順序。每次只對本輪私有檔案的指定區段操作。冷頁在 macOS 以唯讀 shared mapping 與 msync 失效，暖頁預讀。每次用 mincore 核對全部範圍，冷頁須 0 駐留、暖頁須全駐留才接受。這只代表指定檔案頁面的狀態，沒有重置 SSD、系統其他檔案或可執行檔快取。首輪試跑發現可寫映射會改動 ctime，導致 B 冷讀重建，已改用唯讀映射並逐次驗 hit。Linux 的 fadvise 路徑尚未實測。

B 首次相對 A 多約 1.67 ms，後續冷頁每次少 81.93 ms，暖頁少 75.28 ms。依中位數推算，這組選讀重啟一次即可回本，首次差異小於觀測波動。C 冷頁只有 1/6 次快於同輪 B，暖頁 17/30 次快於 B，未顯示穩定優勢。不能從局部結果推算整模或首答時間。

## 3. 資源與正確性

| 方案 | 產物 bytes | 既有產物時每次邏輯讀取 bytes | 暖頁索引 ms | 暖頁讀取 ms | 暖頁尺度重排 ms | 暖頁尖峰 RSS 中位 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 18,588,881 | 75.604 | 1.464 | 0.044 | 73.44 |
| B | 504 | 6,685,176 | 0.637 | 1.423 | 0.043 | 10.31 |
| C | 197,112 | 6,685,176 | 0.754 | 1.351 | 0 | 10.41 |

- 邏輯讀取為 metadata_bytes、source_payload 和 cache_read 之和，未計檔案系統預讀與實體 I/O。C 跳過來源的 196,608 bytes MXFP4 尺度，從快取讀取等量資料。索引時間含來源身分與快取校驗。ready_ms 為 C++ 內部整段，含結束前再次核對來源身分。各段中位數不直接相加。
- 首建發布中位數 B 0.180 ms、C 0.342 ms，含寫入、fsync 與 rename。重建時新舊兩份邏輯大小暫時共存，單一寫入者分別需 1,008 和 394,224 bytes，不含檔案系統配置。合成完整模型尺度容量的估算為 29,696 × 98,304 bytes，約 2.719 GiB，未建立該產物。
- RSS 取子程序在完成載入時的 getrusage 高水位，含解析暫存與動態庫，不含 Python 驅動程式。首次三組尖峰中位數約 73.44–73.45 MiB。此處沒有 CUDA、VRAM、KV 或多路併發數據。
- 每次獨立比對全部選取權重與尺度的 SHA-256。Python 依 tile、lane、stripe 產生參考排列並逐位置檢查雙射，對 C 檔案的尺度逆排後逐 byte 比對。保證本次輸入的儲存位元與對應關係，尚未驗證數值解碼、GPU kernel 或固定 token 輸出。

## 4. 重播

選用工具需要 POSIX、OpenSSL Crypto 及 M1 建置環境。測試重播另需支援稀疏檔案、頁面控制與 mincore 的檔案系統，首次抓取需 curl。省略 --fetch 可重用本機已驗證的片段。CSV 輸出路徑須尚未存在。

```sh
cmake -S . -B build/release -DKESTREL_LOAD_BENCH=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j 3
ctest --test-dir build/release --output-on-failure
python3 tests/load_compare.py build/release/kestrel-load build/sample build/trials.csv --fetch
```

kestrel-load ROOT CACHE_DIR A|B|C REV NAME... 僅用於受信任、外部已核對且讀取期間固定的本機快照，搭配專用、已存在的私有快取目錄。單一計畫檔上限 64 MiB，所選矩陣須可同時放入主記憶體。B.kplan 和 C.kplan 各保存最後一個選取計畫。C 含模型資料，限留本機。

快取綁定 REV、絕對目錄、模式、名稱順序、單 rank 格式與排列版本，以及設定、索引與 shard 的裝置、inode、長度、mtime 和 ctime。命中時不重算整個來源檔雜湊。快取 SHA-256 檢查意外損壞，不能驗證來源真偽。鍵或內容不符會從原檔重建，來源無效則報錯。以獨立暫存檔寫完後原子更名。CTest 涵蓋跨 shard、版本及順序變更、保留 mtime 的同長度改寫、缺檔、截斷、損毀、殘留暫存與並行發布。

預設建置維持 M1。下一步在具足夠空間的主機分開量測完整權重、裝置傳輸、圖初始化與首次有效實答，再決定是否啟用快取。
