# 已驗權重配方與支援邊界

## 1. 目前能重現什麼

| 權重及平台 | 等級 | 有證據的範圍 |
| --- | --- | --- |
| [Mistral NemoChonk Nano 95B A7B Preview 固定版](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)，單張 RTX PRO 5000 72GB，SM120 TP1 | 部分驗證 | 原生全載、全量回讀、三個矩陣解碼已實測。另一提交驗過普通首答。新管理工具仍待同版實機驗收。 |
| 衍生重打包、其他 revision、非對稱 Gate/Up 位寬、DeepSeek EXL3、SM121、TP2 | 本配方不支援 | 不推測量化方式、不套用融合 kernel、不改寫原檔。 |
| Muse Glimmer 1.5 NVFP4 目標目錄加官方 assistant 目錄，顯式 `--assistant` | 雙目錄 DFlash2 | 中間層記錄兩份身分；realize 把官方 5-tap `fc` 切成 `dflash.fc.0..4`。Muse `--spec` 0..16。目標-only 仍可載入。細節與收據見 [muse-dflash.md](docs/muse-dflash.md)。不改上一列 Nano 聲明。 |

此處「已驗證」限同版通過完整適用範圍的組合，目前沒有這一級。「部分驗證」只承認列出的實驗。「相容待驗」只代表辨識成功，不能當成數值或生成通過。新配方需附來源、SHA、執行條件、命令、版本、原始結果與未驗邊界。權重和私有快取依[上游授權](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/LICENSE.md)另行取得和保管，倉庫不含模型副本。

## 2. 重播已通過的原生全載實驗

使用 Kestrel `80623e24ccb9d36b94bff6506b8b51e9f6027772` 所附的 [SM120 實驗](docs/sm120.md)與[原始 CSV](docs/results/t37-sm120.csv)。來源為 `mistralai/NemoChonk-Nano-95B-A7B-Preview` 的 `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`。準備獨立完整目錄，四片 safetensors、索引、params.json 和 tekken.json 全部符合[七檔 SHA-256](tests/sm120.sha256)。勿用稀疏樣本、衍生包或指向其他快照的連結。

Linux x86_64、RTX PRO 5000 72GB、PCIe 5.0 ×16、300 W、NVMe ext4、121 GiB RAM、driver 595.71.05、CUDA 13.2.86、GCC 15.2、CMake 3.31.10、simdjson 4.2.4、OpenSSL 3.5.5。由持有排他鎖的實機管理員在隔離環境操作，保留至少 3 GiB 快取空間。從上述提交的獨立工作樹執行，先設定 CHECKPOINT 為快照絕對路徑，兩個輸出路徑必須尚未存在。

```sh
set -eu
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DKESTREL_SM120=ON -DKESTREL_LOAD_BENCH=ON
cmake --build build/gpu -j 6
ctest --test-dir build/gpu --output-on-failure
cuobjdump --list-elf build/gpu/kestrel-sm120
manifest="$PWD/tests/sm120.sha256"
(cd "$CHECKPOINT" && sha256sum -c "$manifest")
python3 -B tests/sm120_compare.py build/gpu/kestrel-sm120 "$CHECKPOINT" build/cache-new build/run.csv
```

九次均傳送並逐位回讀 60,861 個張量，共 63,283,851,710 bytes／次。第 12 層專家 0 的 w1、w2 和 MTP 第 0 層專家 511 的 w2 合計 9,437,184 個 FP32 解碼值與獨立 CPU 參考逐位一致。此實驗只核對 tokenizer 檔案身分。CSV SHA-256 為 `f7d70b56dd25ca1a6aea34ab492968743802d85d91acbe96761b24042f7fb5c4`。

| 模式 | 首次冷頁含建置 | 已建冷頁 | 已建暖頁 | 產物 bytes |
| --- | ---: | ---: | ---: | ---: |
| A 原生 | 30.402 s | 30.364 s | 6.043 s | 0 |
| B 索引 | 30.284 s | 30.253 s | 5.966 s | 5,856,451 |
| C 索引與預排尺度 | 32.342 s | 31.391 s | 6.407 s | 2,925,106,883 |

時間取 `spawn_ms`，從啟動程序到所有權重同步上卡，尚未回讀或生成。每格一次，冷頁駐留 0，暖頁全駐留。七檔 SHA 預先驗畢，費時未記錄。B 的首次、冷命中及暖命中索引分別 102.29、28.64、14.62 ms。C 首次發布約 2.094 s，暖頁快取讀取及校驗約 1.262 s。沒有穩定加速證據，沿用 A 預設。另版 `3a2532df72914690d6666a61061c0297ac074be9` [普通解碼三對首答](docs/sm120.md#同程序原生全載與生成)從新程序至首個完整 ID 的冷暖中位數為 32.035、6.161 s。不可跨版本相減估算生成成本。

現有 TensorFold 雙 Spark、DeepSeek EXL3 的生成或 prompt cache 數據無法作此比較。要評估快慢，須兩者能讀同一份權重，在同硬體、功率、儲存、精度與 TP 條件下，配對重跑至少三輪首次、冷頁與暖頁。記錄頁駐留、掃描、雜湊、建置、命中、同步上卡、完整服務 ready 和固定輸入首答各自的起訖。尚無配對資料。

用 `python3 -B tools/weight_benchmark.py docs/results/t37-sm120.csv` 重播九筆歷史資料。也可將路徑換成上述 `build/run.csv`。工具核對欄位、三種模式各三個階段、頁面駐留、命中及傳輸與回讀量。成功時依模式和階段輸出 JSON，分列 `spawn_ms` 和 `ready_ms`，並保留索引、快取、發布時間和寫入位元組。兩項時間分別從啟動程序及載入器內部起算，都只量到同步上卡。資料驗證失敗時退出非零且不輸出報告。

## 3. 新的準備與預載工具

TASK-032 對應 AC-040、AC-041。請在**含本工具的提交**重新建置上節的 GPU 目標與 kestrel-inspect，使用新的專用私有目錄。前兩步只需 POSIX、Python 3.9+ 及主機版 kestrel-inspect。後兩步由同一實機入口完成，須有 nvidia-smi 且只見單張 SM120。

```sh
set -eu
cache="$PWD/build/nano-private"
python3 -B tools/weights.py scan "$CHECKPOINT" --build build/gpu
python3 -B tools/weights.py prepare "$CHECKPOINT" --build build/gpu --cache "$cache"
python3 -B tools/weights.py verify "$CHECKPOINT" --build build/gpu --cache "$cache"
python3 -B tools/weights.py verify "$CHECKPOINT" --build build/gpu --cache "$cache" --reuse
```

1. `scan` 經 Checkpoint 檢查設定、索引、尺寸、範圍、分片與尺度配對。輸出僅為 metadata-only，不寫快取。
2. `prepare` 全量比對七檔 SHA，掃描全部張量，檢查所有 UE8M0 和 FP32 投影尺度。每種專家形狀取一個矩陣，核對原生 blocks 的所有位元，抽首、中、尾群組以獨立公式與查表交叉解碼。分列 hash_ms、scan_ms、numeric_ms、publish_ms。此步未做所有浮點元素的有限值檢查。
3. `model.lock` 綁定快照實際位置、device、inode、大小、mtime/ctime、內容、工具與掃描器版本。`model.kir` 按張量記錄 shard、絕對檔案偏移、位元組數、形狀、儲存型別、量化與尺度關係。MXFP4 每 32 值為 16 bytes，低半位先行，配一個 UE8M0。BF16 投影與其 FP32 qscale 分開保留。
4. `execution.kplan` 綁定前兩項與 SM120、rank 0、TP1、kernel 及模式。prepare 和 verify 可同時指定相同的 `--mode B` 或 `--mode C`。載入由既有 kestrel-sm120 執行，值原生直讀，僅重排 MX 尺度到 CuTe 128×4。B 重用索引，C 額外快取重排尺度。底層已驗的索引或分頁損壞復原仍由載入器處理。
5. `verify` 再驗來源及計畫，預載並通過全量回讀和三矩陣數值對照後才寫入 `validation.json`，綁定執行檔摘要、GPU UUID、驅動與計畫。ready.ready_ms 是載入器內部同步上卡時間。preload_and_check_ms 包含子程序與回讀，elapsed_ms 還含前置校驗。深掃會改變頁駐留，不能拿這個時間當冷啟動。驗完退出，無常駐服務或自動放行生成。
6. `--reuse` 只核對前次預載收據，沒有新上卡。預設仍重算內容，只有受控不可變快照才可在 verify 加 `--immutable` 略過全檔雜湊。使用可信本機檔案系統及專用 0700 目錄，禁止執行中修改來源或工具。檔案描述元保留至操作結束，子程序按原路徑讀取，前後核對身分。這種核對無法防禦同權限惡意竄改。搬移、換檔、失配或損壞時停止使用舊計畫，核實來源後重做 prepare 和 verify。僅執行檔或 GPU 改變時重做 verify。未知布局直接拒載。

離線回歸使用 `ctest --test-dir build/gpu -R '^weight-plan$' --output-on-failure`。微型合成樣本、模擬裝置回應和九筆歷史資料重播不能替代本提交在完整快照上的實機結果。

## 4. Nano 常駐配置前的容量試算

TASK-032／AC-043 的首批入口限 Linux、單張 SM120、原生 A 及正式 Nano。由 T-48 在同版隔離建置、獨立新目錄完成上節 prepare 後，於模型未上卡時執行。工具與 inspector 摘要均有變更，舊計畫須重建。下例只計已知成本，額外尖峰先填 0，正式對照須另填同時存活的額外位元組。

```sh
python3 -B tools/weights.py budget "$CHECKPOINT" --build build/gpu --cache "$cache" \
  --context 262144 --slots 6 --extra-bytes 0 --reserve-bytes 268435456
```

重新校驗七檔、KIR、現有載入計畫、裝置及驅動。以原生對齊配置和 MXFP4 磚塊限制篩選，逐槽計入含輸出的位置、FP8 頁、頁表、Delta、單列暫存、選列和長序列分數。輸出的 pages、tables、delta 均為所有槽合計，已含於每槽 per_slot 乘上路數的結果。權重、預留和 extra 各加一次。extra 應含分塊、索引投影、復原、Vision、LoRA、Graph、草稿等尚未計入的增量，已駐留權重不得重扣。

主機只檢查 4 MiB 讀取緩衝。nvidia-smi 的空閒 MiB 是啟動前讀值。scope 固定為 preload-estimate-only，不上卡、不寫 validation.json、不認列服務容量。容量不足應拒絕，餘額足夠仍須在實際配置前後重查 CUDA 可用量，核對預留、實占、尖峰與實際 Kernel，再依 [V1 聯合最佳化](docs/validation-plan.md#v1-聯合最佳化) 實填驗收。完整校驗會改變頁面駐留，冷載對照須重建同等條件。
