# Kestrel Inference Engine

[現行開發計畫](docs/dev-plan.md) · [V1 架構](docs/v1-architecture.md) · [中間層](docs/intermediate-layer.md) · [`.kestrel` 格式](docs/kestrel-format.md) · [V1 支援聲明](docs/v1-support.md) · [AI Lab 編制](docs/lab-staff.md) · [Basalt 0.12.0 移植與驗證](docs/basalt-012.md) · [Phase 0 流水線](docs/phase0-pipeline.md) · [權重下載與官方參數](docs/kestrel-fetch.md) · [Native dump 檔名](docs/native-dump.md) · [Muse DFlash2](docs/muse-dflash.md) · [RTX5000 環境與連線](docs/rtx5000-access.md) · [雙 DGX 環境與連線](docs/dual-dgx-access.md)

[舊 Native 規劃](docs/engine-plan.md) · [舊 Roadmap](docs/ai-lab-roadmap.md) · [工程知識庫與失敗案例](docs/knowledge-base.md) · [六個參考推論引擎與來源版本](docs/reference-engines.md)

Kestrel（紅隼）是 AI Lab 的 NVIDIA Blackwell 推論引擎。**現行 V1 以 Basalt v0.12.0 為執行核心**，在 RTX PRO 5000 72GB（SM120 TP1）載入官方原生 Nano 與 Muse Glimmer 權重，或載入轉換後的獨立 `.kestrel` 包。不用 Basalt 轉換的 `.basalt` 包，也不在載入時改成 MXFP8。`.kestrel` 保持官方精度，第一次載入自動產生，之後自行核對。轉換完成並核對通過後，原始目錄可以刪除。設計見 [V1 架構](docs/v1-architecture.md)、[`.kestrel` 格式](docs/kestrel-format.md)，計畫見 [開發計畫](docs/dev-plan.md)。

下列舊版 Nano 量測的產品樹是 `origin/main` `c416726fcbaa14f755f5bf35c40a9234bfb586af`。從官方 Nano 起，產品啟動必須在 GPU 載入前具備並核對自己的中間層：`model.lock`、`model.kir`、`execution.kplan`。第一次載入若這三檔都不存在，引擎量測 checkpoint，寫入三檔，核對通過後才上 GPU；正常第一次載入不必先跑 `tools/weights.py prepare`。之後載入只核對既有三檔，不符則失敗且不靜默改寫。未知格式或布局不符，在 GPU 前失敗，且不寫出可通過的計畫。中間層與自適應最佳化設定是一對：先核身分與逐張量布局，再由 kplan 選執行設定。官方 Nano 本身是混合量化；之後不同人做的 NVFP4／EXL3 等 checkpoint 也可能混合。引擎只走已實作格式與相符布局，未知或不符就整份拒絕。同名量化但布局不同，不是等價。契約、必記欄位與現況見 [中間層](docs/intermediate-layer.md)。

`c416726` 已落地第一次載入自動產生中間層，啟動閘會重讀布局身分與逐張量格式，並依 KIR／kplan 選擇映射。執行期依 `model.kir` 紀錄映射張量；未知格式或 KIR 與分片不符，在 GPU 前拒絕。配方組裝仍按官方 Nano 張量名。完整「只靠 KIR 張量名、不依賴官方 Nano 名稱」的通用映射尚未完成。文字服務在預設 Python 3.14 上可跑官方 Tekken，不必安裝第三方 `regex`。

雲端工程改碼。任何 PR 開出或更新後，先逐條讀完該 PR 上每一則 Bugbot bug comment：記下 PR、嚴重度、檔案／行號、主張、是否屬實、後續提交是否真的修好。每一則都要用證據修好，或寫明理由婉拒。修補提交後再核一次 Bugbot。雲端工程說「已修好」不夠，必須讀 PR 評論與修補本身。本機 Mac 整合與 RTX5000 測試只在這次審核之後進行。RTX5000 取 `~/.kestrel/rtx5000.lock` 後測試。執行核心改 Basalt v0.12.0，舊 Native CUDA 路徑停用。舊的從零路線、四鎖、停測窗口與 `strata-qwen27` 已退役。人員編制見 [AI Lab 編制](docs/lab-staff.md)：Jones 只提需求，按工作開 bot，做完即收。舊八人名單與 Mira 窗口已退役。詳見 [開發計畫](docs/dev-plan.md) §5.1。

**三端流水線已凍結。** 雲端開發產品與 kernel 碼、寫 CPU 單元測試、寫不含密鑰的文件與規則，然後交出 PR。雲端不拿權重、`.basalt` 包、SSH、GPU，不派送、不取 RTX5000 鎖，也不宣稱 C1–C4 或 V1 完成。每條 Bugbot bug 評論都已讀過，並以對應證據修好或書面說明拒絕之後，PR 自動合併，Mac 再拉取最新 `main`。產品、kernel、引擎建置變更需要實機 GPU 工作。能影響 RTX5000 建置、打包、派送或 GPU 測試的變更也需要；Mac 才打不含權重的來源包並自動派送到 RTX5000。GPU 測試只在擁有者明確要求執行時才開始，之後收收據並取獨占鎖。這包括 `CMakeLists.txt`、`tools/source_pack.py`、`tools/rtx5000_deploy.py`、GPU 對標、`tests/*.cu`，以及 CUDA／GPU 測試來源，例如 `tests/vision_weights.cpp`、`tests/vision_patch.cpp`、`tests/vision_text.cpp`。雲端不能完成 Basalt 引擎建置。說明文字、規則或流程文字變更不需要 GPU 收據，也不取 RTX5000 鎖。Mac 不改產品或 kernel 碼，包括 `third_party/basalt`。RTX5000 只跑取鎖後的 GPU 建置、載入、生成、服務與對標，該項 GPU 工作收據必留。雲端或 Mac 綠燈不能代替 RTX5000 收據。文件與回報不寫 IP、SSH 使用者、金鑰路徑或完整權重路徑。官方權重不進 Git，也不交給雲端。

**文件修改例外：** 只改說明文字、規則與流程文字不需要驗證。這類變更沒有 CPU 單元測試門檻、不做 Mac 整合重測、不需要 RTX5000 GPU 收據，也不取獨占 GPU 鎖。`docs/` 底下的測試夾具、測試會讀的收據，或機器可讀輸入不算純文件；這類檔案變更仍要跑 CPU 套件。`docs/results/t37-sm120.csv` 由 `weight-plan` 與 `weight-benchmark` 讀取，改它仍要跑 CPU 單元測試。程式碼變更仍走雲端單元測試、Mac 整合、RTX5000 GPU 的正常流程。文件 PR 上的 Bugbot 評論仍要讀；文件問題可以在文件裡修好，不需要程式碼或測試證據。

擁有者只提出需求，並處理需求與結果。中間步驟全部自動進行：寫碼、CPU 單元測試、Bugbot 審查與修正、自動合併、Mac 組裝（拉取最新 `main`）、派送到 RTX5000。RTX5000 上的 GPU 測試只在擁有者明確要求執行時才開始。當 PR 的 CPU 單元測試全部通過（或文件修改例外），且 Bugbot 已審查目前 HEAD、沒有未處理發現時，該 PR 自動合併。PR 合併後，刪除該 PR 分支的本機與遠端副本。保留 `main`。永不刪除 `main`。仍有未關閉 PR 或未合併獨有工作的分支不要刪。PR 合併後，Mac 整合步驟拉取最新的 `main`。

## V1 範圍

- 官方模型：`mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`
- 硬體：RTX PRO 5000 72GB，Linux x86_64，SM120，單卡
- 保留 Basalt 量化核心，作為後續模型與自適應最佳化的基礎
- 第一次載入自動產生中間層；之後先核身分與布局，kplan 再選執行設定；執行期依 KIR 紀錄映射張量；官方 Nano 仍是原生官方權重
- 拿掉 Basalt 多餘硬體支援
- 速度對標同一張 RTX PRO 5000 上的 Basalt，第一版就要量 TTFT、Prefill、Decode

**V1 尚未完成。** `c416726` 同窗實測產品 decode 約 138 tok/s，同卡 Basalt 0.11.0 約 217 tok/s。產品路徑保持官方原生 BF16／MXFP4。先前口徑寫過：官方 BF16 路徑不必在量化格式不同時對上 Basalt MXFP8 包速度。同卡對標數字仍照實記錄。產品 decode 約 138 對 217 之前，不得宣稱 V1 完成。收據見 [V1 支援聲明](docs/v1-support.md)。

雙 DGX Spark 與 Windows RTX 5090 留到後續版本。

## `.kestrel` 獨立包

官方目錄不再是轉換後的唯一主副本。第一次從官方或來源目錄載入時，若 `--cache` 指向 `NAME.kestrel`，或明傳 `--convert-kestrel`，引擎寫出完整 `.kestrel`：只保存轉換後的 dense／expert 映像，加上計畫檔、tokenizer／config／chat template、vision 設定、可選的 Muse assistant 設定，以及帶格式版本、來源雜湊與內容雜湊的 manifest。原始 safetensors 不複製進包。精度保持官方 BF16 與來源量化，不做 MXFP8 改寫。引擎直接從轉換後的映像讀張量。舊的雙倍大小 version 1 包仍可載入；要縮小體積需從來源重新轉換。

```sh
# 轉換。完成前只寫 .partial，通過核對才發布
kestrel --model-dir SOURCE --cache MODEL.kestrel --check
kestrel --convert-kestrel --model-dir SOURCE --assistant ASSISTANT --cache MUSE.kestrel

# 獨立載入。原始權重可以不在
kestrel --model-dir MODEL.kestrel --check
kestrel --cache MODEL.kestrel --check
```

載入先核 manifest 與內容雜湊，缺檔、被改、錯版都在 GPU 前失敗。之後載入在檔案身分未變時重用 `hash.receipt`。若原始目錄仍在，來源雜湊必須仍符合轉換時的紀錄；來源已變則拒絕，不提供過期包。包內若已裝入 assistant，載入時可省略 `--assistant`。`generation_config.json` 會原樣裝入；若來源沒有該檔，轉換器改讀 `kestrel-source.json` 裡帶 provenance 的官方 sampling，並把這些官方值寫成包內 `generation_config.json`。兩者都沒有或沒有 sampling 值時，記錄 sampling 缺席並保持現行家族預設。轉換器不發明數值。請求未給的欄位用包內預設，請求值仍優先。

驗收門檻：第一次轉換之後，原始權重目錄完全不再需要。刪掉來源後，只靠 `.kestrel` 就能載入、核對並提供 tokenizer、chat template 與 sampling 預設；改壞任一檔必須在 GPU 前失敗。安全刪除原始檔：先轉換並 `--check` 通過，再把來源移開後用 `--model-dir MODEL.kestrel --check` 確認獨立載入與服務，然後才刪原始目錄。細節見 [`.kestrel` 格式](docs/kestrel-format.md)。產品路徑繼續拒絕 `.basalt`。

## 啟動時設定 KV

在原本的 `kestrel --model-dir DIR` 或 `python3 -B text/server.py --model-dir DIR --engine-bin BIN` 後加上 `--kv fp8`、`--kv-resident host` 或兩者。未調校且無相容配方時，省略的選項不傳給 Basalt。重啟沿用原請求。

| 模型 | `--kv` | `--kv-resident` |
| --- | --- | --- |
| 官方原生 Nano | 僅 `fp8` | `0`（預設）、`host` |
| Muse | `fp16`（預設）、`fp8`、`int8`、`nvfp4` | `0`（預設）、`host`、`auto` |

`0` 使用 GPU 顯存，`host` 請求以主機記憶體承載彈性 KV。Muse 的 `auto` 僅將顯存放不下的全域層移到主機，滑動視窗留在顯存。啟動紀錄中的 resident 只表示請求，主機 NUMA VMM 不可用時會警告並退回 VRAM。顯式指定 `--kv` 時，引擎回報的 `INFO kv=` 缺失或不符就停止啟動。`--check` 與 mock 只驗參數，不驗實際落點。

## 單機 Auto Tune

限 Basalt 0.12.0 單機單卡。實機由管理員依[既有流程](docs/phase0-pipeline.md)完成交接、排空佇列與在途請求、確認 GPU 空閒，再透過 `~/.kestrel/with-lock` 執行。程式不會停止現役服務或操作管理鎖。以下是兩個入口的獨立範例。

```sh
# 短測。一般啟動省略 --auto-tune，沿用同一快取
kestrel --model-dir DIR --cache CACHE --auto-tune
kestrel --model-dir DIR --cache CACHE

# 六路、每筆實際輸入 32K，三筆文字加三筆圖文，最多八組
python3 -B text/server.py --model-dir DIR --engine-bin BIN --cache MIXED_CACHE \
  --auto-tune --vision --slots 6 --max-context 65536 --tune-prompt-tokens 32768 --tune-budget 8

# Nano 長文，固定專家與 worker 政策，其餘可搜尋
kestrel --model-dir DIR --cache LONG_CACHE --auto-tune --max-context 262144 \
  --tune-prompt-tokens 131072 --expert-cache auto --pool-workers 0 --tune-timeout 5400
```

- 先驗證三檔、assistant 與 kernel，只有明傳 `--auto-tune` 才在 HTTP 監聽前逐組載入量測。`--check` 和 mock 不量測、不讀寫配方。搜尋和一般啟動都逐欄保留手動值，包括 `--slots 1`、`--spec 0`、`--max-context 8192`、`--kv`、`--kv-resident 0` 與下述 Nano 參數。未指定上下文時不套用低於 8192 的配方。
- `--tune-prompt-tokens` 預設 0 為短測。正數指定含模板和圖片列的每筆輸入 token 總數，必須放得下模板和問題，並預留 24 個輸出位置與 2 個邊界位置。例如 256K 用 `--tune-prompt-tokens 262144 --max-context 262170`。長文逐輪變換開頭，核對 DONE 長度與可用的讀取統計。32K（含）以上必須回報重用量與實讀量，兩者合計須等於輸入長度，重用不得超過 4096 個 token。
- 每組熱身一輪、計時兩輪。每輪六筆固定計數題，各生成 24 個 token，greedy、seed 42。開 `--vision` 時，每輪三筆加入本地生成的 PNG，逐批先編碼再混合送出。按槽數分批，最多六筆同時生成，多槽要求每批的 BADM 至 BDONE 全數重疊。自動試 1、2、4、6 槽，手動可固定 1..64 槽，超過六槽仍只測六路。
- 從基準安排六槽、專家與 worker 交叉、跨欄組合與單欄測試，去重後依 `--tune-budget` 取前 2..24 組（含基準，預設上限 24）。短預算會跳過部分組合。KV 與 resident 見上表。Nano 有 MTP 才試 0、2、3、4，Muse 有已驗 DFlash2 assistant 才試 0、4、8、16。
- 僅 Nano 支援 `--expert-cache auto|N`（0 與 auto 均自動）。正數按含啟用中 MTP 的專家層數向下整除，每層不低於路由數，至多為每層專家總數。搜尋另試約四分之一與一半專家。`--pool-workers N` 接受 0..1024，0 交由引擎自選，正數固定。自動候選取 CPU 親和範圍內的實體核心與可見 cgroup v2 配額，預留一核後試半數及全數，最少一個。日誌分列請求、實際專家槽與啟動 worker 數，自選模式執行中可能調整活躍數。Muse 明拒這兩項。
- 逐 token 對照基準，檢查完成狀態、GPU、KV、槽數、resident 回退及資源回報。依平均整輪完成時間（含 ENC）、平均首 token 延遲（含該筆 ENC）、候選順序決勝。另列編碼耗時、解碼速度、總吞吐和淘汰原因。長文六路接近滿上下文時可能超出記憶體，程式不截短輸入或降低手動條件。基準與候選載入限 300 秒。正式服務啟動與重啟沿用引擎預設的 900 秒。量測工作限時預設為 60 秒加輸入目標長度除以 32 取整，Vision 再加 120 秒，可用 `--tune-timeout 1..86400` 指定每組工作秒數。合成負載無法代表所有圖片、提示或實際流量。
- `--cache` 或 `KESTREL_CACHE` 下的 `autotune.json` 各存一份 v2 配方。未設或位於模型、assistant 目錄內時使用 `$XDG_CACHE_HOME/kestrel/<family>/`（預設 `~/.cache/kestrel/<family>/`）。正常啟動保留相同服務條件（含 Vision），可省略調校選項，明傳負載、預算、限時則須吻合。舊版、損壞或三檔、模型與 assistant、引擎、GPU、驅動、CPU 拓撲與配額、取樣和服務限制不符時拒用。`nvidia-smi` 須只列出一張卡且 PCI 位址與引擎一致。基準失敗、挑戰組全失敗或套用失敗時保留舊檔，回到手動值與原預設。勝者啟動成功才原子寫入，寫入失敗只供本次使用。

## Muse DFlash2

Muse 產品路徑載入官方目標目錄與官方 assistant 目錄，啟動使用顯式 `--assistant`。不讀產品 `.basalt`，不把 drafter 寫進目標 checkpoint，也不在載入時轉換。第一次載入記錄兩份身分，之後載入重核，失敗即關閉。目標-only Muse 仍可載入。Muse `--spec` 為 0..16；省略且 assistant 已核過時為 16，沒有 assistant 時為 0；`--spec >= 2` 且沒有已核 assistant 則失敗。Nano MTP 仍維持 0..4。契約與既有收據見 [Muse DFlash2 雙目錄中間層](docs/muse-dflash.md)。Nano V1 聲明不變。

## 歷史 Native 證據

下列文件記錄舊的從零 Native 路線，不再代表現行計畫：

- [已驗權重配方與支援邊界](SUPPORTED_MODELS.md)
- [架構與技術選型](docs/architecture.md)
- [驗證計畫](docs/validation-plan.md)
- [SM120 實機驗證](docs/sm120.md)
- [原生載入驗證](docs/native-loader.md)
- [現有引擎證據與專案缺口](docs/gap-study.md)
