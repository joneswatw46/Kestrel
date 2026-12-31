# Basalt 0.12.0 移植與驗證

Kestrel 基線為 `9584295592f785d829ce34c0dd0b94f2655b0f85`。上游為官方 `jesdga95/basalt`。授權 MIT，`LICENSE` 與 `THIRD_PARTY_LICENSES` 使用新版原文。舊版的[盤點](basalt-011.md)、[速度收據](v1-support.md)與 [Muse 結果](muse-dflash.md)保留各自版本。

| 版本 | tag 物件 | 提交 |
| --- | --- | --- |
| v0.11.0 | `64fb4681fa3ecdfc911a2b4589a127be35c0dccc` | `14a54d72362ff3c92d15acc19fd3054cf20bc3b6` |
| v0.12.0 | `9e032dd3a9b98abdabf8403a4145e341b699ff0f` | `09a63c28966a905ba28752d74fd99a7ce970c961` |

## 來源與範圍

先比對舊提交與基線的 `third_party/basalt`。30 個修改、19 個新增（含 pin）、777 個排除。排除項含 754 個 docs、6 個 assets、14 個 .github 與 AGENTS.md、CONTRIBUTING.md、Dockerfile。上游兩版用 Git 預設改名偵測共 2298 項，其中 4 個 GLM benchmark 路徑改名，8 個 Muse STQ 檔移至共用 kernels。Kestrel 維持 SM120 TP1，頂層建置限定 `mistral5;museglimmer`。

以舊版為共同祖先，逐路徑執行 `git merge-file --diff3`。29 個重疊檔中 12 個自動合併，17 個有衝突。逐一檢查移動的實作、宣告與呼叫端。只有 `src/program/generate/configure.cpp` 在上游沒改。下表的星號表示手動解衝突，另有三個新版檔案承接客製邏輯。完整路徑清單由下節工具產生。

| 範圍 | 移植與核對 |
| --- | --- |
| cmake/{core_libs,models,programs}、兩個模型的 cmake* | 保留自製 CUDA、原生讀取、plan、tokenizer、OpenSSL 和 simdjson。接新版 adapter_bank、window_gemm、stq_dense_kernels。獨立 Basalt 的預設仍是 mistral5。 |
| core/model_file、cli/startup*、generate/{configure,adapter} | 保留記憶體中的 tokenizer、Tekken 與 Muse 特殊 ID。官方目錄走原生載入，載入前核對 KIR、kplan、身分與格式。重新開檔清除舊表。 |
| mistral5 的 pack.hpp*、native_pack、native_plan、model.cpp*、model.hpp*、model_tp2*、memory_plan* | 使用新版 mixer 編號和型別常數。BF16 還原投影共用 dense arena，MTP head 按 BF16 計費。保留官方 MXFP4 專家、原生 KV 與 TP1 限制。 |
| prompt.cpp*、prompt.hpp*、新版 prompt_products、prompt_files | 保留預填分塊、BF16 寬矩陣及小 GEMM、專家診斷。分層讀取與預填共用同一份原生專家檔描述符及範圍。 |
| session*、session_internal*、session_forward*、session_decode*、session_prompt*、session_mtp | 保留 BF16 驗證頭、草稿列、原生 MTP、FP32 attention、dump 與批次路徑。GDP 先讀完整 FP32 adapter 輸入，再重用緩衝區。專家布局依層查詢。 |
| mistral5/kernels.hpp、kernels/{ops,sdsa*}、native_bf16、bf16_vhead、native_expert_fp32、sdsa_attend_fp32 | 保留 4096 寬 XS、FP32 診斷、BF16 head 與上游 proxy 介面。上游 #4180 的 sdsa_sampled.cuh 逐位元相同，保留清除 n_gt 前的同步。 |
| museglimmer 的 adapter、model.cpp*、新版 model.hpp、pack.hpp、native_pack、native_plan | 原生 NVFP4／BF16、Vision、assistant 與 DFlash2 保留。tap 常數移到無 CUDA 依賴的 pack.hpp。 |

產品入口仍使用官方目錄與既有控制選項，拒絕轉檔包。上游 CLI 的 `--adapter` 由原解析器傳至模型，Basalt serve 的具名設定沿用上游語義。Kestrel 啟動器與 `text/server.py` 不轉送該參數。既有 LoRA 契約與測試保留。

## 重跑來源與洩漏檢查

在 Kestrel 根目錄執行，`UPSTREAM` 指向含上述兩個官方 tag 物件的本機 Git 庫。稽核工具比對兩版 Git tree 的檔案模式與物件，列出 52 個客製路徑，檢查整份變更新增或修改的檔案有無巢狀庫、二進位、權重、建置產物、衝突標記及常見憑證樣式。樣式掃描不能證明任意字串均不含機密。

```sh
base=9584295592f785d829ce34c0dd0b94f2655b0f85
old=14a54d72362ff3c92d15acc19fd3054cf20bc3b6
new=09a63c28966a905ba28752d74fd99a7ce970c961
python3 -B tools/check_basalt_vendor.py --upstream "$UPSTREAM" --rev HEAD
git diff --check "$base" HEAD
(
  export GIT_ALTERNATE_OBJECT_DIRECTORIES="$(git -C "$UPSTREAM" rev-parse --path-format=absolute --git-path objects)"
  git diff --name-status "$old" "$base:third_party/basalt"
  git diff --name-status "$old" "$new"
  git diff --name-status "$new" HEAD:third_party/basalt
)
```

既有 vendor README 與 .github 保持基線，未引入上游文件、圖片目錄或 CI。排除新增的 `data/profiles/hy41flash-42x512.prof`、`serve/web/salty-{cards,pixel}.webp` 和 `tests/data/video/uneven.mp4`。跟隨上游移除七個舊網頁圖片。獨立上游網頁美術、影片測例及該模型 profile 不在產品驗證範圍內。

## Mac 實機驗證清單

依[三端流水線](phase0-pipeline.md)先審 PR 與 Bugbot。整合後另記實測 SHA、建置工具鏈、顯存峰值與原始結果。以下均待取鎖後實測。

1. 乾淨建置 `KESTREL_BASALT=ON`，確認 SM120 的兩個模型、CUDA 符號與連結。分別驗冷啟、暖啟 `--check` 和雜湊收據。錯誤布局、格式、來源或 assistant 應在載入前拒絕。
2. Nano 用開發計畫的 `1,42` 與 `1,42,42,1001`，以 `--diag-serial-prompt --diag-logits` 對凍結 BF16 參考。依 [dump 規格](native-dump.md)核對 attention、專家、head、KV，確認投影未改為 MXFP8。
3. 重複固定 greedy 提示，對照 16／17、64／65、超過 2048 與 32k 的分塊輸出、命中快取與冷跑。比對 token ID、首個差異、耗時與記憶體。特別覆蓋 sampled top-k 長提示與專家分層讀取。Nano 比較 `--spec 0` 和 `--spec 2`。
4. 依 [Muse 雙來源](muse-dflash.md)比較目標單獨載入與顯式 `--assistant DIR`，檢查 `--spec 0`、`--spec 8`、錯誤草稿設定、Vision 圖文及 NVFP4 精度。兩模型各核對原生 tokenizer 與影像。
5. 依[文字服務契約](nano-sampling-concurrency.md)核對工具呼叫、取樣、並發隔離、重啟和前綴快取。驗證既有 LoRA 開關與錯誤輸入。上游具名 adapter 另驗切換時的快取隔離。
