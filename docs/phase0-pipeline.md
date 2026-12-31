# 雲端環境與 RTX5000 派送

本文件是現行三端流水線，舊收據對齊 `origin/main` `c416726fcbaa14f755f5bf35c40a9234bfb586af`。雲端不得取得權重、SSH 金鑰或 GPU 憑證。產品樹已含 vendored `third_party/basalt`。正式生成與速度收據以 RTX5000 取鎖後的實測為準。本文件不授權合併、發布，也不把 V1 標成完成。

**三端流水線已凍結。** 雲端開發產品與 kernel 碼、寫 CPU 單元測試、寫不含密鑰的文件與規則，然後交出 PR。雲端不拿權重、`.basalt` 包、SSH、GPU，不派送、不取 RTX5000 鎖，也不宣稱 C1–C4 或 V1 完成。Mac 在每條 Bugbot bug 評論都已讀過，並以對應證據修好或書面說明拒絕之後，才整合候選。產品、kernel、引擎建置變更需要實機 GPU 工作。能影響 RTX5000 建置、打包、派送或 GPU 測試的變更也需要；Mac 才打不含權重的來源包、派送到 RTX5000、收收據，並取獨占鎖。這包括 `CMakeLists.txt`、`tools/source_pack.py`、`tools/rtx5000_deploy.py`、GPU 對標、`tests/*.cu`，以及 CUDA／GPU 測試來源，例如 `tests/vision_weights.cpp`、`tests/vision_patch.cpp`、`tests/vision_text.cpp`。雲端不能完成 Basalt 引擎建置。說明文字、規則或流程文字變更不需要 GPU 收據，也不取 RTX5000 鎖。Mac 不改產品或 kernel 碼，包括 `third_party/basalt`。RTX5000 只跑取鎖後的 GPU 建置、載入、生成、服務與對標，該項 GPU 工作收據必留。雲端或 Mac 綠燈不能代替 RTX5000 收據。文件與回報不寫 IP、SSH 使用者、金鑰路徑或完整權重路徑。官方權重不進 Git，也不交給雲端。Bugbot 略過、尚未完成、或 auto-mode skip，都不算乾淨審查。

**文件修改例外：** 只改說明文字、規則與流程文字不需要驗證。這類變更沒有 CPU 單元測試門檻、不做 Mac 整合重測、不需要 RTX5000 GPU 收據，也不取獨占 GPU 鎖。`docs/` 底下的測試夾具、測試會讀的收據，或機器可讀輸入不算純文件；這類檔案變更仍要跑 CPU 套件。`docs/results/t37-sm120.csv` 由 `weight-plan` 與 `weight-benchmark` 讀取，改它仍要跑 CPU 單元測試。程式碼變更仍走雲端單元測試、Mac 整合、RTX5000 GPU 的正常流程。文件 PR 上的 Bugbot 評論仍要讀；文件問題可以在文件裡修好，不需要程式碼或測試證據。

## 1. 三端分工

| 端 | 做什麼 | 不做什麼 |
| --- | --- | --- |
| 雲端 | 開發產品與 kernel 碼、寫 CPU 單元測試、寫不含密鑰的文件與規則、交 PR | 不拿權重、`.basalt` 包、SSH、GPU；不派送；不取 RTX5000 鎖；不宣稱 C1–C4 或 V1 完成 |
| Mac | 讀完並處理 Bugbot 評論後整合；產品、kernel、引擎建置，或能影響 RTX5000 建置、打包、派送、GPU 測試的變更才打包、派送、收收據 | 不改產品或 kernel 碼，包括 `third_party/basalt`；不代替 RTX5000 跑 GPU 推論；純說明文字、規則或流程文字變更不做 Mac 整合重測，也不取 RTX5000 鎖 |
| RTX5000 | 取鎖後做 GPU 建置、載入、生成、服務、對標，並留收據 | 不恢復舊服務，不跑未取鎖工作；不為純說明文字、規則或流程文字變更取鎖 |

任何 PR 開出或更新後，先逐條讀完每一則 Bugbot bug comment。Mac 整合與 RTX5000 測試只在這次審核之後進行。見 [開發計畫](dev-plan.md) §5.1。

PR 合併後，刪除該 PR 分支的本機與遠端副本。保留 `main`。永不刪除 `main`。仍有未關閉 PR 或未合併獨有工作的分支不要刪。合併後本機 checkout 應回到 `main`，並與 `origin/main` 同步。

### 依客戶端選擇開發雲端

產品與 kernel 工作由發起端選定一個平台。Grok Build 派給 Cursor Cloud Agent。Codex Desktop／CLI 派給 Codex Cloud。已在對應雲端就直接執行，不得遞迴派工。Mac 負責協調與審查，不在本機改產品或 kernel 碼。

**Grok Build 派工前檢查。** 雲端工作樹建立前，派工就可能把 Mac 上未追蹤的檔案傳到遠端暫存分支。每次派工都要先在實際送出的 Mac checkout 完成以下檢查。

1. 先執行 `git status --porcelain=v1 --untracked-files=all`。只接受成功且輸出為空，任何已追蹤檔案的變更、已暫存變更或未追蹤檔案都禁止送出。另確認沒有權重、封裝包、收據、鎖檔、機密等私有檔案，包含 Git 忽略的檔案。
2. 核對 `origin` 指向 GitHub 的 `joneswatw46/Kestrel`。用 `git branch --show-current` 確認目前分支，以實際分支名代入 `git ls-remote --exit-code origin refs/heads/<分支名>`，確認分支已發布。遠端分支最新 SHA、`git rev-parse HEAD` 與指定基線 SHA 三者必須相同。
3. 任一檢查失敗、結果未知或不符就停止。若原 checkout 不乾淨，保留原狀，不得清除既有修改。若本機基線分支未被占用，可用 `git worktree add <新目錄> <基線分支>` 建立獨立工作樹。若分支已被占用或本機沒有該分支，用 `git clone --single-branch --branch <基線分支> https://github.com/joneswatw46/Kestrel.git <新目錄>` 從核實的遠端取得獨立工作樹。兩種情況都要在新目錄重新通過全部檢查。

只有通過檢查的 Mac checkout 才能用 `cursor-agent cloud send` 派工。只送必要的任務說明、基線與範圍，禁止使用 `--push` 或傳送整段會話。

**Codex Cloud 環境與派工**

1. 在正確帳號與工作區的 **Settings → Codex Cloud → Environments** 建立 Kestrel 專屬私人環境。核對擁有者與私人可見性，透過已授權的 GitHub 連線選取 `joneswatw46/Kestrel`、`main`，在 Install script 設定第 2 節的 Debian 依賴。只開放所需的套件來源與 GitHub 存取。
2. 在設定工作階段確認 CPU 工具可用，審核設定後選 **Save for future chats**。等發布完成，再用該環境開新工作階段，核對工具版本、倉庫與基線。只在當次主機安裝套件不代表已儲存環境。
3. Desktop 明選該私人環境。CLI 先看 `codex --version` 與 `codex exec --help`。從環境詳情或客戶端的環境選單核對帳號、倉庫、分支及已儲存的環境 ID，勿用顯示名稱、工作階段 ID 或執行個體 ID 代替。將下列佔位符（含角括號）換成核實值，並填入實際基線 SHA 與工作範圍，僅在支援這些選項的發起端執行一次。

```sh
codex exec --cloud --env <已核實的環境ID> --json "在 Kestrel 以指定基線 SHA 執行指定工作"
```

若該版只提供 `codex cloud exec`，先用 `codex cloud exec --help` 確認選項，再用 `codex cloud exec --env <已核實的環境ID> --branch main "在 Kestrel 以指定基線 SHA 執行指定工作"`。無法核實環境、缺少設定、讀寫或開 PR 權限時，停下受阻步驟，明報所缺權限、已完成的 SHA 與可取回的成果。不可自動換帳號、換平台或回 Mac 改碼。

派工時附上基線 SHA 與範圍。雲端先讀 `AGENTS.md`，用 `git ls-remote origin refs/heads/main` 核對基線，再用 `git worktree add -b <唯一分支> <新目錄> <基線SHA>` 建立獨立工作樹。只在該目錄修改與測試，每項工作只開一個 PR。修正優先回原平台原任務，沿用該工作樹、分支與 PR，保留其他人的修改。

## 2. 雲端 CPU 環境

雲端機器按 Linux x86_64、無 GPU 準備。

需要：

- Git
- Python 3.11 以上與 NumPy（`moe-internal-dump` 需要）
- CMake 3.20 以上，供現行 Kestrel CPU 目標
- C++20 編譯器
- `simdjson` 與 OpenSSL Crypto 開發套件

Debian 13 的安裝腳本可在有安裝權限的環境執行：

```sh
apt-get update
apt-get install -y --no-remove git python3 python3-numpy cmake g++ make libsimdjson-dev libssl-dev
```

提交後用 `git rev-parse HEAD` 記下完整 SHA，在同一個乾淨工作樹執行適用的 CPU 檢查：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build -L tp1 --output-on-failure
python3 -B tools/basalt_bench.py --self-test
python3 -B tools/source_pack.py --self-test
```

PR 記錄開發平台、基線、測試 HEAD、命令與結果。核對 PR HEAD、適用的測試證據與 Bugbot 審查指向同一個 SHA。逐條處理評論，修補後在新 HEAD 重跑適用檢查並重查 Bugbot。略過或待審不能算通過。後續仍依第 1 節辦理。

產品、kernel、測試、CMake、`tools/`，或 `docs/` 底下的測試夾具、測試會讀的收據、機器可讀輸入，都要跑上述 CPU 命令。只有說明文字、規則或流程文字變更可以不跑。

[Basalt 0.12.0](basalt-012.md) 的 configure 會查 `nvcc`。雲端沒有 CUDA 時，只改碼與跑 Kestrel CPU 測試，不在雲端假裝完成引擎建置。有 CUDA 編譯器也只能編，不能跑 GPU 測試。

禁止放入雲端環境的東西：官方七檔、`.basalt` 包、SSH 私鑰、`rtx5000` 連線設定、鎖檔、任何權重目錄。

## 3. Mac 做來源包

已整合且入庫的提交：

```sh
python3 -B tools/source_pack.py --rev HEAD --out /tmp/kestrel-src.tgz
```

`c416726` 已把 `third_party/basalt` 收入庫。對已合併提交用 `--rev`。只有工作樹相對該提交仍有未入庫變更時，才改用工作樹包，並在收據寫明 `worktree` 與檔案數：

```sh
python3 -B tools/source_pack.py --worktree --out /tmp/kestrel-src.tgz
```

包裡只有原始碼、測試與文件。排除 `.git`、建置樹、權重、收據、鎖與本機密鑰。腳本會列出檔案數與 SHA-256。

## 4. 派送到 RTX5000

管理入口用 Mac 的 `rtx5000` 別名。步驟：

1. 確認別名、主機金鑰、GPU 空閒。見 [RTX5000 環境與連線](rtx5000-access.md)。
2. 把來源包放到該輪隔離目錄。目錄名帶提交短 SHA，不覆蓋舊輪。
3. 遠端解開後，用隔離工具鏈配置。登入 PATH 可能沒有 `nvcc`／`cmake`。
4. 任何建置都走 `~/.kestrel/with-lock`。
5. 載入核對、短生成、文字服務與同卡對標都在同一把鎖內做。失敗保留現場，不自動重跑成長測。
6. 收據拷回 Mac。

預覽命令，不連線：

```sh
python3 -B tools/rtx5000_deploy.py --rev HEAD --dry-run
```

`--dry-run` 只印步驟。真正傳送要明確要求派送。`tools/rtx5000_deploy.py --execute` 目前仍關閉；在它打開前，Mac 按本節步驟手工派送，不得改由雲端連線。

## 5. 遠端建置

解開來源後，RTX5000 上的目標命令是：

```sh
~/.kestrel/with-lock cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKESTREL_BASALT=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
~/.kestrel/with-lock cmake --build build -j
```

登入環境若載不到 CUDA 庫，建置與執行都要帶隔離工具鏈的庫路徑。產品啟動走 `kestrel`：先核對官方目錄與中間層，再載入或提供文字服務。

## 6. 收據

每輪至少留：提交 SHA、來源包 SHA-256、主機角色、工具鏈版本、cmake 開關、建置退出碼、測試退出碼、鎖的取得與釋放時間。權重路徑與連線密鑰不寫進 Git。

`c416726` 本輪收據目錄角色：`v1-retest-c416726`。數字見 [V1 支援聲明](v1-support.md)。**V1 尚未完成**：同窗產品 decode 約 138 tok/s，同卡 Basalt 約 217 tok/s。

## 7. 歷史

2026-12-24 本文件曾寫：Phase 2 日常驗收是 GPU-only 短前綴；Phase 3 正式生成須等 Phase 2 通過；`origin/main` 尚未收入 `third_party/basalt`。那些句子只描述合併前狀態。
