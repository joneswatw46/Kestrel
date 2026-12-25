# 雲端環境與 RTX5000 派送

本文件是現行三端流水線，對齊已合併的 `origin/main` `c416726fcbaa14f755f5bf35c40a9234bfb586af`。雲端不得取得權重、SSH 金鑰或 GPU 憑證。產品樹已含 vendored `third_party/basalt`。正式生成與速度收據以 RTX5000 取鎖後的實測為準。本文件不授權合併、發布，也不把 V1 標成完成。

## 1. 三端分工

| 端 | 做什麼 | 不做什麼 |
| --- | --- | --- |
| 雲端 | 改碼、跑 CPU 測試、交候選提交 | 不拿權重、SSH、GPU；不上 RTX5000 |
| Mac | 逐條讀 PR 的 Bugbot 評論、核對候選、做不含權重的來源包、派送、收收據 | 不代替 RTX5000 跑 GPU 推論 |
| RTX5000 | 取鎖後用隔離工具鏈建置；載入、短生成、文字服務、同卡對標、留收據 | 不恢復舊服務，不跑未取鎖工作 |

任何 PR 開出或更新後，先逐條讀完每一則 Bugbot bug comment。Mac 整合與 RTX5000 測試只在這次審核之後進行。見 [開發計畫](dev-plan.md) §5.1。

## 2. 雲端 CPU 環境

雲端機器按 Linux x86_64、無 GPU 準備。

需要：

- Git
- Python 3.11 以上
- CMake 3.20 以上，供現行 Kestrel CPU 目標
- C++20 編譯器
- `simdjson`

可跑：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -L tp1 --output-on-failure
python3 -B tools/basalt_bench.py --self-test
python3 -B tools/source_pack.py --self-test
```

Basalt 0.11.0 的 configure 會查 `nvcc`。雲端沒有 CUDA 時，只改碼與跑 Kestrel CPU 測試，不在雲端假裝完成引擎建置。有 CUDA 編譯器也只能編，不能跑 GPU 測試。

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
