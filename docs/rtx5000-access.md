# RTX5000 單卡環境與連線

此機是 Kestrel V1 的 SM120 單卡驗證平台。2026-12-24 已完成環境重設：舊 Kestrel Native 樹、`strata-qwen27`、四鎖與 `KESTREL.hold` 已移除。目前只保留舊 Basalt 自製配方、權重、隔離工具鏈與歷史收據。

## 1. 主機與保留資產

| 項目 | 2026-12-24 核實值 | 重新確認方法 |
| --- | --- | --- |
| 管理入口 | Mac 的 `rtx5000` 別名，SSH 22 | `ssh -G` 展開別名，對照主機金鑰 |
| 主機 | Linux x86_64，主機記憶體總量 124,114 MiB | `uname -srm`、`free -m` |
| 裝置 | NVIDIA RTX PRO 5000 72GB Blackwell，獨顯 73,415 MiB，功率上限 300 W，SM120，TP1 | 查裝置名稱、compute capability、總量、占用及功率上限 |
| 驅動 | 595.71.05 | `nvidia-smi` |
| 官方 Nano | `~/weights/nano-official-8b1fcd46`，七檔 SHA-256 符合 `8b1fcd46` | 對照 [七檔清單](../tests/sm120.sha256) |
| 其他權重 | `~/weights` 內的 Basalt 包、未驗證 Nano 副本、Muse 權重 | 先核雜湊再使用 |
| Basalt 配方 | `~/basalt-recipes` | 只作對照與歷史紀錄 |
| 工具鏈 | `~/toolchain/kestrel-t37`、`~/toolchain/rtx65` | 登入 PATH 可能沒有 `nvcc`／`cmake` |
| 歷史收據 | `~/.dgx-inference-tests` | 唯讀保留 |

Mac 的 Kestrel Git 主線、GPU 主機的工具鏈、每輪隔離副本及模型快照各自管理。不能由遠端目錄名稱推得 Git 分支。

## 2. 在 Mac 查設定，不連線

使用管理員已配置的 OpenSSH 別名。下列命令只顯示連接埠、別名及是否有身分檔規則，不印帳號、IP 或檔案位置。

```sh
ssh -G rtx5000 | awk '
  $1 == "host" || $1 == "port" {print}
  $1 == "identityfile" {key=1}
  END {print "identityfile entries", key ? "present" : "missing"}'
ssh-keygen -F rtx5000 -l
```

已知主機可能以實際 HostName 或 HostKeyAlias 登記。查不到別名時，在管理端核對實際登記和可信指紋。不得把私鑰、完整設定、權重路徑、連線權杖放入 Git 或工單。

## 3. 連線與唯讀確認

先確認在受管網路，已核對 host key。指紋不符、逾時或拒絕登入就停止，切勿關閉 host key 驗證。

```sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 rtx5000 \
  'hostname && uname -srm && free -m && df -h "$HOME"'
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 rtx5000 \
  'nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,memory.used,memory.free,power.limit,temperature.gpu,utilization.gpu --format=csv'
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 rtx5000 \
  'nvidia-smi --query-compute-apps=pid,used_memory --format=csv'
```

預期為 x86_64、指定 72GB 型號、compute capability 12.0。需要互動登入可用 `ssh -o StrictHostKeyChecking=yes rtx5000`。

| 現象 | 檢查與處置 |
| --- | --- |
| 別名未套用、名稱無法解析或逾時 | 核對本機 Host 規則、管理網路和指定連接埠。不要猜 IP 或改用另一身分 |
| Host key 變更、`Permission denied` | 停止，核對主機更換紀錄、指紋及帳號權限 |
| GPU 型號不符、已有程序或鎖 | 記錄時間和差異。禁止停用別人的工作、清快取、改功率或搶鎖 |
| 找不到 `nvcc` 或套件版本不同 | 改用 `~/toolchain` 隔離編譯器。登入 shell 的 PATH 可能不同 |

## 4. 新鎖規則

舊四鎖、`KESTREL.hold`、`strata-qwen27` 與停測窗口全部退役。新規則只有一把排他鎖。

1. 鎖檔是 `~/.kestrel/rtx5000.lock`。規則寫在 `~/.kestrel/RULES`。
2. 任何 GPU 建置、測試或服務都先跑 `~/.kestrel/with-lock <command>`。
3. 取鎖前必須同時成立：鎖空閒、GPU 無 compute 程序、埠 8000／18816／8080 無人聽。
4. 命令結束後釋放鎖。不留 hold 檔，不恢復 qwen27，不重建四鎖。
5. 雲端工程、研究與離線驗收不得取得權重、SSH 金鑰或 GPU 憑證。遠端操作只由本機 Mac 派出的實機職務執行。

```sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 rtx5000 \
  '~/.kestrel/with-lock true'
```

2026-12-24 14:40 台北時間，鎖助手空跑兩次成功，GPU 占用 17 MiB、使用率 0%，`strata-qwen27` 單元已不存在。
