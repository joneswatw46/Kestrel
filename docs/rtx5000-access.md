# RTX5000 單卡環境與連線

此機是 Kestrel V1 的 SM120 單卡驗證平台。**目前停測。** 以下資料來自 2026-12-23 的 T48-4339 隔離收據與 12-24 Mac 本機 SSH 設定。本次只展開設定，未連遠端。實機由 RTX5000 原管理員 T-48 負責，操作前須重新核實授權及占用。

## 1. 主機與工具鏈

| 項目 | 上次可核實的值 | 重新確認方法 |
| --- | --- | --- |
| 管理入口 | Mac 的 `rtx5000`，同一 Host 規則另含 `ubuntu-173`，SSH 22 | `ssh -G` 展開別名，對照受管清冊和主機金鑰 |
| 主機 | Linux x86_64，主機記憶體總量 124,114 MiB | `uname -srm`、`free -m` |
| 裝置 | NVIDIA RTX PRO 5000 72GB Blackwell，獨顯 73,415 MiB，功率上限 300 W，SM120，TP1 | 查裝置名稱、compute capability、總量、占用及功率上限 |
| 建置 | Release，CUDA compiler 13.2.86，GNU C++ 15.2.0，zlib 1.3.1，OpenSSL 3.5.5 | 隔離環境的 `evidence/build.log`。一般登入環境及目前驅動版本待查 |
| 模型 | [Nano 95B 官方快照](../SUPPORTED_MODELS.md) `8b1fcd46`，七檔身分核對，原生混合精度 | 由管理員在隔離入口核對來源清單、分片、雜湊及實際讀取版本 |
| 執行組態 | `kestrel-prefix` 的 CUDA 目標 `120-real`，單卡 rank 0／world 1 | [CMake](../CMakeLists.txt) 及建置、分派收據。Mac CPU 建置不能驗此目標 |

Mac 的 Kestrel Git 主線、GPU 主機的工具安裝目錄、每輪隔離副本及模型快照各自管理。上次建置使用傳入的來源封裝。不能由遠端目錄名稱推得 Git 分支或認定它可清除。

## 2. 在 Mac 查設定，不連線

使用管理員已配置的 OpenSSH 別名。連線參數由本機受管設定提供。下列命令只顯示連接埠、別名及是否有身分檔規則，不印帳號、IP 或檔案位置。

```sh
ssh -G rtx5000 | awk '
  $1 == "host" || $1 == "port" {print}
  $1 == "identityfile" {key=1}
  END {print "identityfile entries", key ? "present" : "missing"}'
ssh-keygen -F rtx5000 -l
```

12-24 本機 `ssh -G` 已核對別名對應、登入使用者、身分檔設定及連接埠。預設身分檔也可能出現在輸出，不能據此認定私鑰可用。已知主機可能以實際 HostName 或 HostKeyAlias 登記。查不到別名時，在管理端核對實際登記和可信指紋。不得把私鑰、完整設定、權重路徑、連線權杖放入 Git 或工單。

## 3. 獲准後由原管理員唯讀確認

先確認在受管網路，已由可信清冊核對 host key。第一次命令驗主機與系統，第二次查 GPU。指紋不符、逾時或拒絕登入就停止，切勿關閉 host key 驗證。

```sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 rtx5000 \
  'hostname && uname -srm && free -m && df -h "$HOME"'
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 rtx5000 \
  'nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,memory.used,memory.free,power.limit,temperature.gpu,utilization.gpu --format=csv'
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 rtx5000 \
  'nvidia-smi --query-compute-apps=pid,used_memory --format=csv'
```

預期為 x86_64、指定 72GB 型號、compute capability 12.0。核實後需要互動登入可用 `ssh -o StrictHostKeyChecking=yes rtx5000`。上述遠端命令本次未執行。若驅動不支援某個欄位，先查 `nvidia-smi --help-query-gpu`，把未取得項目列為待核。`nvidia-smi` 標頭所示 CUDA 能力不能替代該輪 nvcc 建置紀錄。

| 現象 | 檢查與處置 |
| --- | --- |
| 別名未套用、名稱無法解析或逾時 | 核對本機 Host 規則、管理網路和指定連接埠。不要猜 IP 或改用另一身分 |
| Host key 變更、`Permission denied` | 停止，由原管理員核對主機更換紀錄、指紋及帳號權限。保留舊紀錄 |
| GPU 型號不符、可用量不足、已有程序或鎖 | 記錄時間和差異，交回管理員。禁止停用別人的服務、清快取、改功率或搶鎖 |
| 找不到 `nvcc` 或套件版本不同 | 查該次隔離建置的編譯器與相依清單。登入 shell 的 PATH 可能不同 |

## 4. 受控驗證與停測紀錄

- 回到實測前，由 T-48 核對在途工作、排隊狀態、四把排他鎖、租約、隔離目錄、溫控與功率，再核對來源 SHA、二進位、七檔權重及輸入 ID。SSH 可登入或 GPU 使用率為零都不能取代這些條件。
- 配對需分列主機 RAM、獨顯預留與實占、尖峰、可用 KV、讀回與重置。L1 為已通過的實驗基準。L2 仍需明示 `KESTREL_SM120_GROUP=1` 才會進入候選分派，維持預設關閉。[逐層數據](native-sm120.md#逐層配對實測)
- T48-4339 在台北時間 23:31:02 停止。`8e315e1` 建置成功，權重未校驗完畢，測試退出碼為 `null`，沒有 GPU 推論或 A/B。當時專屬程序已排空、四鎖已釋放、Basalt 停服，裝置占用 17 MiB、使用率 0%。原機約 27 MiB 中止證據保留。這是當時的快照。
- 在受管收據庫以 `T48-4339-evidence` 查 `receipt.json`、`evidence/build.log`、`stop`、`post`。收據 SHA-256 為 `2ab256b61d5cb2b9ad8957f2891c02a3cce287d71fd7bf79286b8758645cfb74`。`4312`、`4321`、`4330` 各有對應的 `samples.csv`。交接保留失敗證據和設備端資源前後值，不能用 Mac 快照代替。
