# 雙 DGX Spark 環境與連線

**Mac 分別透過管理網路連到兩台 Spark，兩台之間另以高速直連傳輸推論資料。** 管理 SSH 成功只證明管理路徑可用。Kestrel 尚未通過 SM121 TP1 或 RoCE TP2。2026-12-24 僅離線複核 Mac 設定、DGX_Design 配方與 T-27 歷史紀錄，未登入任一節點。

## 1. 節點對照

| 項目 | DGX1 | DGX2 |
| --- | --- | --- |
| Mac 受管 SSH 別名 | `spark-dgx1.local`，22 | `spark-dgx2.local`，22 |
| 平台 | Linux aarch64，NVIDIA GB10，Blackwell SM121 | Linux aarch64，NVIDIA GB10，Blackwell SM121 |
| 記憶體 | 本機 128 GB 統一記憶體 | 本機 128 GB 統一記憶體 |
| 現役配方的歷史角色 | rank 0，入口與協調端 | rank 1，工作端 |
| 要額外核對 | 入口路由、協調端、rank 0 實際程序與通訊資源 | rank 1 一致性、同伴連線、獨立記憶體及設備收據 |
| Kestrel 驗收 | 單機先驗 TP1，雙機另驗 rank 0 | 雙機獨立驗 rank 1，不能複用第一台的驗收 |

兩台由雙 DGX 原管理員 T-27 管理。現有服務的版本、程序和鎖都要逐機讀回。硬體資料依 DGX_Design 的 `README.md`、`docs/dual-spark-onboarding.md`。角色與路徑核對 `dual-spark/start-dual.sh`、`profiles/prod/qwen38-fp4local-ablit-tensorfold-dgx-twin/launch.py` 及 12-23 T-27 紀錄。這些檔案只作查證，啟動和清理腳本可能改變在跑服務。

舊版 `docs/dgx-ssh-access.md` 沿用最初的 NVIDIA Sync 名稱，這台 Mac 的舊名與現用別名展開後使用者不同。下文沿用 12-24 已核對的兩條 Host 規則。不要從舊清單抄 IP、帳號或金鑰設定。目前 OS 版本、驅動、CUDA、NCCL、韌體、可用容量、實際連通狀態待兩台分開核驗。

## 2. 本機檢查，不登入

```sh
for node in spark-dgx1.local spark-dgx2.local
do
  ssh -G "$node" | awk '
    $1 == "host" || $1 == "port" {print}
    $1 == "identityfile" {key=1}
    END {print "identityfile entries", key ? "present" : "missing"}'
done
```

`ssh -G` 不發送登入要求。本機已核對兩名各自映射、使用者、指定金鑰規則與連接埠。預設身分檔也可出現在結果，並不證明憑證有效。首次使用先向管理員核對兩台各自的可信主機指紋。若別名未套用，先核對受管設定及所在網段的名稱解析，勿改猜別名或放寬驗證。

## 3. 獲准後由管理員連線

### 逐台識別與資源查詢

從 Mac 執行。遠端部分未在這一輪執行。任一端失敗即停止該次檢查，保留節點名、時間與經遮蔽的錯誤。

```sh
for node in spark-dgx1.local spark-dgx2.local
do
  printf '%s\n' "$node"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 "$node" \
    'hostname && uname -srm && free -h && df -h "$HOME" && nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv' || break
done
```

需要互動登入時分別執行 `ssh -o StrictHostKeyChecking=yes spark-dgx1.local` 或 `ssh -o StrictHostKeyChecking=yes spark-dgx2.local`。預期兩台為不同主機、GB10、compute capability 12.1、aarch64。若結果重複或硬體不符，先查名稱對應與受管清冊。指紋不同時保持原紀錄，交原管理員查證。

### 每個節點的資料網路

以下在**兩台各自的登入環境**唯讀執行。介面名稱和 HCA 以現機為準。工具不存在或無權讀取時，記下缺項，勿安裝套件或改設定。

```sh
ip -br link
ip -s link show
rdma link show
ibv_devinfo -l
grep -E '^(MemTotal|MemAvailable|SwapFree):' /proc/meminfo
```

既有雙介面配方曾選 `enp1s0f1np1`、`enP2p1s0f1np1` 及 `rocep1s0f1`、`roceP2p1s0f1`。逐端確認實際網卡對應、carrier、速率、MTU、GID 與錯誤計數。管理網和 RoCE 網分開記。舊報告中的 MTU、GID 或 master port 不能直接當作新任務設定。

| 現象 | 如何判讀 |
| --- | --- |
| 只有一台 SSH 成功 | 兩條管理路徑分開檢查。只保留已核對的節點結果，不透過另一台繞過權限 |
| 兩台皆可登入，但 RDMA 裝置缺少或介面未就緒 | 記錄兩端差異。沒有核實資料面，停止在連線檢查 |
| 可見裝置，通訊記錄顯示 Socket | 先分清 bootstrap 與張量傳輸。核對兩端 NCCL transport 記錄及介面計數增量，未證明 RoCE 時不宣稱通過 |
| `nvidia-smi` 未提供獨立顯存數字 | 按統一記憶體看 `MemAvailable`、程序、容器限制和裝置配置，不把 CPU 與 GPU 餘額相加 |
| 既有服務、在途工作或鎖未核實 | 原狀保留。禁用清理、重啟、重設網路、取鎖或釋放其他程序資源的操作 |

## 4. Kestrel 進場與退場條件

1. **服務先交接。** TASK-022 先完成 V1 凍結。TASK-033 另驗 RTX 多路穩定、qwen27 實際接手、qwen38 佇列與在途排空、兩台租約釋放及回復能力。任何一項缺件都維持原服務。現役 TensorFold 的 TP2 數字不能當成 Kestrel 實績。
2. **先單機。** TASK-023 核實工具鏈與 SM121 實際分派、同來源權重、逐層數值、固定生成、重置及共享記憶體高水位。倉庫目前的 `120-real` 目標不足以證明 SM121 可用。
3. **再雙機。** TASK-024 先用可獨立驗算的小例核對 rank、world、切分維度、AllReduce、AllGather、重組、順序、失聯退出與重建。須有兩端實際 RoCE 傳輸證據。TASK-025 再驗完整 DeepSeek EXL3。TASK-026 用同一候選完成三配置回歸。[工程相依](validation-plan.md#里程碑與相依)
4. **逐機記帳。** 分列兩端來源 SHA、分發摘要、工作樹或無 Git 的副本、責任人、鎖與租約、磁碟、可用記憶體、尖峰、預留、常駐、可用 KV、通訊緩衝、請求和殘留。資料可能複製到每個 rank，不能把兩台記憶體當成單一可配置空間。固定上下文測併發、固定併發測每路上下文，以最先受限的一端判讀。
5. **保留原機證據。** T-27 在 12-23 的紀錄中保留了兩端正式程序和鎖，DGX2 獨立完整收據仍有缺項。歷史分發目錄沒有 `.git`，無法據此判定 Kestrel 遠端工作樹是否存在。Mac 端整合不會授權刪除遠端目錄或變更服務。
