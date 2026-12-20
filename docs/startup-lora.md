# 啟動自動設定與單一 LoRA

## 1. 可以重播的原型

目前只支援 Linux 獨立顯存 SM120，使用官方 NemoChonk Nano 95B 固定版本，輸出 token 經第 0 至 4 層的 FP32 軌跡。原有命令和精度不變。新選項限一般前綴模式，不能與 `--attention`、`--route`、`--experts`、`--block` 或 `--shared-fp8` 組合。

依 [SM120 建置及七檔 SHA-256 檢查](sm120.md)準備可信任、不可變的本機快照，另需 NumPy 作參考。新選項再核對 params 和索引摘要，無法取代完整來源驗證。以私有目錄儲存設定檔，stdout 是二進位輸出，診斷走 stderr。

```sh
umask 077
export OPENBLAS_NUM_THREADS=4
python3 -B tests/lora.py build/gpu/kestrel-prefix "$CHECKPOINT"
python3 -B tests/startup.py build/gpu/kestrel-prefix "$CHECKPOINT"
build/gpu/kestrel-prefix --auto build/profiles "$CHECKPOINT" 1 42 17 >build/base.f32
build/gpu/kestrel-inspect "$ADAPTER" lora
build/gpu/kestrel-prefix --auto build/profiles --lora "$ADAPTER" "$CHECKPOINT" 1 42 17 >build/adapted.f32
```

兩支測試自行建立合成 adapter。最後兩個命令需要另備符合下列契約的目錄。

## 2. 啟動時做哪些決定

1. 驗證模型與選用的 adapter。讀 GPU 型號、UUID、SM、driver API、總量、當下可用顯存與 Linux MemAvailable。顯存預算包含 embedding、第 0 至 4 層 BF16 權重、按序列容量估算的工作區、LoRA 和安全餘額。預設 `--reserve-mib 256` 是保留目標，沒有實際配置這塊記憶體。主機 RAM 另檢查 staging，讀值時已解析 adapter。主機可用量無法保證容器額度或後續分配成功。
2. 手動 `--chunk-mib 4|16|64` 優先，略過短測及設定檔讀寫。只有 `--lora` 或 `--reserve-mib` 時用 4 MiB。指定 `--auto DIR` 才啟用短測和重用。每次從 embedding 同一位置讀 64 MiB，經 pageable RAM 傳至 GPU 並同步。各暖身一次，再輪轉順序各測三次，取中位數在最佳值 5% 內的最小分塊。量測不含配置時間，暖頁可能有利。短測緩衝在正式載入前釋放。
3. `.kprofile` 只保存識別摘要、分塊與校驗資訊。鍵涵蓋版本、裝置、CUDA、執行檔路徑及檔案屬性、來源位置及檔案身分、保留量、解碼後 A/B 與倍率。缺檔、誤損或不匹配會重測，原子發布失敗會警告。命中仍檢查當前容量。檔案身分不能偵測所有硬體負載或儲存效能變動，可指定新目錄重新量測。
4. 配置前再查可用量，預算不足回報需求、可用與缺少的 bytes。可釋放資源或自行調整保留量。配置後再查餘額，避免忽略對齊與其他配置成本。若不足就中止，不自行移除 adapter 或更改精度。

## 3. LoRA 的支援邊界

`adapter_config.json` 取 PEFT 欄位子集。以下為合成樣本設定。

```json
{
  "peft_type": "LORA",
  "base_model_name_or_path": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
  "revision": "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07",
  "r": 3, "lora_alpha": 6, "bias": "none",
  "target_modules": ["layers.0.attention.wq"]
}
```

`adapter_model.safetensors` 只接受一對同為 BF16 或同為 F32 的有限矩陣。鍵前綴為 `base_model.model.layers.0.attention.wq.`，後接 `lora_A.weight` 的形狀為 [r, 3072]，`lora_B.weight` 為 [3072, r]。r 限 1 到 256，alpha/r 必須為正且可由有限 FP32 表示。拒絕不符的模型、版本、形狀、型別、資料區間，以及啟用 DoRA、rsLoRA、額外偏置和分層 rank 等變體。

`kestrel-inspect` 只檢查格式。CUDA 在第 0 層 query 投影後、卷積前加入 `(alpha/r) B(Ax)`，保留基座。主機保留解碼後的 A/B，裝置額外配置 FP32 的 A、B 和長度 r 暫存，共 `4 × (6144r + r)` bytes。重置清除序列狀態並保留當前 adapter。停用回歸以新程序省略 `--lora` 驗證，尚未提供程序內熱切換。

## 4. 2026-12-20 實測

RTX PRO 5000 72GB Blackwell、CUDA 13.2 Release、SM120、driver API 13020，隔離測試 `basalt-y9oifttv`。固定 token 1、42、17。實際使用官方基座的前綴，A/B 為合成 rank 3，沒有使用訓練成果。

| 64 MiB 讀取與上傳中位數 | 4 MiB | 16 MiB | 64 MiB | 選擇 |
| --- | ---: | ---: | ---: | ---: |
| 基座 | 4.637 ms | 5.098 ms | 8.215 ms | 4 MiB |
| 加 LoRA | 4.686 ms | 5.118 ms | 8.891 ms | 4 MiB |

- 顯存實測共 76,368,052,224 bytes，配置前後可用量分別為 75,991,547,904 和 73,693,069,312 bytes，兩組讀值相同。預算中的權重 2,282,868,090、工作區 3,111,296、LoRA 0 或 73,740 bytes。取樣差值包含配置粒度，無法用來推斷 LoRA 零成本、整模 KV 容量或峰值。
- 快取命中、破損重建、保留量及倍率變更、手動覆寫與三種分塊均通過逐位比對。要求保留 1,000,000 MiB、重複選項及不支援的分塊均被拒絕，沒有產生二進位輸出。
- 兩種資料型別分別比對 165,888 項，獨立 NumPy 參考先以 FP64 合成稠密權重。最大絕對誤差 1.108×10⁻⁶，沿用 atol 和 rtol 各 0.0002。與未啟用相差最大 0.04904。重置重播與停用回歸各自逐位一致。
- 初版在 Linux Release 的 JSON 迭代發生崩潰，改為具名物件持有迭代範圍。修正後格式正例 2 個、負例 19 個通過，RTX5000 CTest 6/6，Mac Release 及 ASan/UBSan 各 4/4。

完整生成、真實 adapter 品質、TTFT 及出字穩定性留在[整模驗收](validation-plan.md)。
