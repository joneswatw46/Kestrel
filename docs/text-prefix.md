# 官方 Nano 95B 文字前五個子層及短上下文 attention

這是 TASK-005 的逐層檢查工具。它讀取[全量實驗](sm120.md)同一版官方權重的子集，以 token ID 驅動單路 SM120 計算。它輸出中間值，尚未涵蓋 tokenizer、長上下文稀疏選取、MoE、最終 logits 或生成。

## 1. 實作及設計自審

- 沿用 C++20 Checkpoint 的張量與來源檢查，按名稱核對 BF16 形狀。沿用可選的 KESTREL_SM120，預設建置不需 CUDA。驗證模式直接用原 BF16 矩陣乘 FP32 activation、FP32 累加。兩個 dense FFN 未套用 FP8 模擬，此處驗 BF16 參考算術，與官方量化執行的一致性另驗。
- 固定 token 後，先取 embedding 並複製到三路殘差。0、2、4 層分別保有三個歷史投影及 24 頭的 DeltaProduct 狀態。每個 token 先衰減一次，再依序更新三次。1、3 層使用上限 16 的 tanh 及平方 ReLU。每層都讀取、正規化並回寫三路殘差。
- 所有權重與工作區由單路實例持有。每筆新序列清空全部歷史和矩陣狀態。每次 trace 都同步回讀，故這條路徑不適合量測生成吞吐。輸出是模型中間值，只在本機比對，禁止上傳。
- 以首個分歧區分表示錯誤與狀態錯誤。embedding 需完全一致，後續每個值須有限且滿足絕對差 ≤ 0.0002 + 0.0002 × 參考絕對值。CPU 以 NumPy FP64 獨立讀取 header、轉換 BF16，採轉置狀態矩陣與向量外積。這可驗證兩份計算的一致性，仍需獨立官方模型對照以排除共同的語意錯誤。

## 2. 重播

沿用 [SM120 建置及七檔校驗](sm120.md)。需有 NumPy 的 Python，CHECKPOINT 指向可信任完整快照。僅使用已驗證的官方 revision，勿餵入稀疏檔案。測試不需網路。

```sh
cmake --build build/gpu -j 6
ctest --test-dir build/gpu --output-on-failure
OPENBLAS_NUM_THREADS=4 python3 -B tests/prefix.py build/gpu/kestrel-prefix "$CHECKPOINT"
build/gpu/kestrel-fd-test "$CHECKPOINT" layers.0.attention.wq.weight
```

直接使用 `kestrel-prefix CHECKPOINT ID [ID|reset ...]` 時，stdout 依 token、embedding 和第 0～4 層、三路、3072 維輸出連續 little-endian FP32。reset 只可置於兩段非空序列間。測試讀完整輸出檢查長度，遇到失敗應丟棄所有部分輸出。

## 3. 2026-12-20 實測

RTX PRO 5000 72GB、300 W、CUDA 13.2、Release、NumPy 2.5.3。輸入 1、42、42、1001、262143、0、17，重置後另跑 0、42，再重置重播原序列。主序列共 387,072 個值、另組 110,592 個值通過。重播逐位一致。六個無效 token 或空序列案例皆拒絕。CTest 5/5。

| 主序列 | 最大絕對誤差 |
| --- | ---: |
| embedding | 0 |
| 0 | 6.89247e-8 |
| 1 | 1.56074e-6 |
| 2 | 1.29416e-6 |
| 3 | 1.30882e-6 |
| 4 | 1.81520e-6 |

整卡獨立顯存每 100 ms 取樣，從 17 MiB 到取樣最高 2,234 MiB，退出後 17 MiB。只載入前五層與完整 embedding，未量 allocator 預留、主機峰值或可用 KV，不能外推整模容量。實測執行檔 SHA-256 為 `5700ed0328f5d4f5e7c2098164f6359231a1b10084e0e3b8c46869595f3f6d74`。

## 4. 可選第 5 層短上下文 attention

在執行檔的 CHECKPOINT 前加入 `--attention`，每個 token 會多輸出一列第 5 層 attention 寫回後的三路殘差。此時尚未套用 MoE。16 個 query heads 各 256 維，共用一個 KV head。按序寫入本位置，再以穩定 softmax 讀取從起點到本位置的因果前綴。reset 歸零游標，舊頁必須先覆寫才可讀取。每個位置的 FP32 KV payload 共 2,048 bytes，依本次最長序列配置。此數字只涵蓋單一 attention 子層的 K 和 V。

此模式用 BF16 原始投影與 FP32 KV。當可見位置數不超過設定的 top-k 2,048 時，可直接讀取全部可見位置。超出時在載入前拒絕，未驗證 FP8 KV、索引器排名或長文稀疏路徑。

```sh
OPENBLAS_NUM_THREADS=4 python3 -B tests/prefix.py build/gpu/kestrel-prefix "$CHECKPOINT" --attention
python3 -B tests/prefix.py build/gpu/kestrel-prefix "$CHECKPOINT" --boundary
```

同卡同權重實測，原模式仍通過。加上 attention 的主序列與對照序列共 580,608 個值通過，主序列第 5 層最大絕對差 1.47965e-6。2,048 個位置的實機測試驗完整輸出長度、有限值及重置後頭兩列逐位相同，未做全長 CPU 逐項比對。2,049 個位置遭拒絕。此版執行檔 SHA-256 為 `c7ee56680f3055a2e7e7b4c418b876989c3cacd9ec83e0bd06e00e663c2a3eac`。

## 5. 第一組 MoE 路由

在 CHECKPOINT 前使用 `--route` 單獨檢查第 5 層的專家選取。依 [Basalt 的模型執行順序](https://github.com/jesdga95/basalt/blob/a4cfc94f798402d9895a55a68fdd3fafcc6ec429/src/models/mistral5/session_forward.cpp)及官方張量，從第 4 層的輸出取 shortcut 殘差，在 attention 寫回前完成路由。每個 token 的二進位輸出依序為 512 個 FP32 logits、10 個 int32 專家 ID、10 個 FP32 權重。sigmoid 分數加 F32 bias 作排名，同分時較小 ID 優先。選定後用未加 bias 的分數歸一化至總和 3.16。此模式不會執行選中的專家或共享專家。

```sh
OPENBLAS_NUM_THREADS=4 python3 -B tests/prefix.py build/gpu/kestrel-prefix "$CHECKPOINT" --route
```

同卡固定 7 個 token，CPU FP64 以穩定排序對照 GPU 逐候選計算名次。3,584 個 logits 最大絕對差 9.994e-7，70 個名次全部一致，混合權重最大絕對差 1.473e-7 以內，重置重播逐位相同。兩個單變因負對照都能區分錯誤，改在 attention 寫回後取輸入時 6/7 個位置的有序名單改變，略去排名 bias 時 7/7 改變。這些數字只涵蓋該序列，不代表所有位置的專家集合都改變。

## 6. 所選 routed 專家

`--experts` 使用同一個 shortcut 輸入執行 768 維投影、所選十個 MXFP4 專家、加權正規化及 3072 維投影。[設計、重播與實測](moe-routed.md)另列；`--block` 接續驗證[共享專家與殘差整合](moe-block.md)的 BF16／FP32 參考路徑。

## 7. 可移交的反例

- [Basalt 的三路殘差與狀態](https://github.com/jesdga95/basalt/blob/a4cfc94f798402d9895a55a68fdd3fafcc6ec429/docs/models/mistral5.md)提供運算順序參照。Kestrel 兩組等長輸入 [1,42] 與 [0,42] 的末位置 embedding 相同，第一層最大絕對差達 0.00358741。用長度與末 token 判定前綴相等會出錯。
- TensorFold `3672034a76` 建構失敗清理的測法可用在索引與選讀兩階段。借用 [Hyperflare 開檔耗盡案例](https://github.com/NVIDIA/hyperflare-inference/commit/9710cadc3e351c947bfcaa06b69e1a068d91a7f1)，先驗檔案上限 8、16、32 都可列出 60,861 項。第一次用 shell 佔檔號，失敗發生在重導向，程式仍列完全部項目。改在測試程序內設軟上限 0，建構和選讀都得到 EMFILE。恢復後同一程序新舊物件讀回同一份 wq 位元。這不涵蓋系統級 ENFILE。
- [Hyperflare 的傳輸計時修正](https://github.com/NVIDIA/hyperflare-inference/commit/21a18ffb2ea8adff28a959a2c1f9054b59b1e345)區分等待與主動傳輸。[既有 A 路徑](results/t37-sm120.csv)首次與暖頁各一次，啟動由 30.402 秒降至 6.043 秒，H2D 呼叫總和則為 1.345 與 1.364 秒。這說明只看端到端無法斷定複製變快。尚未隔離 DMA 或量測複製排隊。
