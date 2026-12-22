# 架構與技術選型

## 1. 語言與工具

| 選擇 | 用途與取捨 |
| --- | --- |
| C++20 | 張量與裝置資源所有權、載入器、模型執行、排程與傳輸。以 RAII 管理 streams、events、buffers、檔案映射與通訊資源。CPU 和 GPU 路徑可共享型別。C++20 由兩種目標環境的編譯矩陣實證。 |
| CUDA C++ | `.cu` 實作 GPU 運算及 dispatch。優先評估 cuBLAS/cuBLASLt 的 BF16 參考路徑與 CUTLASS 的 block-scaled GEMM，先驗實際形狀、精度及工作區需求，再決定專用 kernel。 |
| C ABI | 有第一個外部消費端時再定版。以 opaque handle、版本與大小欄位、明確 ownership、錯誤碼和呼叫執行緒契約跨界。例外、STL 容器和 CUDA 資源都由 C++ 內部管理。 |
| CMake + CTest | C++/CUDA 共用建置入口。Linux x86_64 與 aarch64 各自鎖定 nvcc、host compiler、driver、CMake、依賴版本與 CUDA target。CPU 測試可在無 GPU 環境執行。 |
| Python | 權重 metadata 探勘、fixture、獨立參考、逐層比較和 benchmark 驅動。P0 C++ CLI 直接連核心，Python 可從外部呼叫 CLI。 |

純 C 能做介面與低階控制。這個專案需要大量具明確生命週期的資源，也需要直接使用 CUDA C++ 與 CUTLASS 的型別和模板，主機端採 C++ 可減少跨語言層和手動清理。Zig 或 Rust 主機端同樣可接 CUDA，代價是增加建置及 FFI 邊界。Python 可縮短探索時間，保留在測試與離線工具層。相關文件見 [NVIDIA nvcc](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)、[CUTLASS](https://docs.nvidia.com/cutlass/4.3.0/overview.html) 與 [CMake CUDA_ARCHITECTURES](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html)。

## 2. 執行邊界

1. **權重與模型描述**。讀設定、權重索引、tokenizer、模板與版本清單，解析每個 tensor 的格式、尺度、形狀、軸序和分片。完整檢查後才分配 GPU 資源。轉換產物帶輸入 revision、工具與輸出雜湊。
2. **模型與運算**。模型各自描述 forward。格式解碼、GEMM、attention 和 sampling 共用可驗證的介面。第一條可判讀路徑使用 BF16 參考、小 fixture、固定 token，然後接入實際格式的通用及特化路徑。明確記錄每個算子的權重、activation、累加精度及回退路徑，模型 pack 遇到未支援格式時回傳錯誤。
3. **執行與狀態**。先完成單請求 prefill、decode 及重置，再加入多槽、KV/模型狀態預算與取消。SM120 需要分開量測 GPU 駐留、host RAM、傳輸和工作區。優先維持單卡可測。
4. **Vision（P0 第一批，SM120）**。先建立可回歸的文字生成基線，再由 C++ 前處理產生逐圖網格與序列位置，原生 CUDA Vision Encoder 和投影提供對應的 embedding。圖文共用文字 prefill、KV Cache、MTP 與排程。Dynamic Vision 的載入、暫存與釋放都受同一份顯存預算約束。見[資料契約與生命週期](vision.md)及[驗收計畫](validation-plan.md)。
5. **TP2 預留**。模型描述分片與同步點，共用核心負責驗證與執行。V1 只驗收至第三階段的 RTX5000 SM120 TP1。凍結基線後，另驗多路服務與[服務交接](validation-plan.md#v1-後的服務交接)，兩者皆通過才在單台 Spark 移植 SM121。單機通過後才接雙機通訊與 DeepSeek。見 [NCCL Communicators](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)。

第一批讓 NemoChonk Nano 95B 直接讀取 Mistral 官方 checkpoint。載入器依參數、索引與 tensor header 解析各組編碼，保留 packed values、scale 與未量化 tensor 的數值。來源含 block-scaled FP8 的部分採用該模型所需的原生運算或驗證過的解碼運算。大型 EXL3 模型另以固定版本的既有 checkpoint 驗證載入與 TP2。BF16 參考及必要混合精度隨第一批交付，完整 BF16、NVFP4 權重支援列第二批。

推測解碼沿用上述執行邊界。模型宣告支援的草稿來源、目標批次與可回復狀態，排程依請求的解碼策略、餘額和實測收益選路。共用層只處理候選前綴與提交範圍。見[單路批次與回退契約](speculative.md)。

## 3. 權重載入與準備產物

啟動時先讀來源與 adapter 描述，核對版本、投影、形狀與精度，再依裝置和可用記憶體篩除不可行配置。手動值優先，未指定的參數才採用相容設定或執行短測。每次啟動重查容量。首版只調整前五層的上傳分塊，詳見[原型與實測](startup-lora.md)。

LoRA 以獨立權重分支疊加，不改寫基座。整模接入時以基座及 adapter 內容識別隔離請求、KV、Delta 狀態和可重用前綴。切換前先驗證再發布，舊請求結束後才釋放舊權重。兩版同時存在時須計入雙份增量，容量不足時保留原設定。共享記憶體平台另算統一預算，不能把主機與 GPU 的可用量相加。

1. **原生直讀**。以來源索引與 shard header 建立 tensor 位置表，按 rank 和張量需求讀取，記錄映射、I/O、讀取與裝置傳輸。允許測試分批 staging 或重疊 I/O 與傳輸，維持記憶體預算。
2. **索引快取**。若啟動反覆花在 metadata 解析與映射規劃，先快取位置、tensor 規格和分片計畫。來源內容仍由原始 shards 提供。
3. **無損重排或 TP2 預分片**。量到重複重排、跨 rank 重讀或資料複製成本後，再針對熱點準備對齊、連續或按 rank 分片的產物。重排可逆，須保留量化位元、尺度、分組順序對應和未量化 tensor，避免重算量化參數。

準備產物由來源重建。快取鍵納入來源 revision 與 shard 內容識別、索引與設定、載入器及佈局版本、TP size/rank/分片規則，以及實際影響佈局時的硬體目標。建置時用暫存路徑，完整校驗後原子發布。啟動時驗證 manifest 與來源身分，遇到缺檔、失效或兩 rank 的 generation 不同時回到原生載入或協調重建。若不可避免要整檔重驗，時間納入啟動量測。P0 先以本機可重建產物管理，不把快取當作模型發行格式。

SM120 與 SM121 初期各自保留建置驗證。CUDA 目標有 baseline、family-specific（`f`）與 architecture-specific（`a`）層級。共享 family target 前先驗證工具鏈與實際指令，逐環境檢查 fatbin 和執行時 dispatch。見 [NVIDIA Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/) 與 [Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)。

## 4. 共用核心與 TP2 契約

第三階段凍結引擎提交、建置與驅動、實際 kernel、模型與 tokenizer 雜湊、模板、精度、KV 與工作區配置、測資、門檻、原始量測和復原步驟。後續平台各自保留建置及調參結果，與這份 V1 參考配對。變更影響數值、工作負載或容量時先標記差異，再重驗受影響的項目，保留原基線。平台預留介面不授予設備或服務操作權。

沿用權重索引、模型 forward、逐層對照、槽位與提交／回復流程。模型決定數學和切分，平台實作只負責 kernel、資源預算與通訊。這樣可沿用相同參考輸出，也避免在 RTX5000 引入跨機初始化成本。以下為內部設計，保留 CLI 與權重格式，未承諾 TP2 已可用。

| 邊界 | SM120 與單機 SM121 的 TP1 行為 | 雙機 SM121 擴充點 |
| --- | --- | --- |
| 執行環境 | 預設 `rank=0, world_size=1`。不建立 communicator、不連網、不依賴 NCCL。未支援的拓撲在載入前拒絕。 | 每台一張 GPU，`world_size=2`，rank 0、1 各一次。初始化先核對模型 revision、佈局、精度與分片計畫，任一不符共同退出。 |
| Kernel 選擇 | 按實際 SM、算子、dtype／累加精度、局部 shape、stride、對齊與工作區上限選擇，記錄實際 dispatch。只可回退至通過同精度驗證的路徑，否則報錯。 | 按 rank 的局部形狀重選，SM121 獨立建置與調校，禁止套用未驗的 SM120 kernel 或校準值。 |
| 記憶體 | 依同時存活期間核算駐留權重、staging、Vision、LoRA、KV、Delta、MTP、graph、工作區與安全餘額。RTX 的 host RAM 與獨立 VRAM 分帳，Spark 的 CPU/GPU 共用同一預算。 | 每 rank 計本地分片、完整副本、合併暫存及通訊緩衝。按最緊的 rank 限制接單，任一不足在發布計畫前撤回，保留舊請求。 |
| 權重與 tensor layout | 每個 tensor 指定全域／局部 shape、軸序、stride、dtype、打包群組、尺度或碼本、複製或切分軸、起點與長度。TP1 覆蓋完整區間，來源 shard 與 TP 切分各自記錄。 | 按可逆群組邊界切分，尺度隨資料對應。檢查無缺口、無重疊、副本相同，無合法切點時明確拒絕。KV、混合狀態、router 與專家各自宣告所有權，不按檔案數推算分片。 |
| 同步與提交 | AllReduce(sum) 與 AllGather 都是恆等操作，保持值、形狀、順序與原 stream 相依，不複製或等待其他 rank。 | 切輸入維的局部乘積用 AllReduce 求和，偏置和殘差只加一次。切輸出維時，消費者需要完整張量才按 rank 沿指定軸 AllGather。核對步號、層、操作次序、型別及長度，兩端成功才提交同一前綴。 |

TP2 先用可在 TP1 重播的小例驗證上述介面。正常取消時兩端在相同提交邊界停止該請求，作廢未提交輸出，排空並回收對應槽位，其他請求仍須通過獨立重播。逾時或 rank 失聯時停止新提交，存活端在預定期限內中止通訊並清理。重建後由最後一致前綴重播，核對 KV、Delta、草稿及輸出無重複。不得靜默改走單機或其他傳輸並列為 RoCE 通過。

## 5. 自用版與 FP8 KV

SPEC-010 補充六階段中的單卡範圍。以個人自製 Basalt 配方的實際工作負載驗證替代能力。優先完成原生 Nano、SM120 調校、單路長文、工具與串流。保留單人多請求隔離，暫不做通用多租戶管理。未使用的模型按需排入，既有格式和平台驗收不變。

| KV 儲存 | 契約 |
| --- | --- |
| FP8 | 正式主幹預設。啟動與逐請求收據記錄實際格式、尺度、頁布局及 kernel，禁止靜默升降精度。 |
| FP16／BF16 | 同權重品質對照、明確選用的相容備援。切換前重算容量、清除不相容頁並重播。備援成績獨立列示。 |
| FP32／FP64 | 僅離線比對與除錯，保留現有 CLI、高精度累加、softmax、logits、獨立數值參考及失敗重播。正式服務不提供此 KV 選項。 |
| FP4 | 延後，待實測容量與品質有需求再評估。 |

此表限定 KV 儲存，權重格式、投影算術及 Delta 狀態分別記錄。現有 [同程序驗證入口](sm120.md#同程序原生全載與生成)與 FP8 投影通過都不能證明 FP8 KV 已完成。草稿沿用[來源模型的獨立設定](vision.md)，其 `fp8_kv_cache=false`，不得將主幹配置套到草稿。MTP 的正式備援只用經驗證的半精度 KV，驗收不足時維持一般解碼。

### 與核心並行的離線驗證

TASK-030 和 031 只依賴 016 已驗的序列及終止契約。030 將一頁依序分成八層共用的 K、V、DSA key 和三組對應的 FP32 尺度區，各區內先按層再按位置。每個向量獨立量化，拒絕錯誤時不發布部分向量。031 由每請求獨立的 `ChatResponse` 將完整 UTF-8 片段、工具 ID、名稱及交錯參數編為 JSON 或 SSE。正常終止前驗證參數物件，長度截斷不標記工具完成，取消後不可再送資料。回應不執行工具。019 與各自的離線工作都通過後，027 接入實際頁池和 CUDA，028 接入相同生成器、斷線回收及 HTTP。

### 分頁與長文

TASK-027 沿用同一份原生權重。主幹 K、V 分開，候選為 E4M3，每層每位置每向量一個 FP32 反量化尺度。以最大絕對值除以格式最大有限值定尺度，全零用 1，先驗有限性，再按最近偶數捨入並檢查飽和。無效尺度、非有限輸入或超出預定誤差時拒絕提交並保留首個分歧，回到精度對照。頁鍵含權重、adapter、層、槽世代、格式與尺度版本。資料、尺度、索引鍵及 Delta 更新一起提交，取消或拒絕時回到最後一致位置，等待讀者完成才回收。重置、換圖與槽位重用不得讀到舊世代。

現有 [驗證路徑](../bench/text.cuh) 的 2,048 為短序列邊界。正式路徑必須分開管理可尋址長度與 DSA top-k。分塊 prefill 跨頁保留位置，長文按同版索引分數、遮罩及排序選取歷史位置，與獨立參考對照選中位置、逐層結果和生成。top-k 不授權截斷 256K 或丟棄其餘可尋址歷史。

### 容量計算

依 `8b1fcd46` 的 [四份 header](../tests/official.py)、[層映射](../tests/hybrid_map.py)及 params，72 階段中有 32 個 Delta、8 個 attention、28 個 MoE、4 個 dense。每個 attention 的 16 個 query 頭只共用 1 個 256 維 KV 頭。每路 262,144 個位置的主幹純 KV 為 `262144 × 8 × 2 × 1 × 256 × 1 B = 1 GiB`。每層 indexer 的 wk 為 128 × 3072，4 個查詢頭共用一個索引鍵。以下為設計試算，尚未量測正式配置。

| 每路滿長度項目 | 計算 | MiB |
| --- | --- | ---: |
| FP8 K、V | 4,096 B／位置 | 1,024 |
| K、V 尺度 | 8 × 2 × 4 B／位置 | 16 |
| DSA 索引鍵與尺度 | 8 × (128 + 4) B／位置 | 264 |
| 頁表 | 每 16 位置一頁，八層共用一個 32-bit 實體頁號 | 0.0625 |
| Delta 狀態 | 32 × 247,296 × 8 B，沿用現有雙精度原型計帳 | 60.375 |
| 其他單列暫存 | [現有預算測例](../tests/tp1.cpp) 的 136,757,280 B 扣去原 2,048 位置雙精度 KV 和 Delta，含路由、MoE 與讀出 | 6.047 |

每頁資料、尺度、索引分區按 256 B 對齊，八層合併存放各區，合計 83,456 B，整除 256。長度 L 取 `ceil(L/16)` 頁，另將頁表向上對齊。滿長度沒有尾頁浪費。依[駐留布局](../bench/resident_layout.hpp)將 60,861 個張量按分片和位移排序，每個起點對齊 4 B，63,283,851,710 B 加 490 B 得 63,283,852,200 B。全卡另保留 256 MiB 一次。

| 同時滿載路數 | 純 FP8 KV（GiB） | 權重之外的上述估算含對齊差額與預留（GiB） | 以舊上傳後餘額推算尚餘（GiB） |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 1.588 | 10.245 |
| 2 | 2 | 2.927 | 8.906 |
| 4 | 4 | 5.603 | 6.230 |
| 6 | 6 | 8.280 | 3.553 |

起點是[舊版實測](sm120.md)權重上傳後 11.833 GiB，已扣權重，不再重扣。以六路為例，若每路另開一層半精度草稿 KV 及 FP8 索引鍵與尺度，再扣 `6 × (256 + 33) MiB`，只餘約 1.859 GiB。尚須量分塊 prefill、索引選擇、回退快照、Vision、LoRA、草稿工作區、CUDA 配置碎片及其他同時存活峰值。實測用同版可用量、頁池實占與峰值逐項替換估算，已在池內的配置只計一次。超出預算先拒絕新請求並重播舊槽，六路門檻維持未通過。
