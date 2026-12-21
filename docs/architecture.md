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
5. **TP2**。模型提供各 tensor 與狀態的 replication 或 sharding 規則。以一 rank 一 GPU 驗證兩台 SM121 的 NCCL 初始化、rank 佈局、collective 順序、逾時與雙 rank 清理。先比對簡化 fixture 的單卡與 TP2 結果，再接 DeepSeek。見 [NCCL Communicators](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)。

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
