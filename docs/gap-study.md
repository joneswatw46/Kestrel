# 現有引擎證據與專案缺口

研究日期 2026-12-20。以下寫出作為參照的靜態來源與既有實驗證據。本輪沒有重跑 GPU。三套引擎的紀錄使用不同模型、版本或設定，效能不能直接排名。

## 1. 可重用證據

| 引擎與來源 | 可重用的設計 | 實際差距與授權 |
| --- | --- | --- |
| [Basalt](https://github.com/jesdga95/basalt) | 讀本機 `Basalt-nemochonk-two-256k@39810ffd9` 的 `docs/models/mistral5.md`。原始 MXFP4 experts 可保持位元內容重排，tokenizer 與設定隨 pack，卡外 experts 有分段 staging。另查 `Basalt-t25-refresh@71873a1ad` 的 `tools/convert/exl3_checkpoint.py`、`tests/kernels/exl3_gpu_parity.cpp` 與取消 watchdog 測試。 | NemoChonk 參考 pack 含 vision 約 55.15 GiB，部分投影另外從 BF16 轉 MXFP8。須驗證 P0 保留 BF16 時的記憶體與速度。根授權 MIT，採用特定檔案前仍須查 `THIRD_PARTY_LICENSES`。 |
| [TensorFold](https://github.com/ashhart/TensorFold) | 本機 `TensorFold-archive-1214-143@05480f6475` 的 `archive/dsv41-1214/README.md` 記錄雙 Spark TP2 RoCE 的 EXL3 驗收、可核對的 CUDA 建置輸入與補丁。另看 `tf-10472-1219@f734bec0a5` 的 DeepSeek forward、MoE、KV 與傳輸分片，以及多槽排程修訂。 | 以固定版本做 DeepSeek EXL3 參考，釐清 Engram、router、KV 與 rank 的資料契約。Zig 主機端以行為和測例作參照。根授權 Apache-2.0，檢查 `NOTICE`、`LICENSES` 與個別權重條款。 |
| [Hyperflare](https://github.com/local-inference-lab/hyperflare-inference) | 本機 `hyperflare-inference@bfb4bde5` 的 `docs/model-preparation.md`、`helios/src/core/prepared_weights.rs`、`helios/src/offload/copy_gate.rs` 與 `helios/src/execution/watchdog.rs` 提供匯出產物重用、傳輸預算、失效清理的參考。 | DGX_Design 的 `profiles/test/glm53-flash-bullerwins-hyperflare-6555f939-dgx-twin/README.md` 有歷史 TP2 的文字、程式與圖片驗證，模型為 GLM，和本次 DeepSeek 目標不同。Rust 核心以產物和測例設計作參照。根授權 Apache-2.0，另有 `NOTICE`、PyTorch 衍生檔及獨立模型配方條款。 |

Basalt 歷史基線見 DGX-t32 的 `reports/t32-system-baseline-20261220.md`。同一張 RTX 卡、Basalt 0.9.0、NemoChonk MXFP4-MTP、FP8 KV、固定生成長度、零快取命中，歷史跨批中位數為單路總吞吐 321.93 tok/s、TTFT p95 56.66 ms，九請求總吞吐 512.17 tok/s、TTFT p95 1,729.48 ms。另有兩輪程式題 9/9 完成與多圖工具檢查 72/72。這些結果可用於設計負載與品質對照。要驗速度差異，適用於 Kestrel 的 dtype、KV 策略及 speculative 設定仍需重新配對。串流事件間隔與逐 token 延遲須各自報告。

所有引用為設計與測試方法的參考，本輪只提交自行撰寫的文件。日後挑選原始碼時逐檔記錄來源 commit、授權及通知要求。模型與 tokenizer 的條款另按實際 revision 核對。

## 2. NemoChonk 來源核對

首個原生模型確認為 `mistralai/NemoChonk-Nano-95B-A7B-Preview`，模型卡列 95.2B 總參數、6.7B 活躍參數。以已查閱的官方 revision 作為第一批來源基線。Basalt pack、GGUF 或第三方量化各是獨立衍生產物，速度與品質資料須標明產物及其來源 revision。見 [Mistral 模型卡](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)。

公開 95B 對照來源在 revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07` 含四個 consolidated Safetensors shards、索引、`params.json` 與 `tekken.json`。讀取四個 shard 的 header，確認含 U8、BF16、F32。U8 是儲存型別，須結合尺度和模型配置解讀。該版 `params.json` 同時標示專家 MXFP4 與 block-scaled FP8 E4M3 配置。Basalt 的 pack 過程另有數值轉換，須逐組比對欄位後才可判斷可重用的無損重排。以上只適用於查閱的 95B revision。見 [固定版本檔案清單](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)。

## 3. P0 缺口

| 缺口 | 目前證據 | 下一項驗證 |
| --- | --- | --- |
| 第一批 · SM120 NemoChonk 原生載入與容量 | [官方全量載入](sm120.md)包含視覺和 MTP 權重。 | 先驗文字生成及模型狀態，分列 host staging、卡外傳輸與裝置尖峰。 |
| 第一批 · [Vision](vision.md) 與長上下文 | [Basalt 0.10.0 Edge](https://github.com/joneswatw46/basalt-rtx5000-recipe/tree/1f25cbb728695d09d494bb9f5856be525d8a5e4d) 提供多圖工具功能對照。 | 官方權重與參考 pack 有別。Kestrel 須獨立驗收圖文品質、按需回收、文字回歸及六路混載，不能沿用對方的可用 KV 或速度。 |
| 第一批 · SM121 DeepSeek EXL3 TP2 | TensorFold 1.4.3 封存提供既有 1214 EXL3 2.9 bpw 候選、固定 revision 與歷史驗收，當前下載可取得性及模型授權仍待核對。 | 比對 packed layout、尺度、碼本與分片，再對齊固定 token 的 attention、router、Engram、logits。獨立驗證網路啟動、rank 錯誤退出與長上下文。 |
| 第二批 · 完整 BF16 與 NVFP4 覆蓋 | [SM120 NVFP4→BF16 CUTLASS 範例](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu) 提供算子起點。 | 分別選定現成權重，驗證各格式的完整模型載入、算子及端到端結果，並回歸第一批的混合精度路徑。 |
| 品質、效能與穩定性 | 有上游功能案例與異質歷史報告，Kestrel 尚未有實機數據。 | 先驗逐層分歧與失敗回收，再收集同權重、同工作集的三組引擎證據。若結果受 batch 影響，固定拓撲只改 batch，再固定 batch 只改 rank 或傳輸，定位第一個出現差異的張量。 |

## 4. 既有引擎實際省下哪些準備

| 觀察 | 對 Kestrel 的意義 |
| --- | --- |
| Basalt 的 `tools/convert/checkpoint_mistral5.py` 與 `src/models/mistral5/pack.cpp` 分別提供來源轉換與讀取內部 pack 的參照。模型文件記載原生 MXFP4 experts 可保持位元內容重排，但部分 BF16 投影另轉 MXFP8。`src/models/mistral5/prompt.cpp` 也把 host experts 提前分層搬入 GPU staging。 | 離線排列與執行時傳輸是不同變因。保留來源算術再比較重排效益，另外以相同資料排列測 staging，才能定位收益。 |
| Hyperflare `docs/model-preparation.md` 與 `heliopause/src/export/weight_reuse.rs` 顯示 runtime core 將權重、初始狀態、編譯 GPU 產物及 graph 分開，並依 TP size 產生。相容重匯出可重用已準備的 payload、略過讀數值權重並用 hardlink，載入、準備與 graph capture 仍會執行。 | 先驗按 rank 預分片能省多少掃描、讀取和複製。完整 graph 封裝會增加建置成本與相容性綁定，等分段數據顯示有需要再評估。 |

目前查閱的收據沒有同權重、同設備、同編碼的原生直讀和 pack 冷暖啟動對照。程式碼能說明省略的工序，實際改善仍待量測。
