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

## 2. P0 缺口

| 缺口 | 目前證據 | 下一項驗證 |
| --- | --- | --- |
| SM120 NemoChonk 權重與容量 | [官方權重卡](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) 標示 MXFP4。Basalt 歷史配置的 pack 與 KV 運算策略超出 Kestrel 的參考配置。 | 列出原始 tensor 逐組 dtype。先用 MXFP4 experts、BF16 投影與最小文字上下文，加總 weights、KV、DeltaProduct state、workspace、staging 與峰值。測量 host offload 的冷、熱傳輸成本。Vision 和長上下文獨立驗證。 |
| SM121 DeepSeek EXL3 TP2 | TensorFold 1.4.3 封存提供既有 1214 EXL3 2.9 bpw 候選、固定 revision 與歷史驗收，當前下載可取得性及模型授權仍待核對。 | 比對 packed layout、尺度、碼本與分片，再對齊固定 token 的 attention、router、Engram、logits。獨立驗證網路啟動、rank 錯誤退出與長上下文。 |
| NVFP4 與 BF16 覆蓋 | [SM120 NVFP4→BF16 CUTLASS 範例](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu) 提供算子起點。 | 先用小 fixture 對齊 BF16 參考，分開檢查各格式的 scale、tail block 與輸出，然後驗證兩種 SM 的 kernel 選派。適合端到端的現成 NVFP4 權重仍待選定。 |
| 品質、效能與穩定性 | 有上游功能案例與異質歷史報告，Kestrel 尚未有實機數據。 | 先驗逐層分歧與失敗回收，再收集同權重、同工作集的三組引擎證據。若結果受 batch 影響，固定拓撲只改 batch，再固定 batch 只改 rank 或傳輸，定位第一個出現差異的張量。 |
