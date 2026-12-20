# TASK-005 固定 token 文字讀出

## 依據與設計審查

接續 [72 階段數值基準](hybrid-forward.md)，沿用固定官方快照、原生 SM120、共用 CUDA 執行順序及單路狀態。輸出投影與 embedding 不共用，兩者各為 262144 × 3072 BF16。末端讀出依三個 sigmoid 係數組合殘差，經 RMSNorm、BF16 輸出投影取得 FP32 logits。固定版本未設定 soft cap。全詞表比較可區分權重用錯、詞序錯位及 argmax 碰巧相同。

核對 [params.json](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/params.json)、固定提交的[設定轉換](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/transformers_utils/configs/mistral.py#L228)、[讀出](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/wide_residual.py#L433)、[GDP](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/gdp.py#L792)、[MoE](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py#L304)和[輸出端](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/model.py#L1059)。新文字路徑使用已核對 SHA-256 的文字 ε = 1e-5。Q/K 的 L2 單位化和舊 CLI 模式維持原值。CPU 另讀設定，原基準和官方參數兩者都須驗證，禁止以裝置輸出餵回參考層。

## 驗證範圍

八段 30 位置及生成後追加的位置全部從 embedding 起算，核對逐層、shared、末端隱藏向量和每一個 logit，維持 `atol=rtol=2e-4`。每個位置的第一名 token 必須相同，並檢查重置逐位一致。另以錯誤 ε 及錯用 embedding 作負對照。固定長度 greedy 回饋上一位置選出的 ID，分數相同時取最小 ID。一次最多處理 2048 個輸入位置，含實際送回模型的生成 ID。

這是短序列數值驗證，未覆蓋 tokenizer、模板、依停止詞結束、取消、長上下文或併發。官方設定的短因果運算仍須與官方執行器的實際 dtype 和 KV 格式另行對照。

## 使用與重播

依 [SM120 實驗](sm120.md)核對七份 SHA-256，使用隔離 SM120、CUDA 13.2 Release 與 NumPy。輸出留在設備內。下列 `--greedy 3` 每段只印三個生成 ID，以空格分隔，換行結束一段。讀入 `reset` 後清除前段的狀態。若程序傳回非零退出碼，丟棄該次輸出。

```sh
build/gpu/kestrel-prefix --greedy 3 "$CHECKPOINT" 1 42 reset 0 42 reset 1 42
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -B tests/text_logits.py build/gpu/kestrel-prefix "$CHECKPOINT"
```

測試在同一執行檔呼叫 `--logits CHECKPOINT ID [ID|reset ...]`。每個位置依序寫出 247 × 3072 個前綴值、3072 個末端隱藏值和 262144 個 logits，均為小端 FP32。重置不寫出資料。驗證版保留高精度狀態，這些 FP32 列僅作觀察。CPU 以 4096 列為一組展開 BF16 輸出矩陣，使用 FP64 計算，再依 FP32 分數決定第一名。

每段生成的前兩個 ID 接回原提示作為待驗序列，逐位置從首個提示 token 開始獨立運算。第一個生成 ID 要等於提示末端的參考第一名，後兩個分別核對追加一個、兩個 ID 時的下一詞。這樣只要第一個錯誤出現就會被比對攔下。另驗相同提示經其他提示隔開後再生成相同 ID。

## 固定 token 實測

2026-12-21，官方快照 `8b1fcd46`、RTX PRO 5000 72 GB、300 W、CUDA 13.2 Release。八段 30 位置與兩段生成歷史共 38 位置，逐層、末端及重置通過。末端隱藏向量最大絕對差 3.38414938e-6，9,961,472 個 logits 最大絕對差 9.49317549e-7，38 處第一名全數相同。固定三步結果如下。

| 提示 ID | 生成 ID |
| --- | --- |
| 1 42 | 1692 1032 1050 |
| 0 42 | 1115 1035 1049 |
| reset 後再次輸入 1 42 | 1692 1032 1050 |

在第一個位置誤用 `dsa.norm_eps` 時，第 0 階段即有值超界。將詞表前 128 列換成輸入 embedding，也能被分數比較識別。八組非法輸入均以非零退出且不寫 stdout。這些結果確認在指定的數學參考和短序列下可以產生下一個 ID，未驗證自然語言回答品質。

四鎖收據 `basalt-qqnhh_y7` 為 0/0，報告 SHA-256 `61f8a7beb5b58139d43f8a8050799be10644ac23a6e80167da1d494669a1e375`，執行檔 `79b50d415e1077cc2cefd19843491f134edf5393eeb22e4a003b6da52ef2d9e6`。57 份來源與測試摘要吻合。五類證據和 manifest 留在設備，scratch 已清理。第 14 至 71 階段的殘差及 shared 最大絕對差各為 3.04410821e-5、2.85878778e-5。

舊 `--through-stage 71` 的 30 位置、其餘 17 模式各十位置對 `basalt-2tiu1ilr` 逐位相同，另過八個截斷點、Linux CTest 6/6、本機 4/4。FP8 合成極值測試在 NumPy 參考的乘法及負對照轉型出現溢位警告，保留於原報告。全部 4,817 組尺度及 154,144 個值逐位一致。文字逐層和全詞表輸出皆為有限值。
