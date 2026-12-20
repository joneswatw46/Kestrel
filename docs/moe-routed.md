# 第 5 層 routed MoE 實驗

TASK-005 的下一個分段，沿用 DES-005 與官方 8b1fcd46 快照。輸入固定為前五層的三路殘差，shortcut reader 與 RMSNorm 後，同一個向量供路由及 3072→768 BF16 投影使用。選中的十個專家直接讀原始 U8 E2M1 和每 32 值的 UE8M0，FP32 累加，4096 維 capped squared ReLU，再回到 768 維。按路由權重相加，RMSNorm 後乘 BF16 norm，投回 3072 維。此段不含共享專家、殘差寫回、全模型生成或效能優化。

設計自審：重用 Checkpoint、既有路由、投影和 CUDA FP4 解碼 intrinsic；保持原有三個輸出模式。新 `--experts` 模式逐階段輸出，只為定位數值差異。每次選中專家使用區域 RAII 配置並在回讀同步後釋放，避免逐 token 積存權重。禁止轉用 Basalt pack 或重做量化。參照 Basalt a4cfc94f 的 session_forward.cpp（MIT，已核對授權）確認運算順序，未複製其實作。

驗證預先固定：原七 token 加重置、不同前綴與未見序列；NumPy FP64 獨立查表、線性尺度、矩陣乘、加權及 RMS。每一階段須有限且滿足 abs ≤ 0.0002 + 0.0002 × abs(reference)，專家 ID 必須完全一致，重播位元完全一致。負對照交換 nibble、錯用 attention 後輸入，以及拿掉合併正規化，必須能被既定門檻拒絕。原模式、attention、route 和 CTest 回歸。RTX5000 僅透過原隔離入口及四把維護鎖，測後 Basalt 停止。

可否證假設：原始 MXFP4 的線性尺度可直接供驗證 GEMV；若與獨立 FP64 逐專家輸出不符，先定位第一個投影、activation 或尺度差異，不以最後合併的誤差抵銷判通過。只驗所選專家，不外推全部 512 個或量化 activation 的上游路徑。

重播沿用 [SM120 環境](sm120.md)，執行 `OPENBLAS_NUM_THREADS=4 python3 -B tests/experts.py build/gpu/kestrel-prefix "$CHECKPOINT"`。二進位每 token 先輸出與 `--route` 相同的 532 個 4-byte 欄位，再輸出 latent 768 FP32、十組各 4096 個 w1、4096 個 activation、768 個 w2，最後是 merged 768、normalized 768、result 3072。所有中間值限設備本機，不上傳。任一錯誤均應丟棄部分輸出。

2026-12-20 RTX PRO 5000、300 W、CUDA 13.2、Release、NumPy 2.5.3、同一官方快照：原七 token、不同前綴 [0,42]、新序列 [137,8191,65537] 共 12 個位置、120 次所選專家通過；另重置重播原七 token，所有輸出位元一致。三種負對照各在 12/12 個位置超出既定門檻。六組異常輸入正確拒絕。原模式、attention、route 回歸及 CTest 5/5 通過。此模式為 BF16/FP32 activation 的參考路徑，尚未驗上游 Q8 activation 算術。

| 階段 | 最大絕對誤差 |
| --- | ---: |
| 768 維投影 | 9.59997e-7 |
| 專家 w1 | 9.55175e-7 |
| 專家 activation | 3.19061e-6 |
| 專家 w2 | 9.66835e-7 |
| 加權合併 | 9.09332e-7 |
| 正規化 | 3.62673e-6 |
| 3072 維投影 | 2.88551e-6 |

執行檔 SHA-256：`4be492a6d37d0e6c135dd0a34d452d9afd143bb87c53459a345d85806dcbb045`。成功全回歸收據 `/home/msz/.dgx-inference-tests/basalt-7jrc196d/receipt.json`；FD 上限 64 的完整專家重播收據 `/home/msz/.dgx-inference-tests/basalt-w_ikbal7/receipt.json`。兩者 build/test exit 均為 0。

新增的 Hyperflare 反例：第一次 CPU oracle 對所有第 5 層張量各建一個 memmap，於預設 FD 限額報 EMFILE，尚未進入數值比對。失敗收據 `/home/msz/.dgx-inference-tests/basalt-egydvgry/receipt.json` 保留（build 0、test 1）。改存路徑、offset、dtype、shape，僅短暫映射當前矩陣並複製後釋放，再在 RLIMIT_NOFILE=64 下通過同一組與新序列。即使只有四個 shard，逐 tensor 長期持有映射仍可耗盡 FD；不能只按 shard 數推論檔案資源安全。此案例未測系統級 ENFILE。
