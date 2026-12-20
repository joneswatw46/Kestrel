# 官方混合層短前綴

TASK-005 接續 [第 13 階段](block12.md)。依 DES-005 驗證固定 token 單路數值，先核對 stage 14–22，再探查剩餘階段。保留原有 CLI、原生權重與 2,048 個位置的短序列上限。新增 `--through-stage N` 以零起算，輸出至第 N 階段（含）。重用現有寬累加、FP32 中間儲存、選中專家按需讀取和輸出格式。各期數值結果單獨記錄，未驗證的深度不能當成生成基線。

設計自審採用 checkpoint 已解析的 pattern，讀取新模式前核對固定 metadata 摘要。依序累計 M、*，各自取得獨立狀態槽和 KV。原本依組號除二的公式會在第 14 組給出 7，正確槽為 6。每個 E 僅在列入執行範圍時建立前一個 mixer 的 routed 和 shared，於 mixer 前後各執行一次。第 20 組沒有 FFN，尾端 dense 使用自身來源。重置清空所有 GDP 狀態和 KV 游標。既有 17 種模式逐位對照第 13 階段版本。

獨立 CPU 測試由官方 embedding 重算。沿用逐層和 shared 驗證，保留 `atol=rtol=2e-4` 與原六組序列，依序檢查第一處不同、非有限值、相鄰截斷邊界、槽污染和重置。CUDA 擷取只用於診斷。若中點捨入分歧，先保存兩端誤差、反例與重播方式。逐層輸出不含最末 norm、logits、greedy、取消或併發。

## 第一輪與第 19 階段反例

2026-12-21，RTX PRO 5000 72 GB、300 W、CUDA 13.2 Release、SM120。四鎖隔離 `basalt-5xughw38` build/test=0/1，報告 SHA-256 `0ced0d7552daf43f73234a435525129a1e45b62d7590441f2433640d85b49e0b`，執行檔 `00a5ada20fb9c909d43330556e83ce84f549a62c54ee8131dcd06feb4940f1b3`。Linux CTest 6/6、本機 4/4，55 份原始碼及測試摘要吻合。原 17 種模式各十位置、前 49 列逐位相同。短序列 `1 42 reset 1 42` 已執行全部 72 階段，各位置 247 列皆有限且重置逐位相同。截到 14、15、20、21、22、68、69、70 的輸出均等於完整輸出相應前綴。這項一致性無法判定逐層精度。

以 `OPENBLAS_NUM_THREADS=4 python -B tests/hybrid_forward.py build/gpu/kestrel-prefix "$CHECKPOINT" 22` 執行六段共 26 位置及重置，80 列逐位重播。CPU 從 embedding 逐層比對到 stage 18 均通過，stage 19 在累計位置 8（序列 `0 42` 的第二個 token）來源 18 shared 有 2,717/3,072 值超界，最大差 0.0156777。reader 座標 314 和 2865 的 FP8 值不同，同輸入重算為 0 超界。下輪分開驗證各邊界的 FP32 儲存誤差、原生殘差及單獨替換 shared 的效果，固定兩個 token 歷史與相同 CPU 後段。

## 逐段重播

四鎖隔離 `basalt-r631jvv9` 沿用上述執行檔，build/test=0/0，報告 `373a1b2ef45c88b0440546d9e1e9f0c232790379e9abe586bd7ba162a6522c8b`。執行 `OPENBLAS_NUM_THREADS=4 python -B tests/hybrid_boundary.py /path/to/5xughw38/kestrel-prefix "$CHECKPOINT"`，固定原失敗版本。表內座標為來源 18 的 shared reader，超界量是由該輸入重算 shared 再對原生輸出比較。

| CPU 後段的輸入 | 與原生 FP8 不同的座標 | 超界值 |
| --- | --- | ---: |
| 完整獨立參考 | 314、2865 | 2,717 |
| 13 至 18 任何一段或每一段殘差僅轉 FP32 | 314、2865 | 2,717 |
| 第 15 階段只替換 shared | 314、2865 | 2,717 |
| 第 17 階段只替換 shared | 無 | 0 |
| 任一階段 13 至 18 以前改用原生殘差 | 無 | 0 |

這項反例排除只改最後 shared 的投影就能解決。獨立起算和原生擷取的座標 314 分別為 0.08203136176、0.08203072846，跨過 0.08203125。單獨替換來源 16 shared 已足以改變此處判定，但來源 12 的原生殘差也有同樣效果。必須核對來源 16 在 reader 或 activation 哪一側發生差異。

## 前一個 token 的影響

同一版的 `basalt-qkdwyyvz` 先核對第二個 token，兩處捨入都一致。報告 `cb8346174b1dcb04f1da7bd8e241edf6104ed149643bcd8da8a5e528f62e426a`。再以 `basalt-rl8nejfl` 分開替換兩個 token，報告 `6c175857557e439349d0b294aaa9ab741ba5ab035b19cec96b7ce481eb577116`。兩輪 build/test=0/0 表示成功重現上述失敗。使用同一四鎖與固定 SHA 的執行檔，最後一輪的 56 份來源和測試摘要均符合本機。四輪皆留存五類證據、manifest 及 scratch 清理收據。

1. 第一個 token（ID 0）在來源 16 shared reader 的座標 2491，獨立參考與原生殘差重算分別為 0.001037665526、0.001037479728。FP8 僅此處不同。隱藏層捨入只有座標 3745 不同。兩個輸入各自在寬投影、投影後存 FP32 和 FP32 activation 三種算法得到相同的量化結果。原生殘差重算 shared 後存 FP32 與擷取的 3,072 值逐位相同，獨立參考存 FP32 後有 3,060 值逐位不同，最大絕對差僅 1.717763e-5。
2. 第二個 token（ID 42）同組 reader 與隱藏層沒有任何捨入差異。只改用第一個 token 的原生 shared 輸出，獨立後段已能重現下一個 token 的來源 18 兩處 FP8 差異。只替換第二個 token、或只將任一 token 的獨立 shared 結果存為 FP32，依然有 2,717 值超界。這個反例顯示即使上一層通過門檻，後續狀態仍可讓差異在下一個 token 放大。
3. 接續實驗應在 `0 42` 分段重播第一個 token 至來源 16 reader，固定第二個 token 的 CPU 路徑與兩個位置共用的歷史。追蹤 2491、3745、314、2865，對照所有六段，任何上游改動須保留來源 9 和 12 舊反例、17 個模式與 72 階段 reset。整體數值驗收尚未通過。

## 第一個 token 的分段對照

在上一節定位命令後加 `--prefix-cuts`。依序替換 ID 0 在各層之前及該層的原生殘差，之後由 CPU 接手，保留 mixer 前的 shortcut。每次只取重算的來源 16 shared，其他分支及 ID 42 的來源 14、16 都使用未換入任何原生數值的 CPU 歷史。兩個位置再共用一份從空狀態開始的來源 18 歷史，測量第一個位置的 shared 對下一個位置的影響。

首次診斷 `basalt-oif608g3` build/test=0/1，報告 `7045cfe266709d7debac5a48f0d150be1bc699c643c379b1a26f0a914896d767`。未替換基準得到 3,072 個超界值，原反例檢查攔截這次結果。原因是診斷程式在第二個 token 提早清空來源 14 和 16 的歷史。修正為兩個位置共用各層 CPU 歷史，保留原本必須重現 2,717 項的檢查。

修正後 `basalt-albmn6n1` build/test=0/0，報告 `dbcc5d669a034a2ec712050d946ddfbd22287d53c7c09dd56c10322d72504853`。15 個切點中，從 embedding 到來源 5 MoE 的八個切點均得到座標 2491、3745 不同與 2,717 個超界值。由來源 7 DeltaProduct 到來源 12 MoE 的七個切點改為與原生一致，均為 0 超界。來源 5 MoE 後、來源 7 DeltaProduct 後的重算座標 2491 分別是 0.001037638751、0.001037595910。這個結果表示改變該段以前的殘差已足以重現原生捨入，無法據此認定只修來源 7 即可解決。

下一實驗固定官方權重、原驗收、FP32 投影儲存和 GDP 狀態，僅在新模式加寬卷積乘加、SiLU 和正規化。沿用原配置驗六段與所有舊模式。先前只加寬 GDP 更新曾令來源 12 退步，須同時保留舊反例。若出現其他退步，撤回這次介入。

## 僅加寬卷積計算的反例

`basalt-d6wx8iy8` build/test=0/1，報告 `c3bafd924ef5f60f9c89c48bb4bd3003505b565c3708df109b3dc574d888e0a9`，實驗執行檔 `368425f7588fda022273bde039d0084874944902871fda390c482885d30e2618`。只讓 `--through-stage` 的 Q、K、V 各四個卷積 tap、SiLU 與 Q/K 單位化採 FP64，結果與歷史存 FP32。原 17 模式逐位相同，Linux CTest 6/6。六段原生輸出重置逐位相同，但比對在第四段 `91 17 91 4095` 的第一個 token 提早失敗。來源 9 shared reader 座標 1097 跨界，113/3,072 個值超界，最大差 0.00048949。獨立重播 `0 42` 的來源 18 仍有 2,717 項超界，最大差 0.0156777。兩個案例用原生輸入重算各自的 shared 都是 0 超界。撤回此改動，保留失敗證據。撤回後 56 份來源和測試摘要與 `basalt-albmn6n1` 相同。各輪 scratch 已清理，最後四鎖已釋放，無 GPU 工作程序，Basalt 仍停止。

下一輪沿用草稿分支和原始失敗版本。先固定第一個 token 的來源 7 入口殘差，用相同 CPU 後段分別只替換 reader 輸出、QKV 投影、GDP 狀態或 writer 的儲存精度。在 `0 42`、`91 17 91 4095` 與原有來源 9、12 反例同時追蹤捨入。這能區別先前輸入累積和單一算子誤差，避免重複僅加寬卷積或 GDP 的實驗。驗收仍由 embedding 開始。

## 來源 7 單點儲存實驗

固定 `3ab91f9` 對應的失敗執行檔與 token 0 的來源 5 MoE 原生輸出。沿用 `--prefix-cuts`，每輪單獨把來源 7 的一處存成 FP32 再交回 FP64 後段。第一個 token 的歷史為零，卷積只剩最後一項，GDP 原狀態乘衰減仍為零。先要求不加捨入的運算逐位等於原參考，再檢查兩端能重現 2,717 與 0。逐次更新後捨入 GDP 狀態只模擬儲存誤差，未模擬每個乘加或 CUDA 歸約次序。

若單一儲存點足以改變來源 16 讀值，應可同時看到座標 2491、3745 和下一位置超界數改變。若均未改變，就要驗證多處誤差累積及算術精度。沿用 Basalt 的退步重播、TensorFold 的有序內容對照和 Hyperflare 的分段計量。原始向量僅在測試程序中使用。任何修正仍須從 embedding 重算全部舊序列及新增序列，核對完整狀態重置和舊模式。

四鎖收據 `basalt-8ddma1mq` 為 0/0，報告 SHA-256 `d936612bc64f467b06682fed2b6bada8275c948264f3ca99925d840d9c9132b0`，沿用原始失敗版。十種單點儲存（reader、QKV、卷積輸出、beta、GDP 更新、GDP 輸出、gate、norm、wo、writer）在來源 16 的 2491 座標介於 0.00103762734 和 0.00103765063，均與原生捨入不同，下一位置仍差 2,717 項。完整原生來源 7 輸出得到 0.00103759591，差 0 項。這排除了任一受測儲存點單獨足以重現原生捨入的解釋。未證明某項乘加或歸約是唯一原因。

## 整段儲存精度對照設計

第 12 階段與第 19 階段已有局部加寬造成舊題退步的紀錄。為檢驗累積誤差，僅在新 `--through-stage` 驗證路徑將殘差、DeltaProduct 暫存與狀態、routed 分支及 shared 投影結果保留為 FP64。共用原生 CUDA 核心、權重、尺度和槽位，保留 FP8 的 FP32 輸入、dense 和 attention 投影的 FP32 邊界、FP32 輸出協定及 17 個既有模式。相同 CUDA 路徑可避開按層或按 token 調整算法的風險。此選擇會增加狀態容量和 FP64 計算量，只作數值基線。

驗證由各序列的官方 embedding 起算，每一層比較全部殘差和 shared，完整重置逐位相同。保留原六段並增加不同歷史與相同尾端的未見序列。逐步檢查到第 71 階段、截斷一致性、舊 CLI 逐位回歸、失敗版反例。若仍有超界，回到第一處不同檢查尺度、算術或控制流。擷取任何中間結果均不能替代累積驗收。

### 基準的限制

此處保留舊參考的 RMSNorm ε = 1e-6 以檢查原失敗。官方 [params.json](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/params.json) 的文字 `norm_eps` 是 1e-5，`dsa.norm_eps` 是 1e-6。已核對本機檔案摘要與 [官方設定轉換](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/transformers_utils/configs/mistral.py#L228)，兩者分別對應 `rms_norm_eps` 及 `indexer_norm_eps`。文字層的 reader、GDP gate、MoE shortcut 與 latent RMSNorm 以及末端讀出須另外使用文字 ε 驗證。Q/K 的 L2 單位化是另一道運算，不能一併替換。舊 CPU 和 GPU 兩邊都可能使用相同的錯誤參數，故此對照僅衡量舊算術定義下的前綴誤差。

重播以 [SM120 隔離條件](sm120.md)建置，舊版診斷須指定 `basalt-5xughw38` 保留的失敗執行檔。新增的兩段各自使用相異的首 token 和相同的末 token 42。

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python -B tests/hybrid_boundary.py "$FAILING_PREFIX" "$CHECKPOINT" --prefix-cuts
python -B tests/hybrid_map.py "$CHECKPOINT"
python -B tests/hybrid_forward.py build/gpu/kestrel-prefix "$CHECKPOINT" 71
```

### 2026-12-21 實測

RTX PRO 5000 72 GB、300 W、CUDA 13.2 Release。四鎖 `basalt-2tiu1ilr` build/test=0/0，報告 SHA-256 `866f66a3b127dd6dc78676a7a295085f246911b846781160cd13124b30a89dcc`，執行檔 `e54e9bc06d4c81a754152ba39850d5ac0d34e21a1acc206dbdca25ded635e146`。56 份來源及測試摘要一致。兩次實驗均確認五類證據、manifest 和 scratch 清理收據。Linux CTest 6/6，本機 4/4。

- 八段 30 位置逐層通過，原六段及新增兩段都從 embedding 獨立起算。第 19 階段 shared 最大絕對差 4.56348062e-7，原有 2,717 項超界降為零。第 14 至 71 階段殘差及 shared 最大絕對差分別為 6.06508897e-5（第 54 階段）、2.1904707e-5（第 58 階段）。第 71 階段最大絕對差 1.49861252e-5。
- 247 列重置後逐位一致，八個截斷點逐位符合相同模式的完整結果。17 個舊 CLI 模式各十位置對 `basalt-7u60gs52` 逐位一致。新模式與舊 `--block12` 的前 49 列因中間精度不同而有差，最大絕對差 1.9073486e-6。新模式各列均另以原逐項容許值對獨立 CPU 參考驗證。
- 這組對照排除了既有失敗必須靠放寬門檻才能消除的假設。它沒有隔離出每個 FP64 儲存點的必要性，也沒有量測吞吐量。
