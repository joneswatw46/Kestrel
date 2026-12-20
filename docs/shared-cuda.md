# 第 5 層共享專家 CUDA FP8 組合驗證

接續[先前 CPU 參考與反例](shared-fp8.md)。在[原有 BF16 block](moe-block.md)之外增加獨立驗證模式 `--shared-fp8`。依 [SM120](sm120.md) 準備固定官方快照和 Release 建置，使用 NumPy。

```sh
export OPENBLAS_NUM_THREADS=4
python3 -B tests/shared_fp8.py "$CHECKPOINT"
python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --shared-fp8
python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT"
```

每個 token 輸出 25×3072 個 FP32，前 21 列為 embedding 到 attention 的三路殘差，第 22 列為獨立 shared 結果，最後三列是加上 routed 再寫回的殘差。shared reader 在 attention 寫回之後執行，保留 routed shortcut 原始時機。w1 和 w2 取官方逐 32 值尺度，BF16 權重運算時用 E4M3 捨入，輸入與 capped squared ReLU 輸出各作一次動態逐組捨入，兩次投影均以 FP32 累加。沒有產生新權重檔。

## 捨入反例

初版在重置後的 token 0，shared 最大絕對誤差達 0.01265029。將裝置的 attention 殘差送進獨立參考後誤差縮至 1.54×10⁻⁷。比對量化前後發現第 2849 維只差約 1.6×10⁻⁷，卻跨過 0.65625 中點，分別捨成 0.625 和 0.6875。單獨提高上游投影累加精度仍有兩處失敗，另一次為 token 1001 在第 2350 維跨過 −0.1328125。重播收據依序為 `basalt-huaux6zo`、`basalt-9hoqx_d8`、`basalt-wn4rsy08`、`basalt-msqh1ahl`。

因此新模式把前綴投影累加、前綴殘差讀寫、shared reader 和其 RMS 正規化提高到 FP64，落回 FP32 再交給下一算子。保留原始 FP64 端到端參考及逐項容許值 0.0002 + 0.0002 × abs(reference)。診斷使用的裝置殘差不代替驗收輸入。其他模式維持原算術。此路徑用來核對數值，不能由此推定實際 FP8 Tensor Core 效能或官方 GEMM 等價。

## 2026-12-20 RTX PRO 5000 實測

- 12 個位置共 36,864 個 shared 值，最大絕對誤差 1.88432×10⁻⁶。884,736 個前綴及殘差值通過，合併寫回最大絕對誤差 8.12542×10⁻⁷。固定七 token 重置重播逐位相同。非法輸入 7 組均拒絕。提前 reader 與漏 routed 各 12/12 可識別。
- 隔離測試 `basalt-l9a1t8x2` 涵蓋獨立尺度、FP8 邊界、動態 activation、原五模式、LoRA 與啟動測試。浮點極值反例在 NumPy 回轉時有預期的溢位警告，尺度及位元比對仍通過。模型輸出逐值檢查有限。
- 最後僅讓 FP64 reader 取得額外 24 KiB block shared memory。隔離測試 `basalt-_jx4a4n9` 重驗新模式，並以 1、42、42、1001、262143、0、17、reset、0、42 對照 PR #13 執行檔。一般、attention、route、experts、block 五種輸出均逐位相同。

後續需以更多輸入檢查捨入敏感度，另驗其餘投影、完整 logits 和文字生成。
