# 動態 FP8 逐組算術參考

TASK-005 在權重捨入驗證後接續 activation。設備上的固定官方 params 指定 `qdynamic_act=true`、`qformat_act=fp8_e4m3`、`block_size_in=32`、`use_ue8m0_for_qscales=true`。這些設定本身不足以證明 GEMM 的完整數值契約。

本段以 Basalt `a4cfc94f798402d9895a55a68fdd3fafcc6ec429`（MIT）`tools/mistral5_reference.py:69` 的逐組參考為行為對照。每 32 值取 amax，先以 FP32 除 448，再向上取二次冪；非零尺度至少為 FP32 最小 normal，除法下溢至零時尺度為零。零尺度使用保留符號的零輸入捨入。此極小值行為是該參考的契約，尚未與官方執行器核對，不能宣稱涵蓋所有 UE8M0 執行方式。

設計重用 `kestrel-fp8` 的有界傳輸、來源權重測試、E4M3 intrinsic 及 RAII；新增 `--dynamic` 僅收 count/FP32 輸入，回傳逐組尺度及還原值。CUDA 由 frexp/ldexp 計算尺度，CPU 另列舉 normal 二次冪後搜尋。既有權重模式與 prefix 均保留。自審確認單執行緒擁有完整組、每次覆寫輸出、非有限值在 GPU 配置前拒絕，不新增模型狀態或 checkpoint 副本。

預先區分的解釋為逐組動態尺度、整體共用尺度及直接保留 FP32。測試必須推翻後兩者；不可只驗 CPU 與 GPU 相同。固定 seed 20261220，4,096 組隨機輸入涵蓋不同數量級，另加 239 個尺度門檻的左右相鄰 FP32 值與門檻本身、正負零、最小 subnormal、最大有限值。共 4,817 組、154,144 值，CUDA 尺度與還原值都與獨立 CPU 參考逐位相同；第二次程序重播逐位一致，兩種錯誤對照均可識別。

2026-12-20，RTX PRO 5000、CUDA 13.2、Release、300 W，沿原四鎖隔離入口實測；來源 w1/w2 各 12,582,912 值的既有捨入測試回歸通過，CTest 5/5。run `basalt-g_le1esg`。首輪負對照本身在 FP32 的極小比值出現 underflow warning；將故意錯誤的全域尺度對照提升到 FP64，避免在 E4M3 捨入前提前下溢，再於 run `basalt-mej52th0` 重驗成功。原 CUDA 與驗收門檻未變。

重播：`python3 -B tests/fp8_activation.py build/gpu/kestrel-fp8`。本機收據 `build/activation.json`、`build/activation-control.json`；兩輪 build/test exit 0，scratch 經入口清理。執行檔 SHA-256 `abbb09cd91c93f2af90fe2ee0566be7c0f827eeff09da43ad382c05fc4017540`。測後 Basalt inactive、disabled、Restart=no，無部署。

這是獨立算術驗證，還沒接回 shared 投影、官方 GEMM、整層或生成。下一段先將權重與 activation 兩項捨入組成 shared w1/activation/w2 的獨立參考，保留 BF16、漏任一捨入及錯誤讀取時機的負對照，再接入 CUDA shared 路徑。TensorFold 的失敗復原與 Hyperflare 的資源有界案例仍沿既有 FD 回歸保留，未從算術通過推論容量或速度。
