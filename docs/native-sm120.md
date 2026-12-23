# Nano 95B 單卡 Native 核心核對

本頁只記錄可重現方法。相依和放行以整合工作樹的工程紀錄為準。現有 Reference 保留，舊 KESTREL_DSA_MODE=native 只關閉部分診斷。兩者均不可冒充 Native 核心實測。

## 輸入及環境

只由 RTX5000 原管理員執行。使用固定提交的隔離樹、空的診斷環境、單張 SM120 獨立顯存、TP1、Release 與 KESTREL_SM120=ON。先核對在途、佇列、四鎖、溫控與排空，再核對 tests/sm120.sha256 全七檔。依 ~/Default-Workspace/task-closeout/README.md 逐機記 closeout.py 起訖資源、工作樹、鎖與殘留收據。禁止自動重試、啟動服務、長文及 L4。下列為各次獨立選項，保留已有結果，勿整套重跑。

```sh
# L0，直接編譯 tests/native.cpp 或使用 CMake 目標 kestrel-native-test
clang++ -std=c++20 -Isrc -Ibench -Wall -Wextra -Werror tests/native.cpp -o "$SCRATCH/native"
"$SCRATCH/native"
# L1，原 checkpoint、八個 token ID、一次局部投影或布局核對
build/gpu/kestrel-prefix --native-check 1 "$NANO" 1 2 3 4 5 6 7 8
build/gpu/kestrel-prefix --native-layout 1 "$NANO" 1 2 3 4 5 6 7 8
# L2，跨過 16-token 頁界並覆蓋 8+8+1 尾塊
build/gpu/kestrel-prefix --native-layers 1 "$NANO" 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17
# 只在需要核對短文 DSA 取全邏輯時選用
build/gpu/kestrel-prefix --native-dsa 1 "$NANO" 1 2 3 4 5 6 7 8
# L2/L3 配對測試，記得將輸出與計時兩個串流分別保存
python3 -B tests/native_pair.py build/gpu/kestrel-prefix "$NANO"
```

投影使用真實 embedding 及第一個 dense 層的權重，略過之前的混合層。對同一批輸入核對 E4M3 縮放與多列投影，兩邊共用量化與歸一化，不能代表獨立模型對照。布局核對另以 CPU 長累加驗 RMS，檢查每一筆 GPU 專家指標，對第一層首位和末層末位專家回讀兩個矩陣及尺度逐位比對。其餘矩陣保持原始排列，不宣稱全量回讀。

分層核對同一份常駐權重，先跑 Reference 逐列，清空狀態和頁，再走分塊 GPU 路徑。比較全部輸入列最後殘差、遞迴及卷積狀態、完整 FP8 頁與位置。DSA 對照另驗每層的精確排名、獨立分數及選列。可見列不超過 2,048 時取全後恢復因果順序，直接讀可見前綴有相同集合。超過此範圍須另行驗證真正截斷的排名。

目前分塊共用每個輸出通道的權重，沿用原 128 lane 歸約樹，維持既有 FP32 縮窄位置及 FP64 累加。MXFP4 兩個投影各以單一 grid 跨所有列與入選專家。這保留數值對照能力，尚未實作 Basalt 的 Blackwell MMA 或按專家重排共用權重。因果注意力和 DeltaProduct 狀態仍按列更新。

## 三庫 Prefill 查核與實驗路徑

2026-12-23 21:27 台北，TASK-042、043。核對 GitHub 正式發版、tag 指向及 main 原始碼。沿用 #4200 的 Basalt 短窗研究。下表固定本輪觀察點，後面的實測表只適用舊版。

| 官方庫 | 正式版及提交 | main | 頂層授權 |
| --- | --- | --- | --- |
| [Niko1221/Strata](https://github.com/Niko1221/Strata) | [v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) [715c2c3b1d](https://github.com/Niko1221/Strata/commit/715c2c3b1d19d4b87b1a930e20a3286d25765d11) | [715c2c3b1d](https://github.com/Niko1221/Strata/commit/715c2c3b1d19d4b87b1a930e20a3286d25765d11) | [MIT](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/LICENSE) |
| [ashhart/TensorFold](https://github.com/ashhart/TensorFold) | [v1.4.9](https://github.com/ashhart/TensorFold/releases/tag/v1.4.9) [2e284b6f84](https://github.com/ashhart/TensorFold/commit/2e284b6f843d9a2ccf9af8be1b7bb5c2e6ae1749) | [c6dccbd79a](https://github.com/ashhart/TensorFold/commit/c6dccbd79a64394afba0c3634ce9a4513001a61b) | [Apache-2.0](https://github.com/ashhart/TensorFold/blob/c6dccbd79a64394afba0c3634ce9a4513001a61b/LICENSE) |
| [jesdga95/basalt](https://github.com/jesdga95/basalt) | [v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) [14a54d7236](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6) | [238c36651b](https://github.com/jesdga95/basalt/commit/238c36651bc06fd1e0d9bd03f4c660ed7525adb2) | [MIT](https://github.com/jesdga95/basalt/blob/238c36651bc06fd1e0d9bd03f4c660ed7525adb2/LICENSE) |

- [Strata](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/nemochonk/ncx/ncx_expert_grouped.inc#L2-L16) 發版和主線相同。對照 b17f8530a 的裝置分派修正及第 335 行，按專家分組最多 16 對，解碼權重後跨列共用。SM120 的雙 MXFP4 矩陣路徑另用 FP8 啟用值，通用 TF32 也改變輸入精度。採用同權重跨列計算的原理。短窗專家命中重疊未量到，先不排序或改變專家算術。
- [TensorFold](https://github.com/ashhart/TensorFold/blob/c6dccbd79a64394afba0c3634ce9a4513001a61b/zig/src/families/nemochonk/cuda/kernels_seq.zig#L207-L227) 將 GDP 分成 QKV、WY 和 MMA 遞推。相對發版新增 wideWrite、addRmsNorm 入口。另見 DeepSeek V4.1 的 forward_prefill.zig 第 163 行共用工作區，及 [b03bcfd](https://github.com/ashhart/TensorFold/commit/b03bcfdba10352dc11c5a16426d81fae62c16d7d) 收齊預取流。只借已結束使用的暫存，保持同流，不引入額外同步或改寫遞推。
- [Basalt](https://github.com/jesdga95/basalt/blob/238c36651bc06fd1e0d9bd03f4c660ed7525adb2/src/models/mistral5/prompt.cpp#L745-L751) 的 PromptPath 從分兩次取 BF16 高低項改成一次拆分，暫借 routed。這是大塊 router 的變更。短窗仍走 session_prompt.cpp 分派，最多 16 列。採用跨列投影、按生命週期借空間，不套用高低項或量化。6、8 列在 Kestrel 各只需一塊。比較服務時需計入 Basalt 留給首解碼的末列，禁止直接比兩種純 Prefill 分母。

獨立撰寫，無引入來源碼或二進位相依。若未來直接引入，逐檔核對第三方條款，MIT 保留著作權與許可文字，Apache-2.0 隨附授權、標示修改、保留適用聲明及 NOTICE。權重與配方另核。

### 重現差異

T-42 於 21:10 自然觸發，見其 9d4d9d94c 的 validation/engine-distill/library-round-20261223-2110/receipt.md。鏡像依序為 Strata 715c2c3、TensorFold 23876e2、Basalt 98e671a。後兩者落後本輪 GitHub 查核點。

```sh
python3 -B tools/review_prefill.py ~/develop/DGX-distill-985
python3 -B tools/review_prefill.py ~/develop/DGX-distill-985 --release
```

預設唯讀比上次審查的鏡像。0 表示三庫鏡像未變，1 表示有新增待審，2 表示缺物件、來源不明或歷史不連續。另選 --release 比固定發版至鏡像，正常差異不報錯。這輪預設 0，模擬舊基準與無效物件分別為 1、2。發版模式列出全部變更物件及可用差異，退出 2。部分鏡像缺 Basalt serve 和 kernels.hpp，以及 TensorFold nemochonk 內容。由公開固定 SHA 補讀三個 session 檔、kernels.hpp 與 kernels_seq.zig，查到歷史還原、進度通知、快取識別及上述算子差異。其餘未逐檔審完，禁止視作全庫等價。

### 驗證範圍

原版、單列和 Reference 保留。僅 Native 設 KESTREL_NATIVE_BATCH_GDP=1 啟用。不與逐列 mixer 或卷積 trace 混用。每個多列塊每個 GDP 層將六個輸入和一個輸出投影從 7n 次 launch 變 7 次。BF16 讀取、128 lane FP64 歸約與逐列卷積、遞推及 gate_norm 不變。Batch.hidden 在 shortcut 消費後借出每列 20,064 個 double，上限 40,960，finish 讀的是另一個 routed。未來若改多流必須重驗生命週期。

本輪主機 L0 用前述 clang++ 命令加 `-fsanitize=address,undefined -fno-sanitize-recover=all` 通過布局、尾塊、錯誤跨度與容量檢查。配對腳本以模擬日誌核對 217 種長度與分塊、拒絕 6 組無效記錄，模擬兩組程序環境確認 Reference 不繼承開關。主機沒有 nvcc，未測 CUDA、真實數值及收益。

後續僅於原管理員取得實機授權後，對同一候選用上文 17 ID 的 --native-layers 比對殘差、狀態及 KV，再用 tests/native_pair.py 的原參數與附加 --batch-gdp 各一次，核對首次及重置 32 ID 和實際 GDP 塊數，對帳顯式回讀、TTFT、主幹與含首詞速率、31 間隔解碼。沿用相同權重、硬體條件及冷暖邊界。異常保留首差，關閉開關回到原路。交接遵循 ~/Default-Workspace/task-closeout/README.md 逐機附 closeout.py 起訖資源、工作樹、鎖和殘留收據。

## SM120 定向調校與配對方法

TASK-044 只針對 RTX PRO 5000 72GB TP1。T48-4216 在 b2337c6 已驗 GDP 合批。四對 8 入 64 出常駐重置主幹從 35.21 升至 40.9189 tok/s，TTFT 降至 199.26 ms，Decode 16.893 tok/s。以下兩臂都開 GDP，不重算上次收益。

### 熱點依據

T48-4235，c8e2d42，basalt-1tq7ue38，兩組各 64 ID 與前批 Reference 相同。啟用 KESTREL_NATIVE_STAGES=1 後按同一 CUDA 流的事件邊界量測。每段可含多個 kernel 或主機提交空隙。每塊和每個輸出頭收集事件，會引入同步和主機統計開銷。下表為第二次請求的階段合計，不含 greedy 選詞和 ID 回讀，首個輸出頭列在預填。沒有實測 SM 佔用率或 DRAM 頻寬。

| 部位 | 預填 8 列 ms | 解碼 63 步 ms |
| --- | ---: | ---: |
| DeltaProduct | 71.478 | 883.918 |
| 專家展開 | 45.614 | 367.374 |
| 專家縮回 | 31.295 | 260.942 |
| 共享專家 | 17.806 | 974.748 |
| 路由及輸入投影 | 6.719 | 385.080 |
| Dense | 6.807 | 375.880 |
| 輸出頭 | 3.716 | 234.268 |

### 選擇與限制

以 128 欄為分派粒度，按行數選單列或分塊。每個 block 四個 warp 分別處理一個輸出通道。每 lane 以四組暫存器累積原本相距 32 欄的部分和。先處理跨度 64 和 32，再用 shuffle 完成剩餘歸約，消除這些投影的跨 warp 等待。MXFP4 走相同順序，正常尺度直接構造二次冪，指數 0 保留 ldexpf，255 拒絕非有限結果。沿用同一尺度、BF16 解讀、浮點縮窄位置與 FP64 累積。保留未對齊形狀原路和 Reference。未更換低精度 MMA，未假定短窗有足夠相同專家可重排，也未更改因果遞推。現有模型載入器仍有架構限制。

### 重現

僅由 T-48 依上方隔離流程，固定同版同 binary。從乾淨環境啟動，未指定的 KESTREL 變數均清空。以下是命令對照，不是續跑排程。

```bash
B=build/gpu/kestrel-prefix
ids=(1 3 2599 9056 1398 10188 1460 4)
# 僅診斷，正式計時移除 STAGES
KESTREL_NATIVE_STAGES=1 KESTREL_NATIVE_BATCH_GDP=1 "$B" --native-bench 64 "$NANO" "${ids[@]}"
KESTREL_NATIVE_BATCH_GDP=1 KESTREL_SM120_WARP=1 "$B" --native-layers 1 "$NANO" {1..17}
KESTREL_NATIVE_BATCH_GDP=1 KESTREL_SM120_WARP=1 "$B" --native-dsa 1 "$NANO" {1..8}
KESTREL_FP8_KV=1 "$B" --resident-greedy 64 "$NANO" "${ids[@]}"
# arm 取 0 或 1，四對順序為 01、10、01、10
KESTREL_NATIVE_BATCH_GDP=1 KESTREL_SM120_WARP="$arm" "$B" --native-bench 64 "$NANO" "${ids[@]}"
KESTREL_NATIVE_BATCH_GDP=1 KESTREL_SM120_WARP=1 "$B" --native 8 "$NANO" "${ids[@]}" 34 35 2599 9056 1398 10188 1460 13125 1046
```

固定 ID 只定義本次回歸樣本。每個程序載入一次，分開首次和 KV 重置後的請求。A 不得出現 sm120_warp，B 每個樣本應有 single、multi、expert 三種實際分派，逐一核對兩組完整輸出和回讀，計時禁用分段事件。顯式回讀不含驅動內部搬移。診斷及配對收據沿用 ~/Library/Logs/task-closeout/T48-批號-evidence 下的 evidence/artifacts，交接附 ~/Default-Workspace/task-closeout/README.md 及各機 closeout.py 起訖、工作樹、鎖與殘留。

### 同版交替實測

2026-12-23 台北，T48-4243，basalt-_tjloj1_。提交 7e4366f7a55db657fc5d5a01a2239a98d0aba7e8，Release sm_120，執行檔 SHA256 為 074d30233b581960a16a262751572e07e2fac843146c7436d07b345d3efa5e06。RTX PRO 5000 73,415 MiB、300 W、595.71.05。Nano 95B A7B Preview 8b1fcd46 七檔雜湊通過，BF16、原始 E4M3 尺度、MXFP4、FP8 KV，greedy，無 MTP。數值為四次中位數 [最小, 最大]，變化率以未捨入中位數計。

| 請求 | 項目 | A 原路 | B warp | 變化 |
| --- | --- | ---: | ---: | ---: |
| 新程序 | 載入 ms | 5876.43 [5869.93,5883.86] | 5883.45 [5877.82,5883.98] | +0.12% |
| 首次 | TTFT ms | 199.57 [199.31,199.85] | 178.02 [177.96,178.06] | −10.80% |
| 首次 | 主幹 tok/s | 40.8555 [40.7976,40.9079] | 45.8306 [45.8205,45.8458] | +12.18% |
| 首次 | 含首詞 tok/s | 40.0861 [40.0292,40.1385] | 44.9389 [44.9283,44.9550] | +12.11% |
| 首次 | Decode tok/s | 16.9030 [16.8887,16.9230] | 24.5248 [24.5145,24.5374] | +45.09% |
| 常駐重置 | TTFT ms | 199.23 [199.15,199.28] | 177.56 [177.52,177.66] | −10.88% |
| 常駐重置 | 主幹 tok/s | 40.9226 [40.9131,40.9418] | 45.9478 [45.9202,45.9599] | +12.28% |
| 常駐重置 | 含首詞 tok/s | 40.1538 [40.1453,40.1713] | 45.0549 [45.0295,45.0665] | +12.21% |
| 常駐重置 | Decode tok/s | 16.8958 [16.8888,16.9108] | 24.5253 [24.5101,24.5401] | +45.16% |

常駐四對逐對主幹 +12.24% 至 +12.30%，解碼 +45.10% 至 +45.21%。63 個解碼間隔中位耗時 3728.74 → 2568.78 ms。顯式回讀每請求均為 64 次共 512 B。載入慢 7.015 ms，範圍重疊，未證明穩定退步。未清 OS 頁快取。未做其他模型、長文、多路、跨引擎或頻寬推論。

B 每個樣本的單列、多列、專家投影分派為 23500、372、3584。A 無此標記。16 組共 1024 個 ID 與同版 Reference 相同。17 列包含 8+8+1，156672 個殘差值、63307776 B 狀態、166912 B KV 逐項通過。8 列另驗 64 次 DSA 與 8 列路由。17 入自然 EOS 首個 ID 為 2。以上診斷回讀與正式測速分開。

本機 T48-4243-evidence 的 samples.csv SHA256 為 09a932961deb3dceeeaee252a2e918919b790bf13088cb5521013c8f28220d98，report SHA256 為 3f9c07f1f1e80bf54f2915bedad4e13a2d9c9b0ba50ba9f1c45b25966d005453。T-47 獨立複核建置及測試退出、原始順序、指紋、各組輸出與分派，未修改預設或部署。

## 固定前綴曲線

T48-4262，2026-12-23，22:06:15 至 22:29:05（台北）。67502d2fd70aa0a980355b20b92b6fbfab6e45d6，執行檔 SHA256 6b2ffd0ebd91acee8b7ea43d9484b3337a2f9dc7af596d457c29938b96ee4f53。硬體、權重、精度同上。舊入口僅容許 2048，故以同一新入口完成全部七點。保留 B 的 GDP、WARP 和每塊 8 列。僅本次七點獲長文授權，重現命令供稽核，不自動再跑。

```sh
# 取 n=8,32,128,512,1024,4096,8192，使用 T48-4262 的原始前綴
# 先核對 inputs.sha。完整 500 筆 Field note 以內建 --encode 得含 BOS 的 18501 IDs
KESTREL_NATIVE_BATCH_GDP=1 KESTREL_SM120_WARP=1 \
  build/gpu/kestrel-prefix --native-curve 1 "$NANO" --stdin-ids < "$n.ids"
```

每格依序為新程序首次／同程序重置。每狀態每長度只有一筆，無組內離散估計。清空 KV，不重用前綴，載入單列，顯存為覆蓋兩次請求的 200 ms 全卡採樣最高值。

| 輸入 | 主幹 tok/s | 主幹 ms | TTFT ms | 塊數 | MiB | 首 ID | 載入 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 45.8491 / 45.9644 | 174.485 / 174.048 | 177.95 / 177.502 | 1 | 60790 | 1032 | 5886.35 |
| 32 | 45.6233 / 45.6558 | 701.396 / 700.897 | 704.853 / 704.341 | 4 | 60790 | 1032 | 5890.68 |
| 128 | 44.356 / 44.3196 | 2885.74 / 2888.11 | 2889.2 / 2891.58 | 16 | 60790 | 23129 | 5900.75 |
| 512 | 39.7156 / 39.7284 | 12891.7 / 12887.5 | 12895.2 / 12891 | 64 | 60794 | 26509 | 5878.87 |
| 1024 | 34.9104 / 34.8307 | 29332.2 / 29399.4 | 29335.8 / 29403 | 128 | 60796 | 7301 | 5876.87 |
| 4096 | 22.4194 / 22.4178 | 182699 / 182712 | 182704 / 182717 | 512 | 60812 | 91928 | 5889.72 |
| 8192 | 19.9177 / 19.9148 | 411292 / 411352 | 411297 / 411357 | 1024 | 60832 | 1848 | 5875.89 |

核對前綴、長度、位置、分派及首次／重置 ID。每請求顯式輸出回讀 8 B。跨 2048 後按完整歷史稀疏選列，4096／8192 各執行 16384／49152 次，排名回讀另有 201916416／605749248 B。主幹事件包含流上等待。計時外另回讀 21364736／42729472 B，八層末列由主機獨立核排名。未做長文整模逐列 Reference。無解碼間隔。128 到 512 已掉速，單憑此曲線無法把降幅歸因於稀疏路徑。T48-4262-evidence/samples.csv SHA256 efae1f5b83d8998db65af9de6efce38d57d634a7dbfdae7d16df77ec0ca4560b，report SHA256 de8974a04320f691f5e5ed760f227289cf7b7e63864b38452ab71e0394636579。

## TTFT、Prefill、持續 Decode 共同驗收

同一 Release 執行檔，GDP、WARP 均開，事件診斷關閉。僅在 Native 分支以 `KESTREL_SM120_QK=1` 啟用實驗，0 或未設定保留原路徑。凍結的七點入口拒絕新選項。每個 warp 獨立計算一列的 QK，沿用 FP64 歸約樹，四組取最大值後每列只算一次 exp，按原來的時序累加 V 與分母。保留參考與稀疏分支。先跑 kestrel-kv-attention-test 核對邊界與壞頁，再以 17 列和 8 列驗證尾塊、殘差、狀態、KV、DSA 及路由。

```sh
# 8 入用前述四對提示。512 入用固定曲線相同 ID 前綴，以 argv 傳入。
# 兩種輸入各自保留一份 Reference。臂序分別為 AB BA AB BA、AB BA。
KESTREL_FP8_KV=1 "$B" --resident-greedy 64 "$NANO" "${ids[@]}"
KESTREL_NATIVE_BATCH_GDP=1 KESTREL_SM120_WARP=1 KESTREL_SM120_QK="$arm" \
  "$B" --native-bench 64 "$NANO" "${ids[@]}"
```

逐筆比對 64 個 ID、分塊、回讀與路徑。B 應報 sm120_qk calls=(輸入長度+63)×8，A 不得有標記。TTFT 含首詞，主幹不含輸出頭，持續 Decode 按首個至末個 ID 的 63 個間隔計算。每版分離首次與重置，任一指標退步須定位與重驗。

### 同版 QK 實測

T48-4285（basalt-wqgfliud），2026-12-23 台北 22:33:01–22:38:54。2098be1d1ba386e3d163ec82e11f6873ed182538，kestrel-prefix SHA256 2385692b95e1b44f7ab59bfc6f98096c9f4ec063b8d2bcf692c282c9ec614d99。硬體、300 W、權重及精度同上。A=0，B=1。8 入每臂每狀態 4 筆，512 入各 2 筆。按中位數 [最小, 最大] 報告，最後一欄為依執行順序逐對計算的變化率範圍。512.ids SHA256 15b286fb7ab80b1877713e36cd19d3e95e6e52286f84cade799976a5f4feebd5。8 入沿用前一輪配對提示，與七點曲線的 8 入文本不同。

| 輸入 | 狀態 | 指標 | A | B | 中位數變化 | 配對範圍 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 8 | 首次 | TTFT ms | 178.1865 [178.129, 178.196] | 177.8635 [177.834, 177.886] | -0.181% | -0.199% ~ -0.166% |
| 8 | 首次 | Prefill tok/s | 45.7887 [45.7848, 45.803] | 45.87295 [45.8652, 45.8801] | +0.184% | +0.163% ~ +0.200% |
| 8 | 首次 | Decode tok/s | 24.50675 [24.4946, 24.525] | 24.7599 [24.7461, 24.7773] | +1.033% | +0.994% ~ +1.091% |
| 8 | 首次 | Decode ms | 2570.725 [2568.8, 2572] | 2544.44 [2542.65, 2545.86] | -1.022% | -1.079% ~ -0.984% |
| 8 | 首次 | 主幹 ms | 174.7155 [174.661, 174.73] | 174.395 [174.367, 174.424] | -0.183% | -0.199% ~ -0.163% |
| 8 | 首次 | 載入 ms | 5875.28 [5868.63, 5891.12] | 5892.91 [5881.31, 5905.4] | +0.300% | +0.016% ~ +0.515% |
| 8 | 重置 | TTFT ms | 177.7215 [177.67, 178.108] | 177.4515 [177.399, 177.55] | -0.152% | -0.313% ~ -0.146% |
| 8 | 重置 | Prefill tok/s | 45.9074 [45.8062, 45.9208] | 45.97595 [45.9528, 45.9919] | +0.149% | +0.143% ~ +0.320% |
| 8 | 重置 | Decode tok/s | 24.5043 [24.439, 24.5256] | 24.75 [24.7439, 24.7768] | +1.003% | +0.983% ~ +1.250% |
| 8 | 重置 | Decode ms | 2570.98 [2568.74, 2577.85] | 2545.455 [2542.7, 2546.09] | -0.993% | -1.235% ~ -0.974% |
| 8 | 重置 | 主幹 ms | 174.264 [174.213, 174.649] | 174.004 [173.944, 174.092] | -0.149% | -0.319% ~ -0.142% |
| 512 | 首次 | TTFT ms | 12951.5 [12937.7, 12965.3] | 11845.15 [11836.2, 11854.1] | -8.542% | -8.571% ~ -8.514% |
| 512 | 首次 | Prefill tok/s | 39.543 [39.501, 39.585] | 43.2374 [43.2048, 43.27] | +9.343% | +9.309% ~ +9.376% |
| 512 | 首次 | Decode tok/s | 20.30305 [20.2838, 20.3223] | 22.8867 [22.8668, 22.9066] | +12.725% | +12.717% ~ +12.734% |
| 512 | 首次 | Decode ms | 3102.985 [3100.05, 3105.92] | 2752.695 [2750.3, 2755.09] | -11.289% | -11.296% ~ -11.282% |
| 512 | 首次 | 主幹 ms | 12947.95 [12934.2, 12961.7] | 11841.6 [11832.7, 11850.5] | -8.545% | -8.573% ~ -8.516% |
| 512 | 首次 | 載入 ms | 5879.305 [5876.82, 5881.79] | 5883.025 [5882.16, 5883.89] | +0.063% | +0.036% ~ +0.091% |
| 512 | 重置 | TTFT ms | 12951.7 [12936.8, 12966.6] | 11862.7 [11862.6, 11862.8] | -8.408% | -8.513% ~ -8.303% |
| 512 | 重置 | Prefill tok/s | 39.5422 [39.4967, 39.5877] | 43.17345 [43.173, 43.1739] | +9.183% | +9.059% ~ +9.308% |
| 512 | 重置 | Decode tok/s | 20.30255 [20.2831, 20.322] | 22.8654 [22.865, 22.8658] | +12.623% | +12.517% ~ +12.729% |
| 512 | 重置 | Decode ms | 3103.06 [3100.09, 3106.03] | 2755.255 [2755.2, 2755.31] | -11.208% | -11.292% ~ -11.125% |
| 512 | 重置 | 主幹 ms | 12948.2 [12933.3, 12963.1] | 11859.15 [11859, 11859.3] | -8.411% | -8.515% ~ -8.306% |

三項指標在每一對均同向改善。8 入重置僅省 0.270 ms，512 入重置省 1089 ms。載入中位增加 17.63 和 3.72 ms，短請求若每次重載，不能宣稱到首詞的全程變快。QK 開關在載入完成後才解析，這批不足以判斷載入波動原因。每請求 64 次顯式回讀，共 512 B，分派計數每樣本 568／4600。24 筆共 1536 ID 逐一符合各自同版 Reference，KV 邊界與損壞拒絕、17 列 156672 個殘差值、63307776 B 狀態、166912 B KV 和 8 列 64 次 DSA 核對與路由均通過。僅涵蓋固定 64 步，未推論長文、自然 EOS、其他模型或不同引擎的收益。預設維持原樣。

T48-4285-evidence/samples.csv SHA256 2fc9fefa94957825b2709891a0f0bf9c21c0aaa6f8273197e136bcd227383649，report SHA256 1ee7b9d6c2d37329d0953398b24dfd76be93d289318c485df229fc0b76aba2c0。

## 首次單卡實測

2026-12-23，T48-4182，`b9a508ea6096d88b20c381df21aabbe7035b8038`。RTX PRO 5000 72GB Blackwell，73,415 MiB，300 W，SM120 TP1，driver 595.71.05，CUDA 13.2.86，Release。官方 Nano 95B A7B Preview 8b1fcd46，七檔 SHA256 通過，BF16 原排列、既有 E4M3 縮放、MXFP4 專家與 FP8 KV。輸入 `1 2599 9056 1398 10188 1460`，固定 greedy 32，無 MTP。兩組對照同版 Reference 均為 32/32，首四個 ID 為 `13125 1046 3339 1460`。Reference 為獨立程序，共用部分算子。

| 單次樣本 | TTFT ms | 主幹 ms | 主幹 tok/s | 計入首詞 tok/s | 31 間隔 ms | Decode tok/s | 顯式 D2H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 新程序載入後 | 182.633 | 178.885 | 33.5412 | 32.8527 | 1,824.70 | 16.9891 | 32 次共 256 B |
| 常駐重置 | 182.092 | 178.362 | 33.6395 | 32.9503 | 1,824.42 | 16.9917 | 32 次共 256 B |

Native 載入 5,908.81 ms，Reference 5,882.44 ms。Native 常駐權重 63,283,852,200 B，工作區預算 74,354,236 B，保留 268,435,456 B，ready 時可用 12,628,197,376 B。這些數據未量到分配尖峰。兩個程序分別用了 10.315 s（兩次生成）及 8.180 s（一次生成），不可拿程序時間計算加速比。

本機收據位於 `~/Library/Logs/task-closeout/T48-4182-evidence/evidence/artifacts/`。report 的 SHA256 為 `a26d02d8f627c42a925a2c92333cf0d99c463d39d237fa2906322cf6a58820fb`。pair.stdout 保存原始 ID，pair.stderr 記錄分段時間。未用來源 9befad29 或 ebe02149 的 Basalt 封裝換算差距。沒有相符的精度與來源證據前，保留 TASK-041。

T48-4186 另驗一般入口，輸入 `1 3 2599 9056 1398 10188 1460 4`，上限 64。64/64 與 Reference 一致，未出現 EOS。首次 TTFT 231.210 ms，主幹 227.456 ms（35.1716 tok/s），63 個間隔 3,725.83 ms（16.909 tok/s），顯式 D2H 512 B。這筆只證明達上限停止。

T48-4190 驗一般入口 `--native 8 "$NANO" 1 3 2599 9056 1398 10188 1460 4 34 35 2599 9056 1398 10188 1460 13125 1046`。17 token 分成 8+8+1，尾列讀出即 EOS 2，與同輸入 Reference 一致。TTFT 514.077 ms，顯式 D2H 8 B，沒有解碼間隔。

原機 Basalt 0.10.0（ee35635b）支援指定 token ID。其 tools/convert/checkpoint_mistral5.py 第 243、244、256 行對 GDP 和輸出頭另作 MXFP8 量化，src/models/mistral5/model.cpp 第 192、320、343 行載入時要求該型別。即使重新封裝同一來源，也不能保留這些 BF16 矩陣進行同精度對照。詳見 T48-4186 的 basalt-readonly.txt。

## 計時口徑

一般單路入口為 `kestrel-prefix --native N CHECKPOINT ID ...`，以 greedy 選詞，達到 N 或 Tekken EOS 2 停止。僅接受一個不含 reset 的文字序列，提示與回饋 token 合計最多 2,048。機器比較使用 `--native-bench`，刻意固定輸出長度，非對話服務。第一次為新程序首請求，第二次使用同一權重、重置游標與遞迴狀態，禁止沿用前綴。之後另起 Reference 程序檢查同版同輸入完整 ID 及固定開頭。

TTFT 自已載入且同步的請求開始到首個 ID 到達主機。trunk_tps 取 CUDA events 之間的分塊主幹耗時，不含最後詞表投影；prefill_inclusive_tps 以 TTFT 為分母。Decode 自首個 ID 到最後 ID，含同步、逐 ID 輸出與下一次提交。顯式 D2H 計數在每次成功 cudaMemcpy 時累加，限本程式的請求路徑，不涵蓋驅動隱含傳輸。與 Basalt 配對時原始 token、量化尺度和 KV、權重來源、EOS 規則及計時起訖都須核實，HTTP 串流數字不可直接代入。

核對版本、原始 token、權重、精度、KV、取樣、EOS、生成長度與冷暖。模型載入從讀取 checkpoint 至常駐同步完成，外部建置、七檔校驗、metadata 雜湊、CUDA 初始化與整輪牆鐘另記。程序首次執行不代表清空檔案快取。單次投影牆鐘包括 kernel 提交與同步，不包含對照、回讀及推論其餘層。診斷 D2H 與 Native 請求內顯式回讀分列。不得以兩個輸出 token 的單一間隔代表持續 Decode。
