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
