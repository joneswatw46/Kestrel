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
```

投影使用真實 embedding 及第一個 dense 層的權重，略過之前的混合層。對同一批輸入核對 E4M3 縮放與多列投影，兩邊共用量化與歸一化，不能代表獨立模型對照。布局核對另以 CPU 長累加驗 RMS，檢查每一筆 GPU 專家指標，對第一層首位和末層末位專家回讀兩個矩陣及尺度逐位比對。其餘矩陣保持原始排列，不宣稱全量回讀。

分層核對同一份常駐權重，先跑 Reference 逐列，清空狀態和頁，再走分塊 GPU 路徑。比較全部輸入列最後殘差、遞迴及卷積狀態、完整 FP8 頁與位置。DSA 對照另驗每層的精確排名、獨立分數及選列。可見列不超過 2,048 時取全後恢復因果順序，直接讀可見前綴有相同集合。超過此範圍須另行驗證真正截斷的排名。

目前分塊共用每個輸出通道的權重，沿用原 128 lane 歸約樹，維持既有 FP32 縮窄位置及 FP64 累加。MXFP4 兩個投影各以單一 grid 跨所有列與入選專家。這保留數值對照能力，尚未實作 Basalt 的 Blackwell MMA 或按專家重排共用權重。因果注意力和 DeltaProduct 狀態仍按列更新。

## 計時口徑

核對版本、原始 token、權重、精度、KV、取樣、EOS、生成長度與冷暖。模型載入從讀取 checkpoint 至常駐同步完成，外部建置、七檔校驗、metadata 雜湊、CUDA 初始化與整輪牆鐘另記。程序首次執行不代表清空檔案快取。單次投影牆鐘包括 kernel 提交與同步，不包含對照、回讀及推論其餘層。診斷 D2H 與 Native 請求內顯式回讀分列。不得以兩個輸出 token 的單一間隔代表持續 Decode。
