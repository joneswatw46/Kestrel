# 第 12 組 attention 與 FP8 邊界調查

## SM120 候選結果

2026-12-21，`--attention12` 已通過原本第 4 個 token 的完整前綴對照與後來在來源 9 出現的反例。此 CLI 自官方 checkpoint 直讀，為來源 5 和 12 分配獨立的短因果 KV，並於 reset 重置兩組游標與六個 DeltaProduct 槽。每個 token 輸出 45 列、每列 3,072 個 FP32 值，最後三列為來源 12 attention 寫回。尚未接入同組 MoE、後續層、logits 或整模生成。以下各次失敗是修正前的紀錄。

1. 原始算術和只提高三組 MoE 殘差寫回精度均失敗。加入投影寬累加後通過舊題，新增序列仍失敗。加寬 GDP 使舊題再度失敗，撤回該實驗。採用的數值驗證路徑保留原 FP32 卷積、GDP、gate norm、top-k 比較和中間儲存，將 MoE shortcut reader、投影、專家加權合併、RMS 累加與殘差寫回統一採 FP64 計算，沿用原量化值與尺度。尚未單獨證明每個改動都是必要條件。
2. RTX PRO 5000 72 GB、300 W、CUDA 13.2 Release、SM120，原四鎖 `basalt-l8qetow7` build/test=0/0。原三段 12 位置在來源 12 共 110,592 值，最大絕對差 8.58041046e-7。四種負例各可辨 12、12、9、9 次，七組不合法輸入遭拒。追加兩段 10 位置最大差 1.15357836e-6。逐層、shared、reset 與原 15 模式各 10 位置逐位回歸通過。Linux CTest 6/6、本機 4/4。報告 SHA-256 `8f10b15cd0de7f2f391355193a39e61137c22adee90f4b329015ce9519ec2e1c`，執行檔 `4ba9323752788448e8a181344fbe7ad4b8a822deea583e3db6c1d70fc4b4acde`。
3. 驗收從 embedding 起算，容許值仍為 `atol=rtol=2e-4`。重播命令見下。另以擷取輸入驗第 12 組本身，最大差 4.74785276e-7。局部及分段替換只作定位。不同實作在中點附近即使通過逐層誤差檢查，仍可能選到相鄰的 FP8 值。修正後必須同時驗原失敗、鄰近與新序列，並保存捨入座標與跨層結果。上述精度僅供短前綴驗證，未證明官方 backend、整模精度或效能。

```sh
export OPENBLAS_NUM_THREADS=4
python -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --attention12
python -B tests/prefix_replay.py build/gpu/kestrel-prefix "$CHECKPOINT"
python -B tests/attention12_cuda.py build/gpu/kestrel-prefix "$CHECKPOINT"
```

同一執行檔在 `basalt-kn33w8yl` build/test=0/0，再以未參與定位的序列 `4096 2047 65535 2047` 執行 `prefix_replay.make_replay` 的 `check=True` 路徑，重置逐位一致，來源 12 最大差 9.50230153e-7。合計 26 個位置，不含 reset 重播。原官方 GDP 累積與延伸 writer 對照亦通過，錯誤 digest 拒絕。報告 SHA-256 `0d067e6bb97a0827ccf11eeba5a53474d08605f7fea18f60dd792b7f3557c4fc`。本段八次隔離執行都留存五類證據、manifest 和清理收據，scratch 已移除。最後無運算程序或四鎖持有者，17 MiB、40°C，Basalt inactive/disabled/Restart=no。下一段為 stage 13，使用來源 12 的 MoE，保留 attention 前的 routed shortcut 和寫回後的 shared reader。

## 從 embedding 到來源 12 的分段重播

本段沿用 TASK-005、DES-005、原始 CUDA 執行檔與獨立完整前綴判定。前一實驗仍依賴擷取的投影，這次從官方 embedding 獨立計算 reader、QKV、gate 與 decay/beta，由已固定的官方 convolution、GDP 各自持有歷史，再計算每頭 gate norm、output 與三路殘差。矩陣使用 CPU FP64 累加及 FP32 儲存，狀態由原 FP32 Triton 路徑更新，這是用來定位的混合實驗，尚未核實整模 backend。保留既有三段與 reset，另測新序列。核對各邊界與原生擷取，分別用漏 gate 和漏殘差作反例，非有限值、reset 不一致或第一 mixer 超過原 2e-4 混合門檻都須失敗。

設計自審採用第二個獨立對照。針對原失敗前四個 token，固定後段 CPU 參考，依序改用某一階段以前的原生殘差，完整重播之後的歷史和同層 MoE shortcut。若只替換第一個 mixer 已能重現兩個 FP8 差異，支持早期殘差在此測例足以改變捨入。若不能，逐段記錄兩處座標各自的轉變，檢查結果是否單調，不將任何單次符合當成根因。零替換必須重現原失敗，最後一段應等於擷取輸入對照。此法借用 Basalt 的算子與狀態分離、TensorFold 的完整內容比對、Hyperflare 的有界讀取。所有替換只用於診斷，不能取代原驗收。

四鎖隔離 `basalt-r16ovp5g` build/test=0/0，沿用 `ptx-0147`（SHA-256 `a7e29a13d3d934933b24d5a353c81c81b200a22c8bacca3954eea53c981beb22`），報告 `9bd0318bf6f96b3a4339ccff4eb3c5841fc125d92092b308b95dce84fad3172e`。十九位置既有 GDP 累積報告與前次 JSON 完全相同。新測另加 `91 17 91 4095`，共 23 位置含七位置重播。九個邊界共 5,372,064 值對原生皆符合原門檻，reader、QKV、gate、decay/beta 投影逐位一致。gate norm、output、writer 最大絕對差分別為 2.861023e-6、7.152558e-7、4.470349e-8。writer 的 211,968 值中有 87,685 值逐位不同，下一個 dense reader 做 FP8 捨入後零差異。漏 gate 和漏殘差的 CPU 反例在 20/23、12/23 位置可辨。reset、cache、sentinel、輸入與擷取開關檢查通過。錯誤 GDP digest 如預期拒絕。五類證據與 manifest 齊備，scratch removed。

在原四鎖配方中重播 `OPENBLAS_NUM_THREADS=4 FLA_USE_FAST_OPS=0 python -B tests/gdp_writer.py gdp.py fused_recurrent.py op.py causal_conv1d.py /path/to/ptx-0147/kestrel-prefix "$CHECKPOINT" --replay`。選項 `--replay` 是針對上述失敗版本的定位測試，會核對既知反例。表中每次替換前四個 token 的整段原生歷史，再以相同的獨立 CPU 後段計算來源 12。前 3 個位置都沒有超界。

| 第 4 個 token 的計算起點 | 與原生 FP8 捨入不同的座標 | 來源 12 超界值／9,216 |
| --- | --- | ---: |
| 官方 embedding 起算、混合實驗第一 mixer 或原生至第一 mixer | 558、716 | 4,430 |
| 原生至 dense1、delta2、dense3、delta4、attention5、moe5 任一處 | 558、716 | 4,430 |
| 原生至 delta7、moe7 或 delta9 | 558 | 3,915 |
| 原生至 moe9 或 delta11 | 無 | 0 |

這排除「只將第一 mixer 換成原生值即足以重現兩次捨入」的假設。716 在 moe5 後重播恰落在 0.65625，delta7 後為 0.6562500596046448。558 在 delta9 後為 −0.9687500596046448，moe9 後為 −0.9687499403953552。此為前段和各自後段的共同效果，沒有證明 delta7 或 moe9 單獨有錯。定位測試通過仍重現原驗收失敗。

下一個原生實驗採用既有 wide 數值驗證模式的讀寫契約。原 `Session::step` 使用寬累加 reader／writer，但 `Shared::step` 合併兩分支後一律以 FP32 計算 writer。先只對候選 `--attention12` 的三個 MoE 使用既有寬 writer，維持 FP32 儲存與原尺度捨入。若仍超界，排除只統一寫回就足夠。比較完整原序列與舊執行檔，保留獨立 oracle、門檻、負例及既有十五模式，另核對未見序列。這是 SM120 數值驗證路徑，不能推論正式 backend 精度或效能。

原生 writer 單項介入 `basalt-vzm1zgjh` build/test=0/1，報告 `a9fe5325f4275bdf7753918144151fb71b80bc9fe80da187af5a1f73cc16b5b9`。Linux CTest 6/6，十五種舊模式十位置含重置逐位相同，來源 12 擷取輸入的局部參考通過。第 4 個 token 兩座標仍分歧，4,430 值超界，最大差 0.00465899。改變寫回不足以解決。下一輪固定 writer 變體，將 MoE 投影的 dot 累加套用 dense 已驗的寬累加後存 FP32，分別比較原模式、僅 writer 與共同介入。保持輸入權重格式、top-k、activation 及狀態不變，若仍失敗則不得當成修正採用。

四鎖隔離 `basalt-9o_s_1u3` build/test=0/0，CUDA 13.2 Release、SM120、300 W。僅 `--attention12` 對 router gate、routed BF16 down/up、MXFP4 選中專家、shared FP8 的矩陣投影採 FP64 累加，寫回沿用上一輪寬 writer。輸出仍存 FP32，未改原權重、top-k 規則、activation、GDP state、CPU oracle 或門檻。原 12 位置來源 12 的 110,592 值通過，最大絕對差 1.14648382e-6；四類反例 12/12、12/12、9/12、9/12 可辨。獨立 KV、reset、七種無效輸入、十五模式逐位回歸及 Linux CTest 6/6 通過。第 4 個 token 兩個 FP8 差異消失，但上游最大誤差升至 9.83996407e-7，無法用這一組判斷普遍改善。執行檔 SHA-256 `558cbae794482492b39c7ee7e6b8390f39b60f1f90c3f6f9a21e45a92b7e9551`，報告 `61d450eeff1d323caa95db34c4cfee5861d02d31f15086c36e464a1d4021c4c7`。

追加 `python -B tests/prefix_replay.py /path/to/kestrel-prefix "$CHECKPOINT"` 僅由官方 embedding 獨立計算，逐段核對三路殘差、三組 shared 及來源 12，另驗原生重播。四鎖 `basalt-khz3fsqr` build/test=0/1，報告 `d5c3b25c6c869c83850f7a02032eace0162dc83de92e42f3fbf0dabf04ae1665`。第一組 91、17、91、4095 通過。第二組 8123、1001、0、42、17777、1 的 shared 有 3,009/3,072 個值超界，最大差 0.09380658。舊版中點反例重播和新舊版第一 mixer 局部對照均通過。這個新反例否決「原始 12 位置通過就可推論新版跨層精度已穩定」。下一步在相同序列、相同原門檻比較兩個版本，記錄首個 shared 分歧的來源組、位置及動態 FP8 捨入。如果將原生殘差交給獨立 shared 並未消除超界，回查 shared 內部投影與 activation 的儲存邊界。

新舊版同題 `basalt-s80fl19h` build/test=0/1，報告 `bdb9c2e6da6fc251a93d44ea82b55a5635b5d11e22e798321b925ad5e1b21f81`。兩者都在第 4 個 token（42）來源 9 shared 的 reader 座標 2828 跨過 0.78125，獨立 CPU 為 0.7812499403953552、原生殘差重算為 0.7812500596046448。兩版同樣有 3,009 值超界，同輸入 shared 重算則零超界。可排除只更改 shared 內部投影即能避免這個分歧。接著沿用前述 GDP 與 gate norm 局部微差證據，只對新模式的 DeltaProduct 更新、query dot 和 gate norm 使用寬累加，保留 FP32 跨 token 狀態、卷積、投影儲存與原 activation 捨入，原題及新增兩組必須同時通過。若再失敗，保留並回查最早的差異來源。

寬 GDP 介入 `basalt-6s0xrx8f` build/test=0/1，報告 `205d08eb0ff3c82ac27a7d2011f160c540d04044338e37b034ff51fea029db7e`。原題座標 558 再次跨界，4,416/9,216 值超界，最大差 0.00453152。第一組新增序列也在位置 1 來源 5 shared 失敗，2,879/3,072 值超界。十五模式逐位回歸仍通過。撤回該介入，保持原先 FP32 的卷積、GDP、gate norm，改檢查 MoE 兩端與矩陣投影之間仍採 FP32 的 shortcut reader、選中專家加權和及其 RMS 累加。用同一模板參數傳遞驗證模式的累加型別，保留排名、權重、暫存、公開輸出及所有舊模式。若兩組失敗案例不能同時通過，不以其中一組的改善代替另一組。

## 官方 convolution→GDP 的獨立狀態累積

本段接續同輸入 recurrence，新增 `tests/gdp_cumulative.py`。固定既有官方來源與 binary，從 native 擷取第一 mixer 的 projection 及 ab；官方 convolution cache 與 GDP state 各自從零開始、跨 token 自持，禁止每位置注入 native state。獨立 CPU FP64 參考亦從零跨 token 累積 convolution history、SiLU、normalization 與三次 Householder 更新。FP32 input/cache/state、PDL 關閉、FLA fast ops 關閉，原 atol=rtol=2e-4 不變。三段固定序列十二位置加七 token reset 重播，驗 cache shift 精確、sentinel、輸入不變及 reset 逐位；每個非首 token 的清空 GDP state 錯誤 CPU 模型須可辨。

設計自審：競爭解釋為同輸入的局部通過無法延伸到獨立狀態累積，或首 mixer 的累積仍在門檻內而偏離發生於後續運算。前者由獨立 CPU 累積對照否證，後者須另外追蹤跨層資料流，不能由本段單 mixer 通過推定。native projection/ab 仍是受控輸入，這不是完整獨立 forward；resolved config、BF16 路徑及原完整前綴驗收保留待驗。重用 Basalt 算子／狀態分離、TensorFold 內容與 reset 對照、Hyperflare 有界資源方法；來源與授權沿用前次固定原檔，不移植三引擎程式。只新增診斷與文件，不改 native、完整 oracle、權重或門檻。失敗完整保留，PR #25 未達完整驗收前保持草稿。

首輪 `basalt-7mb0_ulx` build/test=0/1，report SHA-256 `44d7c5929f10ab7d0706f7c50d3372aa52676d33d1ce2d99ce282596124b0324`：清空 GDP 狀態的 CPU 反例在某非首位置低於原門檻，否決「每個非首 token 都具狀態辨識力」的測試設計假設。該輪未完成十九位置，不能計通過。修訂診斷為逐位置量出 GDP 清空的超界數與最大效應，明列無辨識力位置；另以清空 convolution history 作獨立控制，每非首位置須超界。GPU/CPU 正對照、cache、sentinel、reset 及原完整驗收門檻完全保留。此修訂不使原反例成立，只取得其適用範圍。

2026-12-21 最終四鎖隔離 `basalt-4uth7kmd` build/test=0/0：SM120、PyTorch 2.15.0+cu132、300 W，十九位置共 4,085,760 個 convolution/state/delta 值對獨立 CPU FP64 累積參考通過，最大絕對差 `3.8621136866368033e-7`；對 native 零超界、最大差 `2.384185791015625e-7`，仍有 3,077,727 值逐位不同。cache shift 精確、sentinel 與輸入不變、官方獨立狀態 reset 逐位通過。清空 GDP state 的 CPU 反例在十五個非首位置中十三個可辨；position 8／10 的最大效應分別 `1.714343224992872e-6`、`2.1617330533251627e-6`，低於原門檻，明列為無辨識力。清空 convolution history 在十五個位置全部超界。這些反例是 CPU 錯誤模型，不聲稱修改官方 kernel 執行過。

最終 report SHA-256 `b68bb54219e25bb10c0e28ad1d2487b44863bfdf07f6c6494964597f6e0268f9`；兩輪五類證據與 manifest 完整、scratch removed。既存 `ptx-0147` binary 未重編，官方 Triton kernel 在隔離 runtime 實際執行。本機 AST、diff 與 CTest 4/4 通過。測後無相關程序／四鎖持有者，顯存 17 MiB、32°C，Basalt inactive／disabled／Restart=no。

方法回饋：同輸入局部通過之後，必須讓受試算子自持狀態，才能檢驗累積；但清空狀態不保證每個自然輸入都有超界效應，反例須報逐位置辨識力。本段只證明第一 mixer 在受控 projection/ab 下的狀態組合，尚未接入完整獨立 projection／gate norm／output／residual。原完整前綴 position 3 的 4,430/9,216 超界、最大差 0.00465905 仍引用同一 binary 既有收據，未重跑完整前綴／十六模式。下一段將第一 mixer 的 gate norm、output projection 與三路殘差逐段納入獨立累積資料流，定位首個跨層偏離；不得把第一 mixer 局部通過推論為完整前綴正確。TASK-005 未驗收，PR #25 保持草稿，resolved config 仍待驗。

## Checkpoint convolution 的同輸入對照

本段計畫及設計自審：新增 `tests/gdp_checkpoint_convolve.py`，重用已核實的官方 convolution digest、既存 PyTorch runtime 與原四鎖入口。固定第一 mixer 的 checkpoint taps 和三組 token，先擷取 native projection 及 convolution probe，再把相同輸入交給官方算子；分別量測 FP32／BF16 input、cache 與 SiLU 開關八組。獨立 FP64 taps 累加參考考慮各自的輸入及 history 儲存邊界，僅 FP32 基線要求原 `2e-4` 混合門檻通過；BF16 變體保留超界數，不能作模型驗收。cache shift、out-of-place 輸入、reset 逐位及清空歷史反例必須通過。若 FP32 仍與 native 不同，否定「同為 FP32 儲存即保證算術逐位相同」；若 BF16 超界，不把改 dtype 當成修復。這沿用 Basalt 算子／狀態分離、TensorFold reset 與 Hyperflare 有界載入方法；擷取輸入僅定位算子，不能取代完整前綴獨立 oracle。原 CUDA、門檻、AC-013 failed 及 PR #25 草稿維持，未測 resolved model config 或 GDP recurrence。

重播：`OPENBLAS_NUM_THREADS=4 python -B tests/gdp_checkpoint_convolve.py /path/to/pinned/causal_conv1d.py /path/to/kestrel-prefix "$CHECKPOINT"`。

2026-12-21 RTX PRO 5000、既存 PyTorch 2.15.0+cu132，原四鎖隔離 `basalt-t2vln786` build/test=0/0：八組各 321,024 值，共 2,568,192 值符合考慮 wrapper cast 的獨立參考，最大絕對差 0.0001220703125。cache shift 精確、native stdout 不變、官方與 native reset 逐位重播、120 個清空歷史反例及來源 digest 拒絕通過。沿用已保存 `ptx-0147` binary，未重編 native；Triton 在此次隔離環境編譯官方 kernel。

| input／cache | SiLU 關：與 native 超界數 | SiLU 開：與 native 超界數 |
| --- | ---: | ---: |
| FP32／FP32 | 0 | 0 |
| FP32／BF16 | 19,979 | 6,313 |
| BF16／FP32 | 30,118 | 12,180 |
| BF16／BF16 | 30,118 | 12,180 |

FP32 同輸入官方與 native 雖未超界，仍分別有 85,887／115,259 個值逐位不同，最大差 4.76837158e-7／2.38418579e-7；因此同為 FP32 不足以保證逐位一致。官方 wrapper 的 `x = x.to(conv_state.dtype)` 會在算子前改變當前 token：FP32 input／BF16 cache 若獨立參考漏此 cast，SiLU 關／開分別有 7,096／2,112 值超界；補入已讀取的來源契約後兩者均為零。這是新取得的可執行精度邊界，不能從 cache 名稱推定只影響歷史，也不能據此決定 Kestrel 生產 dtype。完整 resolved config 及 GDP recurrence 仍待驗。

初輪 `basalt-4vtyjttj` 保留漏 wrapper cast 的參考反例。中間 `basalt-4scrn_wn` 的主要 dtype-aware 比較通過，但漏 cast 的統計誤用更新後 history，該欄不作證據；修正為更新前 history 後重跑取得上述最終數字。三輪五類證據完整、scratch removed，最終 report SHA-256 `59cfa390ff9adcb5c67083256d40b123451bbd34be40b2a4a0a1942396a8c545`。本機 CTest 4/4、Python AST、diff 檢查通過。測後無測試程序，顯存 17 MiB、33°C、300 W，Basalt inactive/disabled/Restart=no。完整前綴仍沿用相同 binary 的 4,430/9,216 超界失敗收據，本輪未重跑完整前綴或十六模式，AC-013 維持 failed。下一段固定官方 GDP recurrent 來源與依賴，沿用本次已核實的卷積輸入／輸出邊界，建立最小狀態遞迴對照，再決定共同 forward 修正。

## 既存 PyTorch runtime 與官方 Householder 展開

本段計畫與設計自審：前輪僅查系統 Python 及 NumPy venv，不能推定整機缺少 PyTorch。本輪有界查找既存環境，選 `/home/msz/muse-1219/bf/bin/python`，原四鎖與隔離入口不變。新增 `tests/gdp_layout.py`，先檢查固定官方 GDP 全檔 digest，再僅擷取 `_expand_householder_updates`，以真實 CPU／SM120 tensor 執行。獨立 Python 索引 oracle 驗 token→Householder→head 排列、只有首步衰減及末步 query、dtype、strided 輸入、重播及輸入不變；同長錯序、query 提早及每步衰減反例須可辨。固定 24 heads、128 維、1/7 tokens、1/3 updates、FP32/BF16 與連續／非連續輸入。不載入模型、不執行投影或遞迴，通過僅能建立後續最小官方算子對照的 runtime 與資料排列基線。

重播：`python -B tests/gdp_layout.py /path/to/pinned/gdp.py`，須已有可執行的 SM120 PyTorch。沿用 Basalt 算子與狀態分離、TensorFold 同長不代表同內容、Hyperflare 有界載入的驗證觀念；本段不改 CUDA、FP64 oracle、原門檻或 AC-013 的失敗結果。

2026-12-21 原四鎖隔離 `basalt-_vjkwepn` build/test=0/0（build 只準備腳本和來源，無 CUDA 編譯）：既存環境為 PyTorch `2.15.0+cu132`、CUDA `13.2`，實際裝置 capability `[12,0]`。32 組、2,371,584 個值均逐項完全相等，48 個錯誤反例可辨，重播相同且輸入未改；digest 錯配另以 exit 1 拒絕。這已證明可用 runtime 存在並實際執行固定官方 helper，排除「必須先安裝 PyTorch 才能建立最小對照」這個前置假設。沒有載入完整 vLLM，resolved quant_config、convolve cache dtype、融合選擇及 GDP 遞迴仍未執行。

五類證據與 manifest 完整，scratch removed；report SHA-256 `e43386ea030b3312bee413e2a56d6e0dfb7787cd2c115e926f1b3f4d473da307`。本機 CTest 4/4、Python AST 與 diff 檢查通過。測後無相關測試程序及四鎖持有者，顯存 17 MiB、31°C、300 W；Basalt inactive/Restart=no，對應服務 inactive/disabled/Restart=no。原累積 4,430/9,216 失敗未重跑，AC-013 維持 failed、TASK-005 未驗收、PR #25 保持草稿。下一段重用此 runtime，固定官方 causal-convolution／GDP recurrent 實作與依賴，先執行最小獨立算子，再判定投影及 cache 邊界；helper 排列通過不構成數值修復。

## 固定版官方 dispatch 分支核對

本段計畫及設計自審：接續上一輪 dtype 未定事項，用 `tests/gdp_dispatch.py` 對官方 `16916ca8`、SHA-256 `9ebe8e459f49a91a97efcae263511f48df8dcc3a25cf14b0d84a7f399059f3b9` 的 GDP 原檔先核對 digest，再以 AST 擷取融合選擇方法及 BF16 helper 准入算式執行。只提供合成 metadata／platform 介面，不載入或仿造 GPU 算子。獨立允許集合對照 prefill、decode、spec mismatch、piecewise graph、LoRA、batch invariant、kernel width、Cake 支援及 logits 上限；另涵蓋 SM90、SM100、SM103、SM120、helper 可用性、dtype 與 hidden alignment。來源 digest 不符須拒絕。沿用三引擎的算子與狀態分離驗證觀念，不從單一 selector 通過推定官方運算已通過。

重播：`python3 -B tests/gdp_dispatch.py /path/to/pinned/gdp.py`。分支測試須與遠端實際套件盤點、checkpoint quantization 分開回報：checkpoint 設定不能替代已解析的 vLLM quant_config，合成 metadata 不能替代一次實際 forward 的 dispatch。原 CUDA、FP64 oracle、門檻及原累積失敗保持不變。

2026-12-21 RTX5000 原四鎖隔離 `basalt-la7ks0nu`，build/test=0/0（build 僅複製測試及公開來源，沒有編譯 CUDA）。3,073 次融合選擇呼叫及 64 組 helper 條件通過，digest 錯配反例 exit 1 且命中指定錯誤。可用 decode metadata 仍會被 piecewise graph、LoRA、batch invariant、Cake window 不支援或 logits 大於 128 分別否決；SM120 不走這條 ll_bf16 helper，不能據此推定走融合 prep 或全部投影的儲存 dtype。

同次只讀取官方 `params.json`：動態 block FP8 activation／weight、UE8M0 scales、block 1×32、attention projections 量化；GDP 24 value heads、3 Householder、conv width 4。這些是 checkpoint 欄位，不是已建構的 vLLM config。受管測試使用的系統 `python3` 未安裝 torch、vLLM、FlashInfer；前輪 NumPy venv 也缺 torch。本次未遍歷其他環境，未安裝套件，未執行官方 forward；hidden/cache dtype、Cake 支援與實際 dispatch 仍未確認。下一段需先查既存可用 runtime 或建立隔離的最小算子參考，取得可執行的邊界對照；不得把合成分支測試當數值修復，亦不得宣告整台主機沒有 runtime。

五類證據及 manifest 完整，scratch removed；report SHA-256 `526fa0aa442a3a5718dd26779b23be949b80f918621b3544a93c261c75ffd231`。測後無測試程序／四鎖持有者，顯存 17 MiB、31°C、300 W 上限，Basalt inactive/Restart=no，對應服務 inactive/disabled/Restart=no。本機 CTest 4/4 通過；本輪沒有重跑 CUDA／完整前綴，AC-013 維持 failed、TASK-005 未驗收、PR #25 草稿。

## 投影 dtype 的條件式對照

2026-12-21 RTX PRO 5000 四鎖隔離 `basalt-qnrhay72`：build/test=0/0，build 階段只準備既存 `ptx-0147` 執行檔，並未重編。獨立 BF16 網格檢查 205,836 筆通過。五組變體各十二位置均完成量測及 reset 逐位重播；只有未介入的 FP64 baseline 要求與既有 mixer 逐位一致及局部原門檻通過。原六組 FP32 儲存介入重跑通過。以下每列為十二位置共 110,592 個殘差值，BF16 變體的超界如實列出，不算通過原生數值驗收。

| 只改投影輸出儲存 | 超出原 2e-4 混合門檻值數 | 最大絕對差 |
| --- | ---: | ---: |
| FP64 baseline | 0 | 4.24963e-8 |
| QKV BF16 | 535 | 0.000495186 |
| gate BF16 | 121 | 0.000416722 |
| decay/beta BF16 | 0 | 0.0000575260 |
| 六個投影均 BF16 | 1,180 | 0.000573750 |

QKV／gate 單一介入已增大局部差異，否定「補該 cast 就足以符合現有 FP64 對照」；decay/beta 未超界也不代表其符合官方執行契約。此為 Basalt 算子／狀態分離方法的另一個 Kestrel 反例：先核實實際 backend 的配置及融合分支，不能從權重 dtype 或跨模型經驗推定中間 dtype。TensorFold reset 契約持續覆蓋，Hyperflare 有界讀檔沿用本機 CTest 回歸；未聲稱三個上游跑過本測試。

首輪 `basalt-0r35dxfh` build/test=0/1：所選 NumPy 測試環境沒有 PyTorch，新實驗在 import 時退出；舊六組儲存實驗通過。沒有安裝依賴，改用獨立網格最近距離驗證後重跑。首輪 report SHA-256 `785d9cef07f9cb55548d2094f20d69eaa2c2dc64d1b5d0b0af746fddad97d755`，最終 `0db9e95f52f0ce63fc7e9f7b2a471aaf430594b7128a642e58a90eb7e1ffc523`。兩輪五類證據及 manifest 完整、scratch removed。原完整前綴失敗與十六模式逐位回歸引用相同 binary 的先前收據，未宣稱本輪重跑。原 CUDA、FP64 oracle 及門檻未改，TASK-005 未驗收、PR #25 保持草稿。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/mixer_projection_dtype.py build/gpu/kestrel-prefix "$CHECKPOINT"`，只依賴現有 NumPy。下一段先固定 SM120 官方路徑的 quant_config、hidden_states dtype、convolve cache dtype 及融合 decode 選擇，取得可執行的算子對照，才能決定生產算術修正。

本段計畫與自審：固定官方參考 `16916ca8` 的 `gdp.py`，`wqkv_gate` 接受 quant_config，`w_decay_beta` 不量化；小批次 BF16 helper 明確限制 SM90／SM100 family，不能直接套到 SM120。融合 decode prep 把 decay/beta 投影與非線性合併，非融合路徑另有 BF16 輸出 helper。因此「BF16 checkpoint 等於所有中間值 BF16」與「所有投影一律 FP32」都尚不是已核實的整體契約。convolve FP32 加總與 recurrent FP32 預設不代表 projection 或 conv history 必然 FP32。來源仍採上文固定庫及 Apache-2.0，僅重用驗證思路。

新增 `tests/mixer_projection_dtype.py`，獨立 embedding／reader 輸入，逐組只將 QKV、gate、decay/beta 以及全部投影輸出做 BF16 RNE 儲存；其餘算術保留 FP64。BF16 轉換對所有不溢位的有限中點兩側、正負零與固定隨機值，以完整有限 BF16 網格的 FP64 最近距離及偶數索引獨立驗證。原 `mixer_storage.step` 僅加可選投影 hook，預設算術不變，重跑既有六種介入以檢查相容。三組序列及 reset；FP64 baseline 逐位相等並保持原局部門檻，BF16 變體只量測原門檻超界數，不能將敏感性實驗的退出零當作數值驗收。若 BF16 單邊界使差異增大，否定「補該 cast 就能修復目前 FP64 對照」的假設，不能推定官方 backend 有誤。原完整前綴失敗沿用不變 binary 的收據，不改 CUDA、oracle 或門檻。下一個可執行修正須先固定 SM120 實際 backend 與輸入／輸出 dtype；不從來源註解推定量化配置。

## 儲存邊界實驗（接續 PTX 對照）

官方模型卡指向 Mistral 的參考實作。本輪固定該庫 `16916ca8d880553d3fa46e40715654c1b6d2f2c3`（與權重 revision 是不同基線），核對 Apache-2.0 根授權與檔案 SPDX 標頭，僅借用精度契約與驗證思路，沒有移植程式碼。`nvidia/gdp_decode_prep.py` 的 convolve 乘加使用 FP32；`nvidia/gdp.py` 的 cache dtype 選擇把 recurrent state 的 auto 設為 FP32，convolve state 則依 cache dtype。這不能證明 Kestrel 目前 FP32 投影與官方 BF16 投影等價，也不能把官方某一後端的融合次序當作所有後端的契約。

來源：[官方參考庫 GDP](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/gdp.py)、[decode prep](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/gdp_decode_prep.py)。現有 `prefix.mixer` 跨算子保留 FP64，所以局部誤差不能單獨判定哪邊符合官方執行精度。

本段計畫及設計自審：新增 `tests/mixer_storage.py`，以獨立 embedding 與 CPU reader 輸入，逐項插入 projection、convolve、state、output 的 FP32 儲存，另保留全 FP64 與全部儲存邊界兩組。state 在 decay 與每次 Householder update 後儲存；projection 歷史各自獨立。每個變體沿完整三組序列演進，不使用裝置中間值；全 FP64 結果必須與既有 `prefix.mixer` 逐位一致，所有變體及裝置 reset 逐位一致，局部維持原 2e-4 混合門檻。若單一邊界未消除位元差異，即否定該邊界足以解釋全部差異；即使全部儲存仍有差異，也不能歸因為儲存本身，因為 reduction、FMA 與非線性仍用 FP64。這是儲存敏感性實驗，不替換官方參考或完整前綴驗收，不修改 CUDA、既有 oracle 或門檻。沿用 Basalt 算子／狀態分離方法，同時保留 TensorFold reset 與 Hyperflare 有界載入回歸；不新增權重產物。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/mixer_storage.py build/gpu/kestrel-prefix "$CHECKPOINT"`。原 `tests/block.py --attention12` 失敗斷言必須另跑並如實保存。

2026-12-21 RTX PRO 5000、CUDA 13.2 既存 Release 執行檔（沿用 PTX 實驗的保存版本），四鎖隔離 `basalt-juc9dj66`：六變體各十二位置、合計 663,552 個第一個 mixer 殘差值符合既有局部門檻，獨立全 FP64 實作與既有 mixer 相同，reset 通過；十六模式逐位回歸通過。完整前綴仍是 position 3 的 4,430/9,216 超界、最大差 0.00465905，run build/test=0/1。report SHA-256 `0a4ce4e29e3b455f2d864c579dc84a02048510b6e7ecb85e6ae5650de95b2e27`。

| 單獨介入的 FP32 儲存邊界 | 十二位置轉 FP32 後與裝置不同的元素數 | 最大絕對差 |
| --- | ---: | ---: |
| 無（原 FP64） | 42,331 | 4.250e-8 |
| projection | 42,343 | 4.665e-8 |
| convolve | 42,586 | 4.157e-8 |
| recurrent state | 42,415 | 4.074e-8 |
| output | 40,289 | 4.481e-8 |
| 全部，另含 delta 與 gate norm | 41,455 | 5.071e-8 |

將 baseline 與 reset 斷言收緊為比較原始 bytes 後，`basalt-qp32mpy9` 重播全部六變體得到同樣數值、逐位 baseline 與 reset 通過，build/test=0/0。此成功只涵蓋儲存實驗；不覆蓋前一個 run 的累積失敗。測試 SHA-256 `fa8e608db7c92c6120513cbfe26111ddf49c80540486f852cb8cfa18fd687456`，report SHA-256 `93a3fccc877db6cde3e8b52a949662d0fba5254d9d6d0979174139493fdd1e69`。本機目前 worktree CTest 4/4；遠端既存 `t37-20261220/build/gpu` 的四項 CTest 4/4，該舊建置未含後加的 lora-format、checkpoint-fd，因此不聲稱本輪 Linux 現行六項重建通過。本輪沒有修改 C++／CUDA，重用二進位不代表重新建置。

首輪 `basalt-ekau47ok` 因本機 rsync 相對路徑錯誤未送入新增測試，mixer_exit=2；其十六模式回歸及累積失敗仍有獨立收據，但不算儲存實驗結果。修正為絕對路徑並驗證後才取得上述兩輪結果。三輪五類證據完整、scratch removed；測後無測試程序與四鎖持有者，Basalt inactive/disabled/Restart=no、顯存 17 MiB。

反例回饋：單純在 FP64 算式間補 FP32 儲存，甚至一次補齊全部所列邊界，仍不能重現 native 浮點算術。位元差異數較少不代表跨層 FP8 捨入會比較正確，不能據此選 output cast 作修復。下一段應依固定官方實作核對投影／cache 的實際 dtype 與 convolve、state reduction 的原生算術契約，建立獨立參考後決定最小修正；完整 FP64 前綴失敗須保留，不能將這些局部敏感性結果當成官方精度等價。PR #25 維持草稿、TASK-005 未驗收。

PR #24 之後先核對來源 12 的四份投影、尺度與 connection，建立可重用的短因果 CPU oracle。使用明確的合成三路殘差，固定 atol=rtol=2e-4，七個位置驗有限輸出、reset 逐位、漏權重捨入、漏 activation 捨入、清空 KV 與混入第 5 組 KV 的反例。這些輸入不是共同 forward 的第 11 組輸出，不宣稱整層或 CUDA 驗收。

計畫及設計自審：接續 CUDA 時，Layer 應以顯式 mixer 類型選投影形狀，Session 為每個 attention 分別保存 keys、values 和 position。reset 必須把所有 cursor 歸零，第 5 組原路徑逐位不變。不能只把 `index == 5` 改成同時接受 12，否則兩層將共用 KV。第 11 組沒有 FFN，後面直接進第 12 組，該組自己的 routed shortcut 仍在 mixer 前讀。先驗第 12 組 mixer，再接同組 MoE；長文 sparse indexer、logits 與生成仍待驗。

借用 Basalt 的算子／狀態分離、TensorFold 的相同長度不代表相同內容，以及 Hyperflare 的有界載入原則。競爭解釋為來源 FP8 邊界錯誤或跨層 KV 污染，以上各自的反例須可辨，失敗保留並回到設計。沿用原四鎖與隔離入口，Basalt 停止。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/attention12_ref.py "$CHECKPOINT"`。

2026-12-21 在 RTX5000 原四鎖入口執行 CPU 參考，`basalt-pgelfq82` build/test exit 0：七位置、64,512 個值有限，reset 重播逐位一致；漏權重／activation 捨入各 7/7，清空 KV 6/7 可辨（首位置沒有歷史）。保留相同 KV 長度但混入第 5 組內容的反例可辨，補足只驗游標長度的缺口。未使用 CUDA 或共同前綴輸入；這不是 CUDA、整層或整模等價證明。成功 scratch 已移除，Basalt inactive/disabled/Restart=no，顯存 17 MiB。

原生候選已加入 `--attention12`：Layer 顯式保存 dense、DeltaProduct、attention 類型；來源 5 與 12 分別配置 KV、容量和游標，reset 歸零全部游標。來源 11 後直接進來源 12，尚未追加來源 12 的 MoE。

2026-12-21 原四鎖隔離 `basalt-a339uuun`，CUDA 13.2 Release 建置通過並確認 `sm_120.cubin`；完整 CPU 前綴比較在第 4 個 token（position 3）失敗。固定 `atol=rtol=2e-4` 下有 4,430/9,216 值超標，最大絕對差 0.00465905。沒有放寬門檻或合併候選；此 run 缺完整報告，原始 test.log 與 scratch 保留。

分離實驗 `basalt-qrwtwu_r` 沿用同一已建置二進位，`tests/attention12_cuda.py` 以裝置來源 11 殘差為輸入，獨立重算來源 12 的 CPU attention。12 位置、110,592 值符合原門檻，最大絕對差 4.01598097e-7；reset 逐位一致，漏權重捨入、漏 activation 捨入、清空歷史分別 12/12、12/12、9/12 可辨。這證明擷取輸入下的局部運算，不能取代完整 CPU 前綴等價。十五種既有模式在九位置及 reset 下逐位不變，Linux CTest 6/6、本機 4/4 通過。完整前綴仍失敗，build/test=0/1；五類證據完整，入口已清理 scratch，report SHA-256 `3c7949ecfe77e572fb4a396a2155f0f09e2369972012021df5b5310f4fb8f0f2`。

定位實驗 `basalt-ejxwktql` 保留失敗斷言：前四個 token 的來源 11 殘差最大差分別為 1.09141526e-6、5.79905402e-7、8.73171498e-7、7.58636657e-7；用同一 CPU reader 比較兩份殘差，動態 FP8 捨入後不同的輸入值數為 0、0、0、2。這直接支持上游微差跨過 FP8 邊界的解釋；上游第一個差異算子及完整精度契約仍待定位，不能據局部通過宣稱累積等價。

診斷過程另有 `basalt-e12iuxlp` 的 trace reshape 寫錯（49，正確為 45）及 `basalt-jj8kkbhp` 的非阻塞鎖拒絕 exit 42；都未當作模型結果。修正測試 shape 後才取得上述局部結果，鎖持有測試退出後才重跑定位，歷史收據保留。

重播局部檢查：`OPENBLAS_NUM_THREADS=4 python3 -B tests/attention12_cuda.py build/gpu/kestrel-prefix "$CHECKPOINT"`。完整比較：`OPENBLAS_NUM_THREADS=4 python3 -B tests/block.py build/gpu/kestrel-prefix "$CHECKPOINT" --attention12`，目前預期重現 position 3 失敗。技能回饋：逐層誤差小於門檻不保證下一個 FP8 算子仍連續；保留完整前綴與擷取輸入兩種對照，後者不能替代前者。這是 Kestrel 的獨立反例，不是上游引擎實測。

下一段先記錄兩個捨入分歧的座標與尺度，沿前綴回查 FP32 儲存與 reduction 邊界，修正有證據的精度契約差異後重跑原失敗、鄰近 token 及未見序列。PR #25 保持草稿，不接後續 MoE，TASK-005 尚未驗收。

本輪診斷計畫與自審：保留完整前綴原斷言、CUDA 執行檔與全部門檻，只擴充失敗前的觀測。逐階段比較 CPU 結果轉 FP32 與裝置儲存的位元，另以「CPU 原殘差／只將最後殘差轉 FP32／裝置擷取殘差」三份輸入經同一 reader、動態尺度及獨立查表，比較分歧座標。若第二份已重現分歧，支持最後寫回儲存；只有第三份分歧則需回溯更早算子。這項對照不替換原 oracle，也不把擷取輸入當累積驗收。

2026-12-21 RTX PRO 5000、CUDA 13.2 Release，原四鎖隔離 `basalt-6uid4xk_`，重用候選 SHA-256 `a3206cefebb97bccbf7b03bee6741efea0b86584b761883e4e9ab31951e5f770`。build/test=0/1，原 position 3 的 4,430/9,216 超標與最大差 0.00465905 完整重現；新增診斷正常完成，失敗未轉為通過。report SHA-256 `8060da39247dd48ca4d1b7264d276c8f3f143de6caf0efb23b493b314d903a5b`，五類證據與 manifest 保存，scratch 由入口移除。

| position 3 座標 | 32 值組號 | CPU／裝置 reader 輸入 | 共同尺度 | CPU／裝置捨入輸出 |
| --- | --- | --- | --- | --- |
| 558 | 17 | -0.9687501192092896／-0.9687498807907104 | 0.0078125 | -1.0／-0.9375 |
| 716 | 22 | 0.6562498807907104／0.6562501192092896 | 0.00390625 | 0.625／0.6875 |

兩組尺度相同，分別跨過 -0.96875 與 0.65625 中點。只將 CPU 最後殘差轉 FP32 時，position 0–3 的捨入分歧皆為零；裝置擷取輸入則為 0、0、0、2。這否定「只補最後一次 FP32 cast 就能解決」的假設。position 3 embedding 逐位相同，第一個 mixer 寫回後已有 4,231 個 FP32 值不同，最大絕對差 2.93812034e-8；至來源 11 為 7,803 個值不同、最大差 7.58636657e-7。計數是位元不同的元素數，不是個別 bit 數。此結果只定位到第一個可觀測階段，尚未區分其中 reader、投影儲存、convolve、DeltaProduct reduction 與 writer；不能推定最早 kernel 錯誤。

下一段需在第一個 mixer 的上述邊界增加中間值觀測，以同一擷取輸入和獨立精度參考逐段區分 FP32 狀態／非線性與 reduction 的影響，再決定修正位置；不猜測改成全 FP64、不移動捨入中點、不放寬門檻。Basalt、TensorFold 的狀態分離與 Hyperflare 的有界資源原則仍沿用；本輪新增的 Kestrel 反例是「最後殘差 cast 不足以修復跨層 FP8 分歧」，不是三個上游引擎的實測結論。

第一個 mixer 觀測設計與自審：以 `KESTREL_MIXER_TRACE` 明確指定診斷檔案，只觀察第零狀態槽的 reader、QKV 投影、gate、decay/beta、convolve、DeltaProduct 前後 state、query reduction、gate norm 與 output，保持 stdout 與原 kernel 算術。每次同步回讀只保留單個有界 buffer；診斷可能改變耗時，因此不作效能證據。`tests/mixer_boundary.py` 使用相同裝置輸入、FP64 獨立計算各運算，分開核對 state update 與 query reduction，以否定「第一差異只在 writer」或「全由上游輸入傳遞」的解釋。state 參考使用擷取的前狀態，不把這項局部診斷當累積等價；原完整前綴斷言仍重跑並保留失敗。原序列、相鄰前綴、未見序列及 reset 均覆蓋，不改 CUDA 算術及門檻。

2026-12-21 RTX5000 四鎖隔離 `basalt-ww4mqko3`：CUDA 13.2 Release 建置及 Linux CTest 6/6 通過。新增診斷的 12 位置與 reset 通過，原完整前綴 position 3 仍為 4,430/9,216 超標、最大差 0.00465905，因此整個 run 為 build/test=0/1。五類證據完整、scratch removed；report SHA-256 `656cf869ce929a2aeed941147fe0723b4131ea602ef59a6f5b0b7afc64d257cd`。

| 相同輸入下的第一個 mixer 邊界 | 12 位置 FP32 儲存值不同總數 | 最大絕對差（未 cast 的 FP64 參考） |
| --- | ---: | ---: |
| reader | 0 | 2.28051534e-7 |
| QKV projection | 0 | 1.41950309e-6 |
| gate projection | 0 | 4.74326763e-7 |
| decay/beta projection | 0 | 7.81655515e-7 |
| convolve＋SiLU＋Q/K normalize | 118,191 | 1.19194403e-7 |
| DeltaProduct state update | 1,359,100 | 8.65508224e-8 |
| query reduction（擷取更新後 state） | 11,644 | 8.87099309e-9 |
| gate norm | 10,662 | 1.72815760e-6 |
| output projection | 0 | 2.37201604e-7 |
| writer | 0 | 1.06568273e-8 |

所有相同輸入局部比較符合原 `atol=rtol=2e-4`。零計數表示 FP64 計算轉 FP32 後逐位一致，並非與未 cast 的 FP64 零誤差。convolve 的歷史使用擷取的 raw projection；state update 使用擷取的更新前 state，query reduction 另使用擷取的更新後 state，避免把狀態誤差誤判為 reduction。這否定只有 writer 才產生微差的解釋，並在顯式 FP32 儲存的相同輸入實驗中把最早差異縮到 convolve 複合算子。但完整 oracle 保留 FP64 跨算子資料，因此仍不能從此表推定跨層 FP8 中點分歧全由 convolve 造成，也不能據此改寫 oracle 或宣稱 kernel 錯誤。

接續驗證應先拆出 convolve 的加總、SiLU、Q/K normalize 與 FP32 儲存，並分離完整 oracle 跨邊界保留 FP64 的影響；每次只改一個有證據的精度邊界，再重跑原失敗、鄰近及未見序列。局部參考通過和累積失敗必須並存。這是對 Basalt 算子／狀態分離方法的 Kestrel 反例回饋，未聲稱三個上游引擎執行過本測試。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/mixer_boundary.py build/gpu/kestrel-prefix "$CHECKPOINT"`。診斷檔為 little-endian FP32，欄位順序與固定大小由測試的 `FIELDS` 定義；只適用本版固定 geometry，不作正式輸出介面。

回歸隔離 `basalt-4l11w1eo` build/test=0/0：16 種模式（含未驗收的 attention12）在八位置與 reset 下，與新增觀測前的候選逐位一致；另驗 trace 開／關 stdout 相同及診斷檔大小。這證明行為保留，不代表 attention12 數值等價。Linux CTest 6/6、本機 4/4、Python 語法與差異檢查通過。report SHA-256 `5ebe3816aaaa84abd58216b48fb1d8ecf1a75b75eb5d6f43cfe238cf3898daf5`；保存執行檔 `/home/msz/Kestrel/artifacts/mixer-0118/kestrel-prefix`，SHA-256 `a97c85ce4f09bdc6bf8f34be3441fd9153a0c6708c66b077fb5cdd54122729e3`。兩次入口 scratch 均清理；測後無相關程序或鎖持有者，顯存 17 MiB，Basalt inactive／disabled／Restart=no。PR #25 保持草稿，TASK-005 及完整文字生成仍未驗收。

convolve 拆解計畫與自審：用獨立診斷 kernel 在原 convolve 執行前唯讀相同 raw projection、history、BF16 taps，輸出加總、SiLU、normalize scale 與結果。原 convolve 不修改；診斷結果必須與原 kernel 逐位相等，否則不能用它歸因。另以 FP64 oracle 對三個擷取邊界逐段比較，避免把前段微差傳到後段後誤認為新的來源。固定原三組序列與 reset，保留原累積失敗，回歸十六模式與觀測開關 stdout。若加總已不同，排除僅 SiLU/normalize 的解釋；若加總一致而 SiLU 不同則定位非線性，normalize 用擷取 SiLU 獨立計算。診斷不作效能或累積等價證據。

2026-12-21 原四鎖隔離 `basalt-t8eq050s`，CUDA 13.2 Release，build/test=0/1。`tests/convolve_boundary.py` 的十二位置、reset、probe 與原 convolve 結果逐位一致、觀測開關 stdout 一致全部通過；十六模式各八位置含 reset 與前候選逐位相同，Linux CTest 6/6、本機 4/4 通過。完整前綴原 position 3 仍有 4,430/9,216 值超標，最大差 0.00465905；沒有放寬判定。五類證據與 manifest 已保存，scratch removed，report SHA-256 `89420485f59c7890bb779c77f5b0f298a5be22dbe8aecdd64e4398d0e82bfc7c`。

| 擷取輸入的獨立 FP64 對照 | Q／K／V 轉 FP32 後不同元素數（十二位置合計） | Q／K／V 最大絕對差 |
| --- | --- | --- |
| taps 加總 | 7,000／20,363／9,438 | 2.23e-7／3.08e-7／1.45e-7 |
| SiLU（擷取加總） | 16,014／48,535／23,929 | 1.12e-7／2.03e-7／8.20e-8 |
| normalize scale（擷取 SiLU） | 11,520／33,664／0 | 5.43e-5／7.81e-5／0 |
| normalize 乘積（擷取 scale） | 0／0／0 | 2.91e-8／2.98e-8／0 |

所有局部比較符合原 2e-4 混合門檻；scale 以每個元素重複列出，計數不是獨立 head 數。加總已不同否定「只由 SiLU 或 normalize 產生最早差異」，而相同儲存輸入的最後乘法轉 FP32 逐位相等。這不代表其中任一實作違反官方精度契約，也未證明只改 convolve 可修復跨層中點。下段應把 FP32 加總次序／FMA 與 FP64 跨算子儲存分離，對照官方來源的 dtype 與算術邊界，再選擇有證據的最小修正。不得以改 oracle 為了通過取代契約核對。

重播：`OPENBLAS_NUM_THREADS=4 python3 -B tests/convolve_boundary.py build/gpu/kestrel-prefix "$CHECKPOINT"`。另設 `KESTREL_CONV_TRACE` 時，little-endian FP32 每個位置四個 16,896 值平面依序為 taps 加總、SiLU、scale、結果；只觀察第一個 mixer。診斷額外 GPU buffer 264 KiB，不作時間或顯存基線。此為 Kestrel 的失敗方法回饋：算子／狀態分離仍須再拆非線性與 reduction，局部門檻通過不能證明 FP8 組合連續；未將它冒充 Basalt、TensorFold 或 Hyperflare 的實測。TASK-005 未驗收，PR #25 保持草稿，不接後續 MoE。

後續最小對照：只擴充診斷參考，按 native「當前投影乘最後 tap，再累加三個歷史 tap」次序各計算 FP32 FMA 與乘加分離模型，與擷取加總比較。BF16 tap 與 FP32 raw projection 乘積最多 32 位有效數，用 FP64 計算一項乘加後轉 FP32 模擬 accumulator 邊界。若 FMA 模型逐位且分離模型不同，支持融合乘加的算術邊界解釋；若兩者都不同，須查 compiler 的實際指令或次序，不能把近似模型當契約。兩模型皆不替代完整 FP64 oracle；原累積失敗沿用相同 native 來源及建置參數的既有收據，不為診斷模型重跑不變的數值驗收。

隔離 `basalt-we0mwfxb` build/test=0/0，十二位置與 reset、probe 逐位、stdout 開關及所有邊界局部門檻通過。兩個新模型卻都未逐位：FMA 模型 Q/K/V 分別 2,079／6,143／2,979 個不同元素，乘加分離模型為 6,685／20,696／10,447；最大差分別不超過 2.39e-7、4.77e-7。這否決「按來源順序模擬 FMA 就完全解釋 taps 加總」的假設；局部門檻通過不將該假設轉為成立。沒有修改 CUDA 運算或完整 oracle。第二次 native 來源與建置參數相同，路徑不同且執行檔雜湊不同，完整累積失敗與十六模式回歸仍引用第一次收據，不宣稱第二份 binary 重跑過它們。

第二次五類證據完整、scratch removed，report SHA-256 `49fd1100cdb3a557537c08d4b0a8d63b3cb3a87860fc45731bdb6a2f8c828a79`；保存 `/home/msz/Kestrel/artifacts/conv-0135/kestrel-prefix`，SHA-256 `ad6d4692f849072753f0e2372c120916c13c08c8fbc72fbfface64e71434d81a`。現有 CUDA 工具鏈未提供 `cuobjdump` 或 `nvdisasm`，未自行安裝。下一段可在隔離入口以相同來源保留編譯 PTX，核對實際乘加次序，再與官方參考的 dtype／儲存邊界交叉核對；不可直接假定原始 C++ 的算式次序就是編譯結果。

PTX 實驗計畫與自審：固定相同來源、CUDA 13.2 Release 與四鎖，只加入 `--keep --keep-dir` 保存編譯器中間產物。若實際 PTX 改變首兩項的融合邊界，新增該次序的獨立 FP64 單步乘加、FP32 累加模型，要求十二位置與 reset 逐位；保留前次兩個非逐位模型作反例。新模型不得替代完整 FP64 oracle，也不改 kernel、尺度、中點或 2e-4 門檻。重播完整前綴失敗及十六模式回歸，區分解釋局部加總和修復累積等價。官方算子 dtype／儲存契約尚未核實前，不以模型吻合為由修改運算精度。

2026-12-21 四鎖隔離 `basalt-lwq0lwsu` build/test=0/0：保留 CUDA 13.2 Release 的中間 PTX、Linux CTest 6/6 與原十二位置診斷通過。`prefix.ptx` SHA-256 `a538d884bc92f3bf34cb901ba50b463eb0269edcc871dd5f03a5e367b124567e`，位於該 run 的 `evidence/artifacts/ptx/`。原 convolve 及 probe 的 PTX 均先 `mul.f32(history0, tap0)`，再 `fma.rn.f32(current, tap3, accumulator)`，最後依序 FMA history1/tap1、history2/tap2。前次假設先將 current/tap3 乘積轉 FP32，與實際融合邊界不同。此處核對的是 PTX，未取得 SASS，不宣稱完成機器碼反組譯。

新增 `*_ptx_fma_sum` 模型保持前兩個失敗模型，另要求新模型逐位一致。在隔離 `basalt-5z0gjnot` 重用上一 run 保存的二進位 `/home/msz/Kestrel/artifacts/ptx-0147/kestrel-prefix`（SHA-256 `a7e29a13d3d934933b24d5a353c81c81b200a22c8bacca3954eea53c981beb22`），十二位置 Q/K/V 共 202,752 個 taps 加總值全部逐位相同，reset 與 probe/original、stdout 開關一致。前次來源順序 FMA 仍有 2,079／6,143／2,979 個不同，乘加分離仍有 6,685／20,696／10,447 個不同，保留作負面對照。新結果解釋本次輸入的局部加總差異，未證明 SiLU、normalize 或跨層累積等價，更不保證其他工具鏈的融合次序。

同一二進位的十六模式八位置含 reset 與 `mixer-0118` 逐位一致；完整前綴仍在 position 3 有 4,430/9,216 值超界、最大差 0.00465905，所以第二次整體 build/test=0/1（build 階段只準備既存二進位，非重新編譯）。原 2e-4 門檻與 oracle 均保留。第一次 report SHA-256 `fe4d91c20f6f1e94fb5bd4eb358e58e9956e68c1032c91707dfea75aec7de320`；第二次 `eeb9b4407b5d40157bd872a1fd0ef7b067de6a68d0dd21c67bd9ac94819010ea`。兩次五類證據完整、scratch removed。本機 `build/release` CTest 4/4、Python 語法與差異檢查通過；誤用 `build` 目錄曾回報零測試，未計為通過。測後無相關測試程序及四鎖持有者，顯存 17 MiB，Basalt inactive／disabled／Restart=no。

方法回饋：不能用 C++ 來源的乘加次序替代實際融合邊界；須先保留編譯產物，再以擷取輸入和獨立模型驗證。這是 Kestrel 的失敗假設與修正證據，不是 Basalt、TensorFold 或 Hyperflare 的實測。下一段核對官方參考的 dtype／儲存邊界，分離 FP64 oracle 跨算子保留與 native FP32 儲存的影響；僅修正有來源契約支持的差異，重跑原失敗、鄰近與未見序列。TASK-005 未驗收，PR #25 保持草稿，不接後續 MoE。

官方 GDP recurrence 本輪計畫及自審：延續 convolution 算子／狀態分離，新增 `tests/gdp_recurrence.py`，固定同版 `gdp.py`、FLA `fused_recurrent.py` 及 `op.py` 全檔 SHA-256。只擷取原 decode、Householder helper、autograd forward、FLA wrapper/kernel 及原預設 exp/log 分支，不改 kernel、不走 Cake、不推定 resolved config。來源 Apache-2.0/SPDX 與 FLA 原 MIT 版權標頭已核對，完整固定原檔留在隔離證據，庫內只存 harness。沿用既存 torch runtime、原四鎖與隔離入口。以兩序列、1/7 tokens、1/3 Householder、32/128 key dims 及 33/128 value dims，FP32 input/state，對照獨立逐 token/逐 update CPU FP64 數學參考、所有 token 狀態快照、未使用槽及 reset 逐位；局部門檻固定 atol=rtol=2e-4。零初始狀態與每步重複 decay 應可辨，否則該測例不具定位力。競爭解釋為展開／槽位契約錯誤或局部浮點差異；首步即有超界或槽污染時保留失敗，不能歸因累積，也不放寬門檻。通過只確認這條顯式 FLA 路徑及合成分布；BF16 state、投機接受數、真實 checkpoint 串接及 native recurrence 比對仍待驗。借用 Basalt 狀態分離、TensorFold reset／內容對照及 Hyperflare 有界資源方法，不聲稱三引擎跑過本測試。原完整前綴失敗與 PR 草稿保留。

2026-12-21 recurrence 實測：四鎖 `basalt-rswckepb` build/test=0/0，PyTorch 2.15.0+cu132、SM120、300 W、FP32 input/state、FLA fast ops 明確關閉。八組（含兩次 reset 重播）共 2,531,968 輸出及狀態值符合固定 2e-4 門檻，對 CPU FP64 最大絕對差 2.9802322387695312e-8；所有 token 狀態槽、sentinel、輸入不變及 reset 逐位通過。八組零初始狀態實際 GPU 對照通過，四組「每次 Householder 都 decay」CPU 錯誤模型可辨；後者未修改官方 kernel 執行。來源 digest 錯配在 import torch 前拒絕。report SHA-256 `4b4847747065ebd659bbff4974c3a9bb29f543bc3183f7789f1f1492b9a429be`。

接續 checkpoint 定位：`tests/gdp_checkpoint_recurrence.py` 重用前述官方來源與既存 `ptx-0147` binary，擷取第一 mixer **未 normalize 的 SiLU**、`state_before` 及 decay/beta projection。FP64 計算的 log-decay/beta 明確存 FP32 後，官方 decode 執行原 normalization 與三次更新；獨立 CPU FP64 參考從相同儲存輸入重新計算。用 native 已 normalize 的 Q/K 再餵此 wrapper 會重複 normalize，因此不採用。此診斷每個位置重新載入擷取的 native 初始狀態，並不串接官方跨 token 狀態，不能證明累積等價，也未解析實際 backend config。

四鎖 `basalt-5vyjjqlx` build/test=0/0：三段固定序列十二位置加七 token reset 重播，共十九位置、3,764,736 輸出／狀態值，官方對獨立參考最大差 1.1558456092242153e-7；官方對 native 零超界，最大差 1.1920928955078125e-7，但仍有 2,284,802 個值逐位不同。native trace、probe 及官方同輸入 reset 均逐位一致；capture 開／關 stdout 相同、sentinel 未改、digest 拒絕通過。report SHA-256 `4e16c7ca1b5483fc90cc6c9fa82d286b2f0d5821106e8a719a9b40dbb62f2b5d`。兩輪五類證據、來源配方與 manifest 完整，scratch removed。這次沒有新的失敗假設可宣稱被證實；方法回饋是局部逐位不同與門檻通過並存，而逐 token 注入 native state 不能替代獨立狀態累積驗收。下一段應讓官方 convolution→GDP 跨 token 持有自己的 cache/state，先在第一 mixer 對照獨立參考，再定位第一個跨層偏離，避免反覆只驗同輸入局部。

自審補上 native trace 有限值斷言後，最終隔離 `basalt-amkvrgau` build/test=0/0 重跑十九位置，所有數值與上述統計相同，report SHA-256 `5d9a21b91b5247c98537538911c264e30b8100c385d77647b87ae7dc1f712350`。五類證據與 manifest 完整、scratch removed。本機 CTest 4/4、AST 及 diff 通過；測後無相關測試程序或四鎖持有者，顯存 17 MiB、33°C，Basalt inactive／disabled／Restart=no。

原完整前綴第 4 token 4,430/9,216 值超界、最大差 0.00465905 的失敗仍引用相同 `ptx-0147` binary 既有收據，未重跑完整前綴或十六模式，未改 CUDA、完整 oracle 或門檻。TASK-005 未驗收，PR #25 保持草稿。重播由原四鎖入口執行 `python -B tests/gdp_recurrence.py /path/to/gdp.py /path/to/fused_recurrent.py /path/to/op.py`，checkpoint 診斷改用 `tests/gdp_checkpoint_recurrence.py` 並追加既存 binary 與官方 checkpoint 路徑。FLA 原檔 SHA-256 分別為 `0e9da0158383f5c15526e42e752e9b1f2d1c7e3a0d06cfd73bfa070936d1a9e2`、`456da84fd12411cf53c96a90dd4f78f49afb454c3d51d2c524ea8e7106fe8ae5`，固定官方 commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`。

官方 convolution 實驗計畫及設計自審：新增 tests/gdp_convolve.py，全檔 SHA-256 固定官方 16916ca8 causal_conv1d.py，只擷取原 update wrapper 與 Triton kernel，明確關閉 PDL，不模擬融合 GDP 或 resolved config。沿用既存 torch runtime、四鎖與遠端隔離入口。以兩個獨立序列、257 channels（含遮罩尾端）、width 2/4/7、1/7 tokens、FP32/BF16 與 SiLU 開關逐組核對獨立 CPU FP64 convolution 及精確 cache shift、reset；清空／反轉歷史作反例。預先固定原局部 2e-4 門檻，若失敗保留，不修改原完整 oracle、CUDA 或門檻。這可否定「只有資料排列 helper 能在既存 runtime 執行」；不能代替真實 checkpoint 輸入、GDP recurrence 或完整前綴驗收。Apache-2.0/SPDX 與 Tri Dao 版權標頭保留於外部固定原檔，庫內只存 harness，不複製上游 kernel。

2026-12-21 官方 convolution 算子實測：四鎖隔離 `basalt-dg9if1jm` build/test=0/0，既存 PyTorch 2.15.0+cu132 在 SM120 編譯並實際執行固定官方 `causal_conv1d_update` wrapper 與原 Triton kernel。24 組、49,344 個輸出值在固定 atol=rtol=2e-4 下通過，對照為相同儲存輸入的獨立 CPU FP64 加總／SiLU 後依輸出 dtype 儲存；最大絕對差 0.0001220703125。cache shift 與 reset 重播精確一致，out-of-place input 保留；清空歷史與反轉歷史 40 個反例可辨，錯誤來源 digest 於 import torch 前拒絕。這不是逐位算術等價，也不宣稱 BF16 與 FP32 相同。測試未載權重、不執行 Q/K normalize 或 GDP recurrence，PDL 明確停用且未解析真實 vLLM config，未證明實際模型走這個分支。

來源：[官方 causal convolution](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/model_executor/layers/mamba/ops/causal_conv1d.py)，全檔 SHA-256 `eb100e4259f3a7acc0aa92fbb237ab6ad26dc1970992e70fa3a517e04a24fafb`。重播：在既存 SM120 torch/Triton runtime 執行 `python -B tests/gdp_convolve.py /path/to/pinned/causal_conv1d.py`，須由原隔離入口取得四鎖；不用獨立呼叫繞過維護入口。report SHA-256 `607f9fac0ff3520dd009457f487bc1851d2d7cd1855fa0baaa46ffd76c633258`，五類證據與 manifest 留存遠端，scratch removed。

失敗方法回饋：`basalt-gn1wrzqd` 因傳檔多加一個換行被 digest 拒絕，修正傳檔保留原 bytes，未改 pin。`basalt-rm821o1e` 因未提供 cache indices 在 Triton 編譯失敗；雖 wrapper 標成 optional，本版 kernel 無條件讀取 indices，所以最小可執行呼叫仍需顯式 indices。只修 harness 傳入兩個獨立序列的索引，保留官方原 kernel；不能將 annotation 當已實測的 optional 契約。兩筆失敗五類證據完整、scratch removed，不計數值通過。這延續 Basalt 算子／狀態分離、TensorFold 內容／reset 對照與 Hyperflare 有界資源思路，屬 Kestrel 目標獨立實測，未聲稱上游引擎通過本測試。

本機 CTest 4/4、AST 與 diff 檢查通過；本輪未修改 native kernel 或完整 oracle，因此沿用既有第 4 token 4,430/9,216 超界、最大差 0.00465905 的失敗，未重跑完整前綴或十六模式。TASK-005 未驗收，PR #25 保持草稿。下一段在相同四鎖入口將本官方 convolution 套到第一 mixer 的 checkpoint taps 與固定 projection/history 擷取輸入，核對 cache dtype、SiLU 前後及 native 輸出，再接官方 GDP recurrence；不可用本合成局部通過替換完整前綴驗收。
