# contract-clause v1.0.0：合約條款辨識模型（CUAD 41 類，段落多標籤，ONNX int8，瀏覽器可跑）

輸入合約的一個段落（英文或繁體中文），輸出 41 個 CUAD 條款類型的機率（sigmoid、多標籤）。
這個模型是給審約台用的：審約台透過 transformers.js 在**瀏覽器本機**執行它，合約文字不會離開使用者的電腦。

## 檔案

| 檔案 | 用途 |
|---|---|
| `model_quantized.onnx` | 模型本體（int8，約 113 MB）→ 放到 `contract-clause/onnx/model_quantized.onnx` |
| `config.json`、`tokenizer.json`、`tokenizer_config.json`、`labels.json` | 放到 `contract-clause/`。`labels.json` 內含 41 類（順序就是輸出順序）、中文名，以及每一類的門檻 |
| `finder-contract-clause.js`、`fetch_model.sh` | 審約台「找條款」轉接器（介面與 keyword-v1 相同），以及下載模型檔的腳本 |
| `infer.mjs`、`browser.html` | 最小推論範例（Node／瀏覽器） |
| `metrics.json`、`metrics_fp32.json`、`desk_eval.json`、`quant_study.json` | 測試集逐類成績（int8／fp32）、中文小測逐筆結果、與 keyword-v1 的同規則比較、量化設定比較 |
| `metrics_gha_rerun.json`、`js_check.json`、`browser_check.json` | 在 GitHub Actions 上用本 Release 的檔案獨立重跑的評測，以及 transformers.js 在 Node 與無頭 Chromium 的一致性檢查 |
| `train_log.json`、`data_stats.json`、`translate.out`、`metrics_cpu_v1_failed.json` | 訓練紀錄、資料量、機器翻譯紀錄，以及失敗的 CPU 版成績（保留供查核） |

## 怎麼做的

1. **底座模型：`intfloat/multilingual-e5-small`**（MIT 授權）
   - 規格：12 層、384 維、約 1.18 億參數，其中約 9,600 萬是 25 萬詞的多語詞表；Transformer 本體約 2,100 萬參數。
   - 選它的理由：
     - 支援繁中在內約 100 種語言。
     - int8 量化後約 113 MB，符合 < 150 MB 的目標。
     - 跟同大小的 `microsoft/Multilingual-MiniLM-L12-H384` 比，e5 多做了多語句對的對比式訓練，跨語言對齊比較好。
   - 沒選的：`xlm-roberta-base`（約 2.8 億參數，int8 仍遠超 150 MB）、`distilbert-base-multilingual-cased`（計算量約為兩倍，詞表偏重字元）。
2. **資料：CUAD v1**（The Atticus Project，CC BY 4.0），依官方切分
   - 訓練：`train_separate_questions.json` 的 408 份合約。用固定種子切出其中 40 份當驗證集，只用來挑門檻、挑量化設定和選模型。
   - 測試：`test.json` 的 102 份合約，只用來測試。程式內有斷言，確認訓練和測試的合約不重疊。
   - 切段：依換行切段；太短的行併進下一段，太長的段在句點處切成 ≤ 1,000 字元。
   - 標正例：段落跟律師標註的片段重疊至少 min(10, 片段長度) 個字元，就算該類的正例。
3. **繁中訓練資料（機器翻譯）**
   - 範圍：只翻訓練合約，包括全部 6,636 個正例段落，以及同樣數量的隨機負例，共 13,272 段。
   - 方法：用 `Helsinki-NLP/opus-mt-en-zh`（Apache-2.0）翻譯，再用 OpenCC `s2twp` 轉成臺灣正體用語。
   - 標籤：段落層級的標籤不會因翻譯而改變，所以直接沿用原段落的標籤。
   - 品質：翻譯品質普通，法律用語常常不精確（例如 Governing Law 被譯成「基本法」）。紀錄見 `translate.out`。
4. **訓練環境：Kaggle T4 GPU**（免費額度），用的程式跟 repo 裡的 `src/train.py` 同一支
   - 平均池化（e5 原本就是這樣用）＋線性分類頭。
   - 凍結詞嵌入；分類頭的學習率是本體的 20 倍；本體學習率 5e-5，線性 warmup 6% 後線性遞減。
   - 批次 16、序列長度 256，跑 8 個 epoch。每個 epoch 用全部正例，加上 3 倍隨機重抽的負例。
   - 損失函數用 BCE，每類正例權重為 clip(√(負例數／正例數), 1, 8)。
   - 共 26,544 步，純訓練 43.4 分鐘。
   - 選模型：事先定好規則，只看驗證集。「英文＋繁中」的驗證集 macro AUPR 若沒有比「只用英文」低超過 0.02，就選「英文＋繁中」。結果是 0.560 對 0.567，所以選「英文＋繁中」。
   - **先前在 GitHub Actions CPU 上的版本失敗了**：那版用 CLS 池化、學習率 8e-5，跑了 6 個 epoch、145.8 分鐘，訓練沒有收斂，測試集 macro AUPR 只有 0.007，跟亂猜差不多（見 `metrics_cpu_v1_failed.json`），所以沒有發布。
5. **匯出與量化**
   - 用 `torch.onnx.export` 匯出（opset 14）。輸出名稱是 `logits`，平均池化已經包進 ONNX 圖裡。
   - 用 onnxruntime 動態量化，在驗證集上比較 5 種設定，挑出檔案小於 150 MB 中驗證集 AUPR 最高的一種。

## 跟其他分數的差別（不是同一把尺）

- **本模型：段落層級分類。** 每個段落判斷有沒有某一類條款；P／R／F1／AUPR 以「段落 × 類型」計算。
- **CUAD 論文（arXiv 2103.06268）：片段層級抽取。** DeBERTa-xlarge 的 AUPR 47.8%、80% 召回率下精確率 44.0%，都是片段層級：模型要框出律師標的那段文字，用 Jaccard 重疊判定有沒有命中。
- **同事用官方 `evaluate.py` 量的 `Rakib/roberta-base-on-cuad`**（AUPR 32.1%、P@80%R 15.8%）也是片段層級。
- 段落層級通常比較容易（不用切準邊界），但段落怎麼切、正例怎麼定義都會影響分數。所以這三組數字只能各自看，不能直接互比。

## 授權與署名

- 訓練資料：**CUAD v1** © The Atticus Project，CC BY 4.0（https://www.atticusprojectai.org/cuad）。本模型是它的衍生作品，散布時請保留這個署名。
- 底座模型 intfloat/multilingual-e5-small：MIT。翻譯模型 Helsinki-NLP/opus-mt-en-zh：Apache-2.0。
- 中文小測試集：行政院消費者保護會的定型化契約範本／應記載及不得記載事項，依政府資料開放授權條款－第1版使用。只用於測試，沒有用於訓練。
- 類型中文名：contract-kb 人工整理（CC BY 4.0）。
- 沒有使用 LEDGAR：授權不明確，而且 CUAD 加上翻譯資料已經足夠。
- 本模型的輸出只供審閱輔助，不構成法律意見。

## 資料量（段落）

| 切分 | 合約 | 段落 | 有任一標籤的段落 |
|---|---|---|---|
| 訓練 | 368 | 50469 | 6636 |
| 驗證（挑門檻用，取自官方訓練合約） | 40 | 5007 | 761 |
| 測試（CUAD 官方 test.json） | 102 | 11416 | 1684 |

## 訓練

- 步數 26544（批次 16，約 8.00 個 epoch；每 epoch = 全部正例段落＋3.0 倍隨機負例）
- 純訓練時間 43.4 分鐘，每步 0.11 秒
- 學習率 5e-05、最長 256 tokens、凍結詞嵌入

## 測試集成績（段落層級）

| 模型檔 | 大小 MB | macro P | macro R | macro F1 | macro AUPR | macro P@80%R | micro P | micro R | micro F1 |
|---|---|---|---|---|---|---|---|---|---|
| int8（發布版） | 112.9 | 0.604 | 0.591 | 0.576 | 0.603 | 0.341 | 0.600 | 0.634 | 0.617 |
| fp32（對照） | 448.5 | 0.599 | 0.579 | 0.571 | 0.605 | 0.344 | 0.603 | 0.638 | 0.620 |

macro 只平均測試集有正例的 40 類（Price Restrictions 在測試集 0 個正例段落，不計）。門檻是每類在驗證集上挑 F1 最大的值。

### 逐類（int8，依 F1 排序）

| 類型 | 測試正例段落 | 門檻 | P | R | F1 | AUPR | P@80%R |
|---|---|---|---|---|---|---|---|
| Governing Law | 94 | 0.2 | 0.725 | 0.925 | 0.813 | 0.924 | 0.951 |
| Agreement Date | 93 | 0.825 | 0.772 | 0.839 | 0.804 | 0.829 | 0.783 |
| Insurance | 80 | 0.85 | 0.756 | 0.850 | 0.800 | 0.875 | 0.844 |
| Expiration Date | 83 | 0.575 | 0.708 | 0.904 | 0.794 | 0.885 | 0.883 |
| Anti-Assignment | 121 | 0.9 | 0.876 | 0.703 | 0.780 | 0.828 | 0.770 |
| Renewal Term | 33 | 0.95 | 0.821 | 0.697 | 0.754 | 0.867 | 0.794 |
| Audit Rights | 84 | 0.95 | 0.844 | 0.643 | 0.730 | 0.733 | 0.482 |
| Irrevocable Or Perpetual License | 29 | 0.55 | 0.769 | 0.690 | 0.727 | 0.780 | 0.381 |
| License Grant | 153 | 0.875 | 0.909 | 0.588 | 0.714 | 0.759 | 0.423 |
| Joint Ip Ownership | 14 | 0.7 | 0.600 | 0.857 | 0.706 | 0.805 | 0.800 |
| Cap On Liability | 109 | 0.925 | 0.884 | 0.560 | 0.685 | 0.712 | 0.101 |
| Notice Period To Terminate Renewal | 18 | 0.95 | 0.833 | 0.556 | 0.667 | 0.746 | 0.429 |
| Document Name | 102 | 0.8 | 0.585 | 0.745 | 0.655 | 0.657 | 0.522 |
| Covenant Not To Sue | 45 | 0.875 | 0.885 | 0.511 | 0.648 | 0.661 | 0.196 |
| No-Solicit Of Employees | 20 | 0.95 | 0.786 | 0.550 | 0.647 | 0.711 | 0.762 |
| Uncapped Liability | 17 | 0.825 | 0.714 | 0.588 | 0.645 | 0.698 | 0.467 |
| Source Code Escrow | 8 | 0.5 | 0.625 | 0.625 | 0.625 | 0.585 | 0.002 |
| Non-Compete | 62 | 0.325 | 0.505 | 0.806 | 0.621 | 0.709 | 0.543 |
| Liquidated Damages | 25 | 0.25 | 0.600 | 0.600 | 0.600 | 0.588 | 0.021 |
| Termination For Convenience | 42 | 0.825 | 0.622 | 0.548 | 0.582 | 0.543 | 0.227 |
| Parties | 196 | 0.15 | 0.491 | 0.709 | 0.580 | 0.656 | 0.442 |
| Revenue/Profit Sharing | 100 | 0.45 | 0.671 | 0.510 | 0.580 | 0.616 | 0.339 |
| Warranty Duration | 19 | 0.65 | 0.692 | 0.474 | 0.562 | 0.570 | 0.225 |
| Rofr/Rofo/Rofn | 53 | 0.575 | 0.517 | 0.585 | 0.549 | 0.548 | 0.254 |
| Third Party Beneficiary | 10 | 0.5 | 0.500 | 0.600 | 0.545 | 0.572 | 0.381 |
| Non-Transferable License | 45 | 0.4 | 0.510 | 0.578 | 0.542 | 0.600 | 0.095 |
| Effective Date | 85 | 0.6 | 0.439 | 0.682 | 0.535 | 0.601 | 0.365 |
| Minimum Commitment | 91 | 0.9 | 0.818 | 0.396 | 0.533 | 0.551 | 0.107 |
| Ip Ownership Assignment | 66 | 0.425 | 0.516 | 0.485 | 0.500 | 0.493 | 0.160 |
| Exclusivity | 79 | 0.325 | 0.429 | 0.570 | 0.489 | 0.549 | 0.155 |
| Affiliate License-Licensor | 26 | 0.125 | 0.381 | 0.615 | 0.471 | 0.506 | 0.150 |
| Change Of Control | 60 | 0.325 | 0.453 | 0.483 | 0.468 | 0.466 | 0.122 |
| No-Solicit Of Customers | 14 | 0.225 | 0.333 | 0.714 | 0.455 | 0.594 | 0.009 |
| Non-Disparagement | 13 | 0.5 | 0.455 | 0.385 | 0.417 | 0.330 | 0.047 |
| Affiliate License-Licensee | 34 | 0.75 | 0.625 | 0.294 | 0.400 | 0.409 | 0.043 |
| Post-Termination Services | 77 | 0.625 | 0.324 | 0.429 | 0.369 | 0.368 | 0.086 |
| Competitive Restriction Exception | 27 | 0.3 | 0.293 | 0.444 | 0.353 | 0.260 | 0.154 |
| Volume Restriction | 29 | 0.275 | 0.289 | 0.448 | 0.351 | 0.328 | 0.111 |
| Most Favored Nation | 3 | 0.15 | 0.111 | 0.333 | 0.167 | 0.089 | 0.020 |
| Unlimited/All-You-Can-Eat-License | 10 | 0.55 | 0.500 | 0.100 | 0.167 | 0.124 | 0.004 |

## 中文小測（行政院定型化契約範本，49 段，其中 36 段有標籤；未參與訓練）

- Top-1 命中率 0.806、Top-3 命中率 0.944（只算有標籤的段落：最高分的 1／3 個類型中有正確答案）
- 套用英文驗證集挑的門檻：micro P 0.731 / R 0.826 / F1 0.775

| 段落 | 標準答案 | 模型前 3 名 |
|---|---|---|
| ey-section-4878 | Governing Law | Governing Law 0.99; No-Solicit Of Employees 0.01; Rofr/Rofo/Rofn 0.00 |
| ey-section-6256 | Governing Law | Governing Law 1.00; No-Solicit Of Employees 0.08; Source Code Escrow 0.01 |
| ey-section-5117 | Governing Law | Governing Law 1.00; No-Solicit Of Employees 0.01; Document Name 0.00 |
| ey-section-2506 | Governing Law | Governing Law 1.00; No-Solicit Of Employees 0.01; Parties 0.01 |
| ey-section-8398 | Governing Law | Governing Law 0.99; No-Solicit Of Employees 0.01; Source Code Escrow 0.00 |
| ey-section-1630 | Anti-Assignment, Liquidated Damages | Liquidated Damages 0.91; Post-Termination Services 0.03; Anti-Assignment 0.02 |
| ey-section-550 | Anti-Assignment | Anti-Assignment 1.00; Non-Transferable License 0.37; Change Of Control 0.02 |
| ey-section-3927 | Anti-Assignment | Anti-Assignment 1.00; Non-Transferable License 0.31; Document Name 0.13 |
| ey-section-3767 | Termination For Convenience | Termination For Convenience 0.99; Liquidated Damages 0.81; Expiration Date 0.11 |
| ey-section-9124 | Termination For Convenience | Termination For Convenience 1.00; Expiration Date 0.50; Notice Period To Terminate Renewal 0.07 |
| ey-section-125 | Termination For Convenience | Liquidated Damages 0.92; Minimum Commitment 0.87; Post-Termination Services 0.71 |
| ey-section-4335 | Termination For Convenience, Liquidated Damages | Termination For Convenience 0.96; Liquidated Damages 0.83; Cap On Liability 0.60 |
| ey-section-2465 | Termination For Convenience | Liquidated Damages 0.99; Post-Termination Services 0.96; Termination For Convenience 0.79 |
| ey-section-4543 | Effective Date, Expiration Date | Expiration Date 1.00; Effective Date 0.82; Agreement Date 0.02 |
| ey-section-5680 | Effective Date, Expiration Date | Expiration Date 1.00; Effective Date 0.77; Renewal Term 0.06 |
| ey-section-6629 | Effective Date, Expiration Date | Expiration Date 0.99; Effective Date 0.51; Renewal Term 0.03 |
| ey-section-4821 | Effective Date, Expiration Date, Renewal Term | Expiration Date 1.00; Renewal Term 0.99; Effective Date 0.96 |
| ey-section-5270 | Effective Date | Effective Date 0.98; Agreement Date 0.92; Document Name 0.09 |
| ey-section-8976 | Effective Date | Effective Date 0.94; Agreement Date 0.74; Parties 0.06 |
| ey-section-5894 | Effective Date | Document Name 0.91; Agreement Date 0.54; Effective Date 0.36 |
| ey-section-6223 | Renewal Term, Notice Period To Terminate Renewal | Renewal Term 1.00; Notice Period To Terminate Renewal 0.99; Expiration Date 0.98 |
| ey-section-6204 | Insurance | Insurance 1.00; Post-Termination Services 0.01; Third Party Beneficiary 0.01 |
| ey-section-1564 | Insurance, Liquidated Damages | Insurance 1.00; Governing Law 0.01; Third Party Beneficiary 0.01 |
| ey-section-1479 | Insurance | Insurance 1.00; Competitive Restriction Exception 0.01; Governing Law 0.01 |
| ey-section-3371 | Insurance | Insurance 0.98; Cap On Liability 0.01; Warranty Duration 0.01 |
| ey-section-2716 | Warranty Duration | Cap On Liability 0.86; Warranty Duration 0.85; Insurance 0.18 |
| ey-section-3929 | Warranty Duration | Warranty Duration 1.00; Insurance 0.57; Cap On Liability 0.44 |
| ey-section-1550 | Liquidated Damages | Liquidated Damages 0.99; No-Solicit Of Employees 0.12; Insurance 0.08 |
| ey-section-9607 | Liquidated Damages | Liquidated Damages 0.99; Cap On Liability 0.11; Termination For Convenience 0.11 |
| ey-section-5116 | Liquidated Damages | Termination For Convenience 0.99; Liquidated Damages 0.97; Cap On Liability 0.80 |
| ey-section-8015 | Ip Ownership Assignment | License Grant 0.00; Rofr/Rofo/Rofn 0.00; Expiration Date 0.00 |
| ey-section-4777 | Post-Termination Services | Post-Termination Services 0.89; Liquidated Damages 0.73; Third Party Beneficiary 0.01 |
| ey-section-5672 | Post-Termination Services, Liquidated Damages | Post-Termination Services 0.88; Liquidated Damages 0.88; Termination For Convenience 0.20 |
| ey-section-3771 | Cap On Liability | Insurance 0.85; Cap On Liability 0.83; Uncapped Liability 0.13 |
| ey-section-3775 | Cap On Liability | Cap On Liability 0.94; Volume Restriction 0.22; Warranty Duration 0.19 |
| ey-section-3776 | Cap On Liability | Cap On Liability 1.00; Liquidated Damages 0.17; Most Favored Nation 0.03 |
| ey-section-1665 | （無） | Cap On Liability 0.00; Liquidated Damages 0.00; Revenue/Profit Sharing 0.00 |
| ey-section-9771 | （無） | Expiration Date 0.01; Renewal Term 0.00; Effective Date 0.00 |
| ey-section-372 | （無） | License Grant 0.01; Renewal Term 0.00; Ip Ownership Assignment 0.00 |
| ey-section-1992 | （無） | Governing Law 0.42; Document Name 0.26; Cap On Liability 0.11 |
| ey-section-312 | （無） | Governing Law 0.08; Parties 0.00; Price Restrictions 0.00 |
| ey-section-3001 | （無） | Price Restrictions 0.02; Liquidated Damages 0.02; Revenue/Profit Sharing 0.01 |
| ey-section-5088 | （無） | Parties 0.75; Exclusivity 0.08; Document Name 0.03 |
| ey-section-228 | （無） | Volume Restriction 0.99; Insurance 0.05; Post-Termination Services 0.02 |
| ey-section-4840 | （無） | Expiration Date 0.03; Renewal Term 0.02; Anti-Assignment 0.01 |
| ey-section-1649 | （無） | Rofr/Rofo/Rofn 0.13; Renewal Term 0.10; Source Code Escrow 0.07 |
| ey-section-430 | （無） | Revenue/Profit Sharing 0.02; Audit Rights 0.01; Exclusivity 0.00 |
| ey-section-1978 | （無） | License Grant 0.00; Non-Compete 0.00; Covenant Not To Sue 0.00 |
| ey-section-2364 | （無） | Cap On Liability 0.04; Uncapped Liability 0.01; Anti-Assignment 0.00 |

## transformers.js 一致性


## 與審約台 keyword-v1 同規則比較（contract-review/test/findereval.js 的規則，CUAD 官方測試 102 份）

段落以空白行切開（共 12202 段），段落與標註任何重疊即正例（共 2056 個段落×類型正例），micro 加總。分數由 `adapter/finder-contract-clause.js`（審約台會用的轉接器）在本機 Node（transformers.js 3.8.1）產生；keyword-v1 取自 contract-review `docs/finder.js`（commit 10ff52f，唯讀引用）。轉接器 calibrate 模式抽查 2048/2050 與「機率 ≥ 門檻」一致（不一致者為批次組成不同造成的 int8 微小數值差，剛好落在門檻邊緣）。

| 方法 | 門檻 | 召回 | 精確 | 類 AUPR（micro） | 類 AUPR（macro） |
|---|---|---|---|---|---|
| keyword-v1 | 0.5 | 42.0% | 24.3% | 0.139 | 0.170 |
| 本模型 | 0.5 | 58.8% | 58.2% | 0.583 | 0.507 |
| 本模型 | 每類驗證集門檻（轉接器預設） | 55.9% | 57.9% | 同上 | 同上 |

「類 AUPR」＝把所有（段落×類型）依分數排序算 average precision；keyword-v1 只有 0／0.5／0.9 三種分數，所以它的 AUPR 偏低是天生的。這**不是** CUAD 官方 AUPR（官方是片段抽取、以 Jaccard 判定命中，且每題取多個候選片段）。

## 量化設定比較（只看驗證集挑選）

| 設定 | MB | 驗證集 macro AUPR | 與 fp32 機率最大差 | 平均差 |
|---|---|---|---|---|
| fp32（未量化） | 448.5 | 0.5651 | — | — |
| A_matmul_gather_pertensor | 112.7 | 0.5563 | 0.873 | 0.0015 |
| B_matmul_gather_perchannel（採用） | 112.9 | 0.5576 | 0.888 | 0.0010 |
| C_matmul_gather_perchannel_reducerange | 112.9 | 0.5517 | 0.761 | 0.0010 |
| D_gather_only | 173.4 | 0.5652 | 0.081 | 0.0001 |
| E_default_all_ops | 112.7 | 0.5563 | 0.873 | 0.0015 |

## 已知限制

- **int8 量化**：有少數段落的機率跟 fp32 差很多（驗證集上最大差 0.89），但平均差只有 0.001，測試集 macro AUPR 0.603，fp32 是 0.605。只量化詞嵌入（D）誤差很小，可是檔案有 173 MB，超過 150 MB。
- **稀有類型偏弱**：Most Favored Nation、Source Code Escrow、Third Party Beneficiary 等類型在測試集只有 3–10 個正例段落，成績不穩定。Price Restrictions 在測試集沒有正例，無法評估。
- **中文**：訓練用的是機器翻譯資料，翻譯有誤；中文小測只有 49 段，而且都是消費者定型化契約，跟審約台實際會看的商業合約不同，只能看趨勢。
- **段落太長**：超過 256 tokens 的部分會被截掉。
