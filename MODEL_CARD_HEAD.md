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

