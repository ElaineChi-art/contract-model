# contract-clause：合約條款辨識模型（CUAD 41 類，段落多標籤，ONNX int8）

輸入合約的一個段落（英文或繁體中文），輸出 41 個 CUAD 條款類型各自的機率（sigmoid，多標籤）。
設計給網頁審約台用 transformers.js 在**瀏覽器本機**執行，合約文字不離開使用者的電腦。

## 檔案

| 檔案 | 用途 |
|---|---|
| `model_quantized.onnx` | 模型本體（int8 動態量化）。放在 `contract-clause/onnx/model_quantized.onnx` |
| `config.json`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json` | 放在 `contract-clause/`，transformers.js 載入用 |
| `labels.json` | 41 個類型名稱（順序＝輸出順序）＋每類建議門檻（在驗證集上挑的） |
| `metrics.json`／`metrics_fp32.json` | 測試集逐類成績（int8／fp32 對照）、中文小測逐筆結果 |
| `train_log.json`、`data_stats.json`、`export.out` | 訓練紀錄、資料量、匯出時 ONNX 與 PyTorch 的誤差 |
| `js_check.json`、`browser_check.json` | transformers.js（Node、無頭 Chromium）與 Python 輸出一致性 |
| `infer.mjs`、`browser.html` | 最小推論範例（Node／瀏覽器） |

## 用法（瀏覽器）

```js
import { env, AutoTokenizer, AutoModelForSequenceClassification } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
env.allowRemoteModels = false; env.localModelPath = '/models/';   // /models/contract-clause/{config.json,tokenizer.json,…,onnx/model_quantized.onnx}
const tok = await AutoTokenizer.from_pretrained('contract-clause');
const model = await AutoModelForSequenceClassification.from_pretrained('contract-clause', { dtype: 'q8' });
const { logits } = await model(await tok([段落], { truncation: true, max_length: 256 }));
const probs = Array.from(logits.data, x => 1 / (1 + Math.exp(-x)));   // 對照 labels.json 的順序與門檻
```

## 怎麼做的

1. **底座**：`intfloat/multilingual-e5-small`（MIT 授權；12 層、384 維、約 1.18 億參數，其中約 9,600 萬是 25 萬詞的多語詞表）。
   - 選它的理由：支援繁中在內約 100 種語言；Transformer 本體只有約 2,100 萬參數，CPU 訓練跑得動；int8 後約 113 MB，符合 < 150 MB；
     相較同架構的 `microsoft/Multilingual-MiniLM-L12-H384`（同為 MIT、同大小），e5 多做了多語句對的對比式訓練，跨語言對齊較好，對「英文訓練→中文使用」較有利。
   - 沒選的：`xlm-roberta-base`（約 2.8 億參數，int8 仍遠超 150 MB，CPU 訓練慢數倍）；`distilbert-base-multilingual-cased`（本體 6 層×768 維，計算量約 e5-small 的兩倍，中文詞表偏字元）。
2. **資料**：CUAD v1（The Atticus Project，CC BY 4.0）。依官方切分：`train_separate_questions.json` 的 408 份合約做訓練（再以固定種子切 40 份當驗證集，只用來挑門檻），
   `test.json` 的 102 份合約只做測試（程式內有斷言確認兩邊合約不重疊）。合約全文依換行切段（短行併入下一段、長段在句點處切成 ≤1,000 字元），
   段落與律師標註片段重疊 ≥ min(10, 片段長度) 個字元即為該類正例。
3. **訓練**：GitHub Actions `ubuntu-latest`（4 vCPU、16 GB、無 GPU）。凍結詞嵌入（省 80% 參數的梯度，也保留多語對齊），
   其餘全部微調；BCE 損失，每類正例權重 = clip(√(負/正), 1, 8)；每個 epoch 用全部正例段落＋隨機重抽 3 倍負例；
   序列長度 256、批次 16、學習率 8e-5（線性 warmup 6% 後線性遞減）；時間預算制（先量前 30 步速度，再把總步數設成 290 分鐘內跑得完）。
4. **匯出**：`torch.onnx.export`（opset 14）→ onnxruntime `quantize_dynamic`（權重 int8）。
5. **評測**：見下。所有數字由 GitHub Actions 實際執行產生，原始檔就在本 Release。

## 跟其他分數的差別（請勿直接比較）

- **本模型是「段落層級」分類**：每個段落判斷有沒有某類條款，P/R/F1/AUPR 以「段落 × 類型」計算。
- **CUAD 論文（arXiv 2103.06268）的 DeBERTa-xlarge AUPR 47.8%、80% 召回率下精確率 44.0% 是「片段層級」抽取**：模型要框出律師標的那段文字，以 Jaccard 重疊判定命中。
- 同事以 CUAD 官方 `evaluate.py` 量的現成 QA 模型（`Rakib/roberta-base-on-cuad`）也是片段層級。
- 段落層級通常比片段層級容易（不用切準邊界），但段落切法、正例定義都會影響分數，所以三者**不是同一把尺**，只能各自看趨勢。

## 授權與署名

- 訓練資料：**CUAD v1** © The Atticus Project，CC BY 4.0（https://www.atticusprojectai.org/cuad）。本模型為其衍生作品，散布時請保留此署名。
- 底座模型：intfloat/multilingual-e5-small，MIT License。
- 中文小測試集：行政院消費者保護會定型化契約範本／應記載及不得記載事項，政府資料開放授權條款－第1版。僅用於測試，未用於訓練。
- 沒有使用 LEDGAR（lex_glue/ledgar）：授權不明確，且 CPU 時間預算已全部用在 CUAD 上。
- 本模型輸出僅供審閱輔助，不構成法律意見。

