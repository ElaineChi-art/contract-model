# 審約台「找條款」轉接器：finder-contract-clause.js

這個轉接器跟 `contract-review/docs/finder.js` 的 keyword-v1 用同一個介面：
`impl = { id, label, version, ready(), predict(texts) → [{ 'cuad:<類型>': 分數 }] }`。
換上去之後，審約台原本的程式（例如 `FINDER.classify`、`FINDER.top(p, 0.5)`）都不用改。

## 三步接上

1. 下載模型檔，放到審約台網站底下。瀏覽器不能跨網域直接讀 GitHub Release 的檔案，所以要先下載到同一個網站：
   ```sh
   sh fetch_model.sh docs/models v1.0.0
   # → docs/models/contract-clause/{config.json, tokenizer.json, tokenizer_config.json, labels.json, onnx/model_quantized.onnx}
   ```
   Release 網址：https://github.com/ElaineChi-art/contract-model/releases/tag/v1.0.0
   （單檔網址為 `https://github.com/ElaineChi-art/contract-model/releases/download/v1.0.0/<檔名>`）
2. 在 finder.js 之後載入轉接器：
   ```html
   <script src="finder.js"></script>
   <script src="finder-contract-clause.js"></script>
   ```
3. 換成模型：
   ```js
   FINDER.use(ContractClauseFinder({ modelRoot: './models/' }));
   // 如果模型載入失敗，finder.js 原本就會自動退回 keyword-v1，並在 FINDER.note 說明原因
   ```

## 分數怎麼解讀

- 預設 `calibrate: true`：分數已經依每一類的門檻換算過，**分數 ≥ 0.5 就等於「模型機率 ≥ 該類門檻」**，所以審約台沿用 0.5 判斷即可。門檻是在驗證集上挑的，放在 `labels.json` 的 `thresholds`。
- 想拿原始機率就設 `calibrate: false`。
- 中文類型名：`ContractClauseFinder.ZH['cuad:Governing Law']` → 「準據法」。`labels.json` 的 `labels_zh` 也有同一份中文名。
- 選項：
  - `modelRoot`（預設 `./models/`）
  - `modelName`（預設 `contract-clause`）
  - `batch`（預設 8）
  - `transformersUrl`（預設 jsDelivr 上的 @huggingface/transformers 3.8.1）
  - `transformers`：直接傳入函式庫物件，在 Node 測試時用

## 隱私

模型檔和 tokenizer 都從審約台自己的網站讀取，推論在使用者的瀏覽器裡跑（WASM），段落文字不會送出去。
唯一的外部請求是從 CDN 載入 transformers.js 函式庫；要完全離線的話，把它也放到同一個網站，再把 `transformersUrl` 指過去即可。

## 實測

- 跟 keyword-v1 用同一套規則比較：見 Release 的 `desk_eval.json`，以及 README 的「與審約台 keyword-v1 同規則比較」一節。
- 在無頭 Chromium 裡實測、以及跟 Python 輸出的一致性：見 `browser_check.json`、`js_check.json`。
