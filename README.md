# contract-model — 合約條款辨識模型（CUAD 41 類，瀏覽器可跑）

在 GitHub Actions（CPU）上微調多語言小模型，輸入合約段落（英文／繁體中文），輸出 41 個 CUAD 條款類型的機率；匯出 ONNX int8 供 transformers.js 在瀏覽器本機推論。

- `src/prep.py` CUAD → 段落多標籤資料（依官方 train/test 切分）
- `src/train.py` CPU 時間預算制微調
- `src/export_onnx.py` 匯出 ONNX ＋ int8 動態量化
- `src/evaluate_para.py` 段落層級評測（P/R/F1、AUPR、P@80%R）＋中文小測
- `src/translate_zh.py` CUAD 訓練段落機器翻譯成繁中（opus-mt-en-zh＋OpenCC s2twp）
- `src/quant_study.py` 只用驗證集比較量化設定
- `js/` transformers.js 推論範例、一致性檢查、`desk_eval.mjs`（與審約台 keyword-v1 同規則比較）
- `adapter/` 審約台「找條款」轉接器（與 keyword-v1 同介面）＋使用說明
- `kaggle_v4/` Kaggle GPU 腳本：v1.0.0 由此訓練（Kaggle notebook contract-clause-final；事後只多加一行輸出 fp32 ONNX）；`kaggle_v2/` 英文 vs 英文＋繁中比較；`kaggle_v5/` 量化設定加測
- 模型與成績：見 Release v1.0.0 與 `MODEL_CARD.md`

資料：CUAD v1（The Atticus Project, CC BY 4.0）。
