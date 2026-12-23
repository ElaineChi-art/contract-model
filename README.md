# contract-model — 合約條款辨識模型（CUAD 41 類，瀏覽器可跑）

在 GitHub Actions（CPU）上微調多語言小模型，輸入合約段落（英文／繁體中文），輸出 41 個 CUAD 條款類型的機率；匯出 ONNX int8 供 transformers.js 在瀏覽器本機推論。

- `src/prep.py` CUAD → 段落多標籤資料（依官方 train/test 切分）
- `src/train.py` CPU 時間預算制微調
- `src/export_onnx.py` 匯出 ONNX ＋ int8 動態量化
- `src/evaluate_para.py` 段落層級評測（P/R/F1、AUPR、P@80%R）＋中文小測
- `js/` transformers.js 推論範例與一致性檢查

資料：CUAD v1（The Atticus Project, CC BY 4.0）。
