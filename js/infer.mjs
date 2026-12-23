// 最小範例：用 transformers.js 在 Node 載入本地 ONNX（int8）模型，輸出 41 類條款機率。
// 用法: node infer.mjs <模型資料夾的上層> <模型資料夾名> "段落文字"
// 瀏覽器用法相同：把 env.localModelPath 換成網站上的模型路徑即可（合約文字不離開瀏覽器）。
import { env, AutoTokenizer, AutoModelForSequenceClassification } from '@huggingface/transformers';

export async function load(root, name) {
  env.allowRemoteModels = false;
  env.localModelPath = root;
  const tokenizer = await AutoTokenizer.from_pretrained(name);
  const model = await AutoModelForSequenceClassification.from_pretrained(name, { dtype: 'q8' });
  return { tokenizer, model };
}

export async function classify({ tokenizer, model }, texts) {
  const x = await tokenizer(texts, { padding: true, truncation: true, max_length: 256 });
  const { logits } = await model(x);
  const [n, L] = logits.dims;
  const d = logits.data;
  const id2label = model.config.id2label;
  const out = [];
  for (let i = 0; i < n; i++) {
    const row = [];
    for (let c = 0; c < L; c++) row.push({ label: id2label[c], score: 1 / (1 + Math.exp(-d[i * L + c])) });
    out.push(row);
  }
  return out;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const [root, name, text] = process.argv.slice(2);
  const m = await load(root, name);
  const [row] = await classify(m, [text]);
  row.sort((a, b) => b.score - a.score);
  console.log(row.slice(0, 5));
}
