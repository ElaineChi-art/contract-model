// 驗證：transformers.js 的輸出要與 Python onnxruntime（同一個 int8 檔）一致。
// 用法: node check.mjs <root> <name> <metrics_int8.json> <out.json>
import fs from 'node:fs';
import { load, classify } from './infer.mjs';

const [root, name, metricsPath, outPath] = process.argv.slice(2);
const ref = JSON.parse(fs.readFileSync(metricsPath, 'utf8')).js_check_samples;
const m = await load(root, name);
const t0 = Date.now();
let maxDiff = 0, top1Agree = 0;
for (let i = 0; i < ref.texts.length; i++) {
  const [row] = await classify(m, [ref.texts[i]]);   // 一次一段，避免 padding 影響
  const js = row.map(r => r.score);
  const py = ref.probs[i];
  for (let c = 0; c < js.length; c++) maxDiff = Math.max(maxDiff, Math.abs(js[c] - py[c]));
  // Python 端機率四捨五入到 6 位，近乎同分時 argmax 可能互換：只要 JS 最高分的類型在 Python 端也與最高分相差 < 1e-5 就算一致
  const am = a => a.indexOf(Math.max(...a));
  if (Math.max(...py) - py[am(js)] < 1e-5) top1Agree++;
}
const zh = await classify(m, ['本契約之準據法為中華民國法律，並以臺灣臺北地方法院為第一審管轄法院。']);
zh[0].sort((a, b) => b.score - a.score);
const res = { samples: ref.texts.length, max_abs_prob_diff: maxDiff, top1_agree: top1Agree,
  ms_per_paragraph: (Date.now() - t0) / ref.texts.length, zh_demo_top3: zh[0].slice(0, 3),
  transformers_js: JSON.parse(fs.readFileSync(new URL('./node_modules/@huggingface/transformers/package.json', import.meta.url))).version };
console.log(JSON.stringify(res, null, 1));
fs.writeFileSync(outPath, JSON.stringify(res, null, 1));
if (maxDiff > 0.02 || top1Agree < ref.texts.length) { console.error('與 Python 輸出不一致'); process.exit(1); }
