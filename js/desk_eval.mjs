// 用「審約台」findereval.js 的同一套規則，在 CUAD 官方測試集 102 份合約上比較：關鍵字 keyword-v1 vs 本模型。
// 規則（照抄 contract-review/test/findereval.js）：段落＝以空白行切開（/\S[\s\S]*?(?=\n\s*\n|$)/g），空白壓成一格；
//   段落與某類標註有任何重疊（a < 段落尾 且 b > 段落頭）＝正例；預測分數 >= 門檻＝陽性；micro 加總 41 類。
// 另外算「類 AUPR」：把所有（段落×類型）依分數排序算 average precision（micro）與逐類平均（macro）。
// 用法: node desk_eval.mjs <cuad test.json> <模型上層資料夾> <模型名> <labels.json> <finder.js 或 -> <out.json> <adapter/finder-contract-clause.js>
// 模型分數一律經由轉接器（審約台實際會用的程式）取得。
import fs from 'node:fs';
import { createRequire } from 'node:module';
import * as T from '@huggingface/transformers';

const [testPath, root, name, labelsPath, finderPath, outPath, adapterPath] = process.argv.slice(2);
const data = JSON.parse(fs.readFileSync(testPath, 'utf8')).data;
const { labels, thresholds } = JSON.parse(fs.readFileSync(labelsPath, 'utf8'));
const L = labels.length;
const docs = data.map(d => {
  const p = d.paragraphs[0]; const ann = [];
  for (const qa of p.qas) { const c = qa.id.split('__').pop().replace(/_\d+$/, ''); for (const a of qa.answers) ann.push([c, a.answer_start, a.answer_start + a.text.length]); }
  const paras = []; const re = /\S[\s\S]*?(?=\n\s*\n|$)/g; let m;
  while ((m = re.exec(p.context))) paras.push({ a: m.index, z: m.index + m[0].length, t: m[0].replace(/\s+/g, ' ') });
  return { paras, ann };
});
const P = docs.flatMap(d => d.paras);
const Y = docs.flatMap(d => d.paras.map(p => labels.map(l => d.ann.some(x => x[0] === l && x[1] < p.z && x[2] > p.a) ? 1 : 0)));
console.log('contracts', docs.length, 'paragraphs', P.length);

function micro(S, thr) {
  let tp = 0, fp = 0, fn = 0; const per = {};
  labels.forEach((l, c) => { let a = 0, b = 0, d = 0; for (let i = 0; i < P.length; i++) { const pr = S[i][c] >= thr(c), t = Y[i][c]; if (pr && t) a++; else if (pr) b++; else if (t) d++; } tp += a; fp += b; fn += d; per[l] = { tp: a, fp: b, fn: d }; });
  return { recall: tp / (tp + fn), precision: tp / (tp + fp), tp, fp, fn, per };
}
function ap(pairs) { // pairs: [score, label]；同分視為同一門檻
  pairs.sort((x, y) => y[0] - x[0]); const pos = pairs.reduce((s, x) => s + x[1], 0); if (!pos) return null;
  let tp = 0, fp = 0, prevR = 0, s = 0;
  for (let i = 0; i < pairs.length; i++) { if (pairs[i][1]) tp++; else fp++; if (i + 1 < pairs.length && pairs[i + 1][0] === pairs[i][0]) continue; const r = tp / pos; s += (r - prevR) * (tp / (tp + fp)); prevR = r; }
  return s;
}
function apStats(S) {
  const all = []; const per = [];
  for (let c = 0; c < L; c++) { const pc = P.map((_, i) => [S[i][c], Y[i][c]]); all.push(...pc); const v = ap(pc); if (v !== null) per.push(v); }
  return { micro_ap: ap(all), macro_ap: per.reduce((a, b) => a + b, 0) / per.length, n_labels: per.length };
}
const res = { protocol: 'contract-review/test/findereval.js（空白行切段、任何重疊即正例、micro）', test_contracts: docs.length, paragraphs: P.length, positives: Y.flat().reduce((a, b) => a + b, 0) };

if (finderPath && finderPath !== '-') {
  const F = createRequire(import.meta.url)(finderPath);
  const out = await F.keyword.predict(P.map(p => p.t));
  const S = out.map(o => labels.map(l => o['cuad:' + l] || 0));
  res.keyword_v1 = { at_0_5: micro(S, () => 0.5), ...apStats(S) };
  console.log('keyword-v1', res.keyword_v1.at_0_5.recall.toFixed(3), res.keyword_v1.at_0_5.precision.toFixed(3), res.keyword_v1.micro_ap.toFixed(3));
}
const ContractClauseFinder = createRequire(import.meta.url)(adapterPath);
const meta = JSON.parse(fs.readFileSync(labelsPath, 'utf8'));
const finder = ContractClauseFinder({ transformers: T, modelRoot: root, modelName: name, labelsJson: meta, calibrate: false, batch: 16 });
const S = new Array(P.length); const order = P.map((p, i) => i).sort((a, b) => P[a].t.length - P[b].t.length);
const t0 = Date.now();
for (let k = 0; k < order.length; k += 160) {
  const idx = order.slice(k, k + 160);
  const out = await finder.predict(idx.map(i => P[i].t));
  idx.forEach((i, j) => { S[i] = labels.map(l => out[j]['cuad:' + l]); });
  if (k % 1600 === 0) console.log(k, '/', P.length, ((Date.now() - t0) / 1000).toFixed(0) + 's');
}
// 轉接器 calibrate=true 時「分數 >= 0.5」等同「機率 >= 該類門檻」：抽查一致
const cal = ContractClauseFinder({ transformers: T, modelRoot: root, modelName: name, labelsJson: meta, calibrate: true, batch: 16 });
const chk = await cal.predict(P.slice(0, 50).map(p => p.t)); let agree = 0, tot = 0;
chk.forEach((r, i) => labels.forEach((l, c) => { tot++; if ((r['cuad:' + l] >= 0.5) === (S[i][c] >= (thresholds[l] ?? 0.5))) agree++; }));
res.adapter_calibration_check = { agree, total: tot };
res.model = { at_0_5: micro(S, () => 0.5), at_val_thresholds: micro(S, c => thresholds[labels[c]] ?? 0.5), ...apStats(S) };
console.log('model@0.5', res.model.at_0_5.recall.toFixed(3), res.model.at_0_5.precision.toFixed(3), 'model@val', res.model.at_val_thresholds.recall.toFixed(3), res.model.at_val_thresholds.precision.toFixed(3), 'microAP', res.model.micro_ap.toFixed(3), 'macroAP', res.model.macro_ap.toFixed(3));
fs.writeFileSync(outPath, JSON.stringify(res, null, 1));
