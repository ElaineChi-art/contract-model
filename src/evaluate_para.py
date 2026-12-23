"""段落層級評測（ONNX Runtime 執行，與發布檔案完全相同的模型）。
用法: python evaluate_para.py <model_dir> <onnx 檔名> <prep_dir> <out.json> [zh_test.jsonl]
- 每類門檻：在驗證集（訓練合約切出的 10%，非測試集）上挑使 F1 最大的門檻；驗證集無正例的類別用 0.5。
- 測試集（CUAD 官方 test.json 的 102 份合約）：逐類 P/R/F1、AUPR（average precision）、80% 召回率下的精確率；
  macro 只平均「測試集有正例」的類別；micro 合併所有類別。"""
import json, os, sys, time
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from sklearn.metrics import average_precision_score, precision_recall_curve

mdir, fname, prep, outp = sys.argv[1:5]
zh = sys.argv[5] if len(sys.argv) > 5 else None
labels = json.load(open(os.path.join(prep, 'labels.json')))
L = len(labels)
tok = AutoTokenizer.from_pretrained(mdir)
so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count() or 4
sess = ort.InferenceSession(os.path.join(mdir, 'onnx', fname), so, providers=['CPUExecutionProvider'])
IN = [i.name for i in sess.get_inputs()]


def load(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')]


def predict(texts, bs=32):
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), L), dtype=np.float32)
    for k in range(0, len(texts), bs):
        idx = order[k:k + bs]
        x = tok([texts[i] for i in idx], truncation=True, max_length=256, padding=True, return_tensors='np')
        lo = sess.run(None, {n: (x[n] if n in x else np.zeros_like(x['input_ids'])).astype(np.int64) for n in IN})[0]
        out[idx] = 1 / (1 + np.exp(-lo))
    return out


def Ymat(rows):
    Y = np.zeros((len(rows), L), dtype=np.int8)
    for i, r in enumerate(rows):
        Y[i, r['labels']] = 1
    return Y


def prf(y, yhat):
    tp = int((y & yhat).sum()); fp = int(((1 - y) & yhat).sum()); fn = int((y & (1 - yhat)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), tp, fp, fn


def p_at_r(y, s, R=0.8):
    pr, rc, _ = precision_recall_curve(y, s)
    ok = pr[rc >= R]
    return float(ok.max()) if len(ok) else 0.0


res = {'model_file': fname, 'model_mb': round(os.path.getsize(os.path.join(mdir, 'onnx', fname)) / 2**20, 1)}
t = time.time()
val = load(os.path.join(prep, 'val.jsonl')); Pv = predict([r['text'] for r in val]); Yv = Ymat(val)
thr = []
for c in range(L):
    if Yv[:, c].sum() == 0:
        thr.append(0.5); continue
    best = (0, 0.5)
    for th in np.arange(0.05, 0.96, 0.025):
        f = prf(Yv[:, c], (Pv[:, c] >= th).astype(np.int8))[2]
        if f > best[0]:
            best = (f, float(th))
    thr.append(round(best[1], 3))
res['thresholds'] = dict(zip(labels, thr))
test = load(os.path.join(prep, 'test.jsonl'))
t1 = time.time(); Pt = predict([r['text'] for r in test]); res['test_infer_sec'] = round(time.time() - t1, 1)
Yt = Ymat(test)
res['test_paragraphs'] = len(test)
per = {}
TH = np.array(thr, dtype=np.float32)
Hat = (Pt >= TH).astype(np.int8)
for c, l in enumerate(labels):
    npos = int(Yt[:, c].sum())
    p, r, f, tp, fp, fn = prf(Yt[:, c], Hat[:, c])
    d = {'support': npos, 'threshold': thr[c], 'precision': round(p, 4), 'recall': round(r, 4), 'f1': round(f, 4), 'tp': tp, 'fp': fp, 'fn': fn}
    if npos:
        d['aupr'] = round(float(average_precision_score(Yt[:, c], Pt[:, c])), 4)
        d['p_at_80r'] = round(p_at_r(Yt[:, c], Pt[:, c]), 4)
    per[l] = d
res['per_label'] = per
has = [l for l in labels if per[l]['support']]
res['macro'] = {k: round(float(np.mean([per[l][k] for l in has])), 4) for k in ('precision', 'recall', 'f1', 'aupr', 'p_at_80r')}
res['macro']['n_labels'] = len(has)
mp, mr, mf, *_ = prf(Yt.reshape(-1), Hat.reshape(-1))
res['micro'] = {'precision': round(mp, 4), 'recall': round(mr, 4), 'f1': round(mf, 4),
                'aupr': round(float(average_precision_score(Yt.reshape(-1), Pt.reshape(-1))), 4)}
if zh and os.path.exists(zh):
    zr = load(zh)
    Pz = predict([r['text'] for r in zr]); Yz = Ymat(zr)
    zres = {'n': len(zr), 'items': []}
    hit1 = hit3 = 0; npos = 0
    for i, r in enumerate(zr):
        top = np.argsort(-Pz[i])[:3]
        it = {'id': r.get('id'), 'gold': [labels[c] for c in r['labels']],
              'top3': [[labels[c], round(float(Pz[i, c]), 3)] for c in top],
              'pred': [labels[c] for c in range(L) if Pz[i, c] >= TH[c]]}
        if r['labels']:
            npos += 1
            hit1 += int(top[0] in r['labels']); hit3 += int(any(c in r['labels'] for c in top))
        zres['items'].append(it)
    zp, zrc, zf, *_ = prf(Yz.reshape(-1), (Pz >= TH).astype(np.int8).reshape(-1))
    zres.update(top1_acc=round(hit1 / max(npos, 1), 4), top3_acc=round(hit3 / max(npos, 1), 4),
                micro_precision=round(zp, 4), micro_recall=round(zrc, 4), micro_f1=round(zf, 4), n_with_label=npos)
    res['zh_test'] = zres
# 給 Node/transformers.js 比對用的樣本（前 20 個測試段落的機率）
samp = [r['text'] for r in test[:200:10]]
res['js_check_samples'] = {'texts': samp, 'probs': predict(samp, bs=1).round(6).tolist()}
res['eval_sec'] = round(time.time() - t, 1)
json.dump(res, open(outp, 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ('model_file', 'model_mb', 'macro', 'micro', 'test_infer_sec')}, indent=1))
top = sorted(has, key=lambda l: -per[l]['f1'])
for l in top:
    print(f"{l:40s} sup={per[l]['support']:4d} P={per[l]['precision']:.3f} R={per[l]['recall']:.3f} F1={per[l]['f1']:.3f} AUPR={per[l]['aupr']:.3f} P@80R={per[l]['p_at_80r']:.3f}")
if 'zh_test' in res:
    print('ZH', {k: v for k, v in res['zh_test'].items() if k != 'items'})
