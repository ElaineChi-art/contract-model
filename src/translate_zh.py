"""把 CUAD 訓練段落機器翻譯成繁體中文，標籤沿用原段落（段落層級標籤不受翻譯影響）。
用法: python translate_zh.py prep/train.jsonl out.jsonl [neg_per_pos=1.0]
- 翻譯模型：Helsinki-NLP/opus-mt-en-zh（Apache-2.0），輸出再用 OpenCC s2twp 轉成臺灣正體用語。
- 只翻「訓練」合約的段落（全部正例＋等量隨機負例），驗證／測試合約完全不碰。"""
import json, random, sys, time
import torch
from transformers import MarianMTModel, MarianTokenizer
import opencc

src, out = sys.argv[1], sys.argv[2]
ratio = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
rows = [json.loads(l) for l in open(src, encoding='utf-8')]
pos = [r for r in rows if r['labels']]
neg = [r for r in rows if not r['labels']]
rng = random.Random(7)
sel = pos + rng.sample(neg, min(len(neg), int(len(pos) * ratio)))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
name = 'Helsinki-NLP/opus-mt-en-zh'
tok = MarianTokenizer.from_pretrained(name)
mt = MarianMTModel.from_pretrained(name).to(dev).eval()
if dev == 'cuda':
    mt = mt.half()
cc = opencc.OpenCC('s2twp')
order = sorted(range(len(sel)), key=lambda i: len(sel[i]['text']))
res = [None] * len(sel)
t0 = time.time()
bs = 48
for k in range(0, len(order), bs):
    idx = order[k:k + bs]
    x = tok([sel[i]['text'] for i in idx], return_tensors='pt', padding=True, truncation=True, max_length=400).to(dev)
    with torch.no_grad():
        y = mt.generate(**x, num_beams=1, max_new_tokens=400)
    for i, t in zip(idx, tok.batch_decode(y, skip_special_tokens=True)):
        res[i] = cc.convert(t)
    if k // bs % 20 == 0:
        print(f'{k}/{len(order)} {time.time() - t0:.0f}s', flush=True)
with open(out, 'w', encoding='utf-8') as f:
    for r, t in zip(sel, res):
        f.write(json.dumps({'doc': r['doc'], 'i': r['i'], 'text': t, 'labels': r['labels'], 'lang': 'zh-mt'}, ensure_ascii=False) + '\n')
print('translated', len(sel), 'pos', len(pos), f'{time.time() - t0:.0f}s')
for r, t in list(zip(sel, res))[:3]:
    print('EN:', r['text'][:200]); print('ZH:', t[:200])
