"""在 CPU 上微調多語言編碼器做 41 類 CUAD 段落多標籤分類（時間預算制）。
用法: python train.py --data prep --out ckpt --budget_min 280"""
import argparse, json, math, os, random, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--base', default='intfloat/multilingual-e5-small')
ap.add_argument('--budget_min', type=float, default=280)
ap.add_argument('--epochs', type=float, default=4)
ap.add_argument('--neg_ratio', type=float, default=1.5)
ap.add_argument('--max_len', type=int, default=256)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--lr', type=float, default=8e-5)
ap.add_argument('--max_steps', type=int, default=0)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--fp16', type=int, default=0)
ap.add_argument('--pool', default='mean', choices=['mean', 'cls'])
ap.add_argument('--head_lr_mult', type=float, default=20.0)
ap.add_argument('--extra', default='', help='額外訓練段落 jsonl（例如機器翻譯成繁中的 CUAD 訓練段落）')
a = ap.parse_args()

T0 = time.time()
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
torch.set_num_threads(os.cpu_count() or 4)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', DEV, flush=True)
labels = json.load(open(os.path.join(a.data, 'labels.json')))
L = len(labels)
rows = [json.loads(l) for l in open(os.path.join(a.data, 'train.jsonl'), encoding='utf-8')]
if a.extra:
    ex = [json.loads(l) for l in open(a.extra, encoding='utf-8')]
    print('extra rows', len(ex), flush=True)
    rows += ex
tok = AutoTokenizer.from_pretrained(a.base)
enc = tok([r['text'] for r in rows], truncation=True, max_length=a.max_len)['input_ids']
Y = np.zeros((len(rows), L), dtype=np.float32)
for i, r in enumerate(rows):
    Y[i, r['labels']] = 1
pos_idx = [i for i, r in enumerate(rows) if r['labels']]
neg_idx = [i for i, r in enumerate(rows) if not r['labels']]
n_neg = int(len(pos_idx) * a.neg_ratio)
per_epoch = len(pos_idx) + n_neg
steps_per_epoch = math.ceil(per_epoch / a.bs)
# 每類正例權重：依抽樣後的比例 sqrt(neg/pos)，夾在 [1, 8]
p = Y[pos_idx].sum(0)
pw = np.clip(np.sqrt((per_epoch - p) / np.maximum(p, 1)), 1, 8).astype(np.float32)
print(f'train rows={len(rows)} pos={len(pos_idx)} neg_sampled/epoch={n_neg} steps/epoch={steps_per_epoch}', flush=True)

model = AutoModelForSequenceClassification.from_pretrained(
    a.base, num_labels=L, problem_type='multi_label_classification',
    id2label={i: l for i, l in enumerate(labels)}, label2id={l: i for i, l in enumerate(labels)})
# 凍結詞嵌入（25 萬詞 × 384 維佔參數 80%，凍結可大幅省 CPU 時間，也保留多語言對齊）
model.base_model.embeddings.word_embeddings.weight.requires_grad = False
model.config.pooling = a.pool   # 自訂欄位：匯出 ONNX 時用同樣的池化
params = [p_ for p_ in model.parameters() if p_.requires_grad]
head = [p_ for n_, p_ in model.named_parameters() if p_.requires_grad and n_.startswith('classifier')]
body = [p_ for n_, p_ in model.named_parameters() if p_.requires_grad and not n_.startswith('classifier')]
print('trainable params', sum(p_.numel() for p_ in params), 'head', sum(p_.numel() for p_ in head), flush=True)
opt = torch.optim.AdamW([{'params': body, 'mult': 1.0}, {'params': head, 'mult': a.head_lr_mult}], lr=a.lr, weight_decay=0.01)


def forward(ids, att):
    if a.pool == 'cls':
        return model(input_ids=ids, attention_mask=att).logits
    h = model.base_model(input_ids=ids, attention_mask=att).last_hidden_state
    m = att.unsqueeze(-1).to(h.dtype)
    pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
    return model.classifier(model.dropout(pooled))
scaler = torch.amp.GradScaler('cuda', enabled=DEV == 'cuda' and bool(a.fp16))
model.to(DEV)
lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw).to(DEV))


def epoch_batches(ep):
    rng = random.Random(a.seed + ep)
    idx = pos_idx + rng.sample(neg_idx, n_neg)
    rng.shuffle(idx)
    # 長度分桶：每 50 批內依長度排序，減少 padding
    out, chunk = [], a.bs * 50
    for k in range(0, len(idx), chunk):
        c = sorted(idx[k:k + chunk], key=lambda i: len(enc[i]))
        out += [c[j:j + a.bs] for j in range(0, len(c), a.bs)]
    rng.shuffle(out)
    return out


def collate(b):
    m = max(len(enc[i]) for i in b)
    ids = torch.full((len(b), m), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(b), m), dtype=torch.long)
    for k, i in enumerate(b):
        ids[k, :len(enc[i])] = torch.tensor(enc[i]); att[k, :len(enc[i])] = 1
    return ids, att, torch.tensor(Y[b])


def save(tag):
    model.to('cpu').save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    json.dump(log, open(os.path.join(a.out, 'train_log.json'), 'w'), indent=1)
    model.to(DEV)
    print(f'[saved {tag}]', flush=True)


planned = int(steps_per_epoch * a.epochs)
if a.max_steps:
    planned = min(planned, a.max_steps)
total = planned
warm = max(10, int(0.06 * total))
budget = a.budget_min * 60
log = {'args': vars(a), 'pos_weight': pw.tolist(), 'steps_per_epoch': steps_per_epoch, 'events': []}
step, ep, t_train0, last_save, run_loss = 0, 0, time.time(), time.time(), 0.0
model.train()
done = False
while not done:
    for b in epoch_batches(ep):
        if step == 30:  # 量速度後依時間預算調整總步數
            sps = (time.time() - t_train0) / 30
            remain = budget - (time.time() - T0) - 120
            total = max(31, min(planned, int(remain / sps)))
            warm = min(warm, max(10, int(0.06 * total)))
            print(f'sec/step={sps:.3f} planned={planned} -> total={total} (≈{total / steps_per_epoch:.2f} epochs)', flush=True)
            log['sec_per_step_first30'] = sps; log['total_steps'] = total
        lr = a.lr * (step / warm if step < warm else max(0.0, (total - step) / max(1, total - warm)))
        for g in opt.param_groups:
            g['lr'] = lr * g['mult']
        ids, att, y = collate(b)
        ids, att, y = ids.to(DEV), att.to(DEV), y.to(DEV)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=DEV == 'cuda' and bool(a.fp16)):
            logits = forward(ids, att)
        loss = lossf(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad()
        step += 1; run_loss += loss.item()
        if step % 100 == 0:
            el = time.time() - T0
            print(f'step {step}/{total} ep {ep} loss {run_loss / 100:.4f} lr {lr:.2e} elapsed {el / 60:.1f}m', flush=True)
            log['events'].append({'step': step, 'loss': run_loss / 100, 'elapsed_min': el / 60})
            run_loss = 0.0
        if time.time() - last_save > 1800:
            save(f'step{step}'); last_save = time.time()
        if step >= total or time.time() - T0 > budget:
            done = True
            break
    ep += 1
log['final_step'] = step
log['epochs_done'] = step / steps_per_epoch
log['train_minutes'] = (time.time() - t_train0) / 60
save('final')
# 驗證集快速檢查（只用驗證合約，不碰測試集）
try:
    from sklearn.metrics import average_precision_score
    model.eval()
    vr = [json.loads(l) for l in open(os.path.join(a.data, 'val.jsonl'), encoding='utf-8')]
    venc = tok([r['text'] for r in vr], truncation=True, max_length=a.max_len)['input_ids']
    VY = np.zeros((len(vr), L), dtype=np.int8)
    for i, r in enumerate(vr):
        VY[i, r['labels']] = 1
    VP = np.zeros((len(vr), L), dtype=np.float32)
    order = sorted(range(len(vr)), key=lambda i: len(venc[i]))
    with torch.no_grad():
        for k in range(0, len(order), 64):
            b = order[k:k + 64]; m = max(len(venc[i]) for i in b)
            ids = torch.full((len(b), m), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(b), m), dtype=torch.long)
            for j, i in enumerate(b):
                ids[j, :len(venc[i])] = torch.tensor(venc[i]); att[j, :len(venc[i])] = 1
            VP[b] = torch.sigmoid(forward(ids.to(DEV), att.to(DEV))).float().cpu().numpy()
    has = [c for c in range(L) if VY[:, c].sum()]
    log['val_macro_aupr'] = float(np.mean([average_precision_score(VY[:, c], VP[:, c]) for c in has]))
    log['val_micro_aupr'] = float(average_precision_score(VY.reshape(-1), VP.reshape(-1)))
    print('VAL macro AUPR %.4f micro AUPR %.4f' % (log['val_macro_aupr'], log['val_micro_aupr']), flush=True)
    json.dump(log, open(os.path.join(a.out, 'train_log.json'), 'w'), indent=1)
except Exception as e:
    print('val check failed', e)
print(json.dumps({k: v for k, v in log.items() if k != 'events'}, indent=1))
