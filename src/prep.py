"""CUAD → 段落層級多標籤資料。
用法: python prep.py <cuad_data_dir> <out_dir>
- 訓練/測試切分完全依官方檔案：train_separate_questions.json 的合約→訓練，test.json 的合約→測試。
- 訓練合約再以固定種子切出 10% 合約當驗證集（只用來挑每類門檻，不參與梯度）。
- 段落：依換行切，太短的行併入下一段（標題+內文），太長的段以句點切成 <= MAX_CHARS。
- 標籤：段落區間與律師標註片段重疊 >= min(10, 片段長) 字元即為該類正例。"""
import json, os, random, re, sys, hashlib

MAX_CHARS = 1000
MIN_CHARS = 60


def load(p):
    return json.load(open(p, encoding='utf-8'))['data']


def segment(text):
    """回傳 [(start, end)]，以字元偏移表示。"""
    spans, pos = [], 0
    for m in re.finditer(r'[^\n]+', text):
        s, e = m.start(), m.end()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append([s, e])
    # 合併短行到下一段
    merged, cur = [], None
    for s, e in spans:
        if cur is None:
            cur = [s, e]
        elif cur[1] - cur[0] < MIN_CHARS and e - cur[0] <= MAX_CHARS:
            cur[1] = e
        else:
            merged.append(cur)
            cur = [s, e]
    if cur:
        merged.append(cur)
    # 切長段
    out = []
    for s, e in merged:
        while e - s > MAX_CHARS:
            window = text[s:s + MAX_CHARS]
            cut = max(window.rfind('. ', 0, MAX_CHARS), window.rfind('; ', 0, MAX_CHARS))
            if cut < MAX_CHARS // 3:
                cut = window.rfind(' ', 0, MAX_CHARS)
            if cut < MAX_CHARS // 3:
                cut = MAX_CHARS - 1
            out.append((s, s + cut + 1))
            s = s + cut + 1
            while s < e and text[s].isspace():
                s += 1
        if e > s:
            out.append((s, e))
    return out


def build(data, labels):
    rows = []
    for doc in data:
        title = doc['title']
        para = doc['paragraphs'][0]
        ctx = para['context']
        ans = []
        for qa in para['qas']:
            cat = re.sub(r'_\d+$', '', qa['id'].split('__')[-1])
            for a in qa['answers']:
                ans.append((labels.index(cat), a['answer_start'], a['answer_start'] + len(a['text'])))
        for i, (s, e) in enumerate(segment(ctx)):
            lab = sorted({c for c, a0, a1 in ans if min(e, a1) - max(s, a0) >= min(10, a1 - a0)})
            rows.append({'doc': title, 'i': i, 'text': ctx[s:e], 'labels': lab})
    return rows


def main(src, out):
    os.makedirs(out, exist_ok=True)
    train = load(os.path.join(src, 'train_separate_questions.json'))
    test = load(os.path.join(src, 'test.json'))
    labels = []
    for qa in test[0]['paragraphs'][0]['qas']:
        c = qa['id'].split('__')[-1]
        if c not in labels:
            labels.append(c)
    assert len(labels) == 41, len(labels)
    train_titles = {d['title'] for d in train}
    test_titles = {d['title'] for d in test}
    assert not (train_titles & test_titles), '測試合約混入訓練'
    titles = sorted(train_titles)
    random.Random(13).shuffle(titles)
    val_titles = set(titles[:len(titles) // 10])
    tr = [d for d in train if d['title'] not in val_titles]
    va = [d for d in train if d['title'] in val_titles]
    stats = {'labels': labels}
    for name, part in [('train', tr), ('val', va), ('test', test)]:
        rows = build(part, labels)
        with open(os.path.join(out, f'{name}.jsonl'), 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        pos = sum(1 for r in rows if r['labels'])
        stats[name] = {'contracts': len(part), 'paragraphs': len(rows), 'positive_paragraphs': pos,
                       'per_label': [sum(1 for r in rows if i in r['labels']) for i in range(41)],
                       'avg_chars': round(sum(len(r['text']) for r in rows) / len(rows), 1)}
    stats['test_titles_sha256'] = hashlib.sha256('\n'.join(sorted(test_titles)).encode()).hexdigest()
    json.dump(stats, open(os.path.join(out, 'data_stats.json'), 'w'), ensure_ascii=False, indent=1)
    json.dump(labels, open(os.path.join(out, 'labels.json'), 'w'), indent=1)
    for k in ('train', 'val', 'test'):
        print(k, {kk: v for kk, v in stats[k].items() if kk != 'per_label'})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
