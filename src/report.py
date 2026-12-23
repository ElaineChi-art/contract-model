"""把實際執行產生的 metrics/train_log/data_stats/js_check 轉成 Markdown 表（數字全部直接取自檔案）。
用法: python report.py <dir 內含 metrics.json metrics_fp32.json train_log.json data_stats.json js_check.json browser_check.json> > RESULTS.md"""
import json, os, sys
d = sys.argv[1]
J = lambda f: json.load(open(os.path.join(d, f))) if os.path.exists(os.path.join(d, f)) else None
m, f32, tl, ds, jc, bc = (J(x) for x in ('metrics.json', 'metrics_fp32.json', 'train_log.json', 'data_stats.json', 'js_check.json', 'browser_check.json'))
p = print
p('## 資料量（段落）\n')
p('| 切分 | 合約 | 段落 | 有任一標籤的段落 |\n|---|---|---|---|')
for k, n in (('train', '訓練'), ('val', '驗證（挑門檻用，取自官方訓練合約）'), ('test', '測試（CUAD 官方 test.json）')):
    p(f"| {n} | {ds[k]['contracts']} | {ds[k]['paragraphs']} | {ds[k]['positive_paragraphs']} |")
if tl:
    p(f"\n## 訓練\n\n- 步數 {tl['final_step']}（批次 {tl['args']['bs']}，約 {tl['epochs_done']:.2f} 個 epoch；每 epoch = 全部正例段落＋{tl['args']['neg_ratio']} 倍隨機負例）")
    p(f"- 純訓練時間 {tl['train_minutes']:.1f} 分鐘（GitHub Actions ubuntu-latest 4 vCPU，無 GPU），每步 {tl.get('sec_per_step_first30', 0):.2f} 秒")
    p(f"- 學習率 {tl['args']['lr']}、最長 {tl['args']['max_len']} tokens、凍結詞嵌入")
p('\n## 測試集成績（段落層級）\n')
p('| 模型檔 | 大小 MB | macro P | macro R | macro F1 | macro AUPR | macro P@80%R | micro P | micro R | micro F1 |\n|---|---|---|---|---|---|---|---|---|---|')
for name, x in (('int8（發布版）', m), ('fp32（對照）', f32)):
    if x:
        a, b = x['macro'], x['micro']
        p(f"| {name} | {x['model_mb']} | {a['precision']:.3f} | {a['recall']:.3f} | {a['f1']:.3f} | {a['aupr']:.3f} | {a['p_at_80r']:.3f} | {b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} |")
p(f"\nmacro 只平均測試集有正例的 {m['macro']['n_labels']} 類（Price Restrictions 在測試集 0 個正例段落，不計）。門檻是每類在驗證集上挑 F1 最大的值。\n")
p('### 逐類（int8，依 F1 排序）\n')
p('| 類型 | 測試正例段落 | 門檻 | P | R | F1 | AUPR | P@80%R |\n|---|---|---|---|---|---|---|---|')
per = m['per_label']
for l in sorted(per, key=lambda l: (-per[l]['f1'], l)):
    v = per[l]
    if v['support']:
        p(f"| {l} | {v['support']} | {v['threshold']} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['aupr']:.3f} | {v['p_at_80r']:.3f} |")
z = m.get('zh_test')
if z:
    p(f"\n## 中文小測（行政院定型化契約範本，{z['n']} 段，其中 {z['n_with_label']} 段有標籤；未參與訓練）\n")
    p(f"- Top-1 命中率 {z['top1_acc']:.3f}、Top-3 命中率 {z['top3_acc']:.3f}（只算有標籤的段落：最高分的 1／3 個類型中有正確答案）")
    p(f"- 套用英文驗證集挑的門檻：micro P {z['micro_precision']:.3f} / R {z['micro_recall']:.3f} / F1 {z['micro_f1']:.3f}")
    p('\n| 段落 | 標準答案 | 模型前 3 名 |\n|---|---|---|')
    for it in z['items']:
        p(f"| {it['id']} | {', '.join(it['gold']) or '（無）'} | {'; '.join(f'{a} {b:.2f}' for a, b in it['top3'])} |")
p('\n## transformers.js 一致性\n')
if jc:
    p(f"- Node（transformers.js {jc['transformers_js']}）：{jc['samples']} 段，與 Python onnxruntime 的機率最大差 {jc['max_abs_prob_diff']:.2e}，最高分類型一致 {jc['top1_agree']}/{jc['samples']}，每段 {jc['ms_per_paragraph']:.1f} ms")
if bc:
    p(f"- 無頭 Chromium（WASM）：{'成功' if bc.get('ok') else '失敗'}，{bc.get('samples')} 段，最大差 {bc.get('max_abs_prob_diff', float('nan')):.2e}，最高分一致 {bc.get('top1_agree')}/{bc.get('samples')}，每段 {bc.get('ms_per_paragraph', 0):.1f} ms")
