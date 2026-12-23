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
    p(f"- 純訓練時間 {tl['train_minutes']:.1f} 分鐘，每步 {tl.get('sec_per_step_first30', 0):.2f} 秒")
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
de = J('desk_eval.json')
if de:
    k, mo = de['keyword_v1'], de['model']
    p(f"\n## 與審約台 keyword-v1 同規則比較（contract-review/test/findereval.js 的規則，CUAD 官方測試 {de['test_contracts']} 份）\n")
    p(f"段落以空白行切開（共 {de['paragraphs']} 段），段落與標註任何重疊即正例（共 {de['positives']} 個段落×類型正例），micro 加總。分數由 `adapter/finder-contract-clause.js`（審約台會用的轉接器）在本機 Node（transformers.js 3.8.1）產生；keyword-v1 取自 contract-review `docs/finder.js`（commit 10ff52f，唯讀引用）。轉接器 calibrate 模式抽查 {de['adapter_calibration_check']['agree']}/{de['adapter_calibration_check']['total']} 與「機率 ≥ 門檻」一致（不一致者為批次組成不同造成的 int8 微小數值差，剛好落在門檻邊緣）。\n")
    p('| 方法 | 門檻 | 召回 | 精確 | 類 AUPR（micro） | 類 AUPR（macro） |\n|---|---|---|---|---|---|')
    p(f"| keyword-v1 | 0.5 | {k['at_0_5']['recall']:.1%} | {k['at_0_5']['precision']:.1%} | {k['micro_ap']:.3f} | {k['macro_ap']:.3f} |")
    p(f"| 本模型 | 0.5 | {mo['at_0_5']['recall']:.1%} | {mo['at_0_5']['precision']:.1%} | {mo['micro_ap']:.3f} | {mo['macro_ap']:.3f} |")
    p(f"| 本模型 | 每類驗證集門檻（轉接器預設） | {mo['at_val_thresholds']['recall']:.1%} | {mo['at_val_thresholds']['precision']:.1%} | 同上 | 同上 |")
    p("\n「類 AUPR」＝把所有（段落×類型）依分數排序算 average precision；keyword-v1 只有 0／0.5／0.9 三種分數，所以它的 AUPR 偏低是天生的。這**不是** CUAD 官方 AUPR（官方是片段抽取、以 Jaccard 判定命中，且每題取多個候選片段）。")
qs = J('quant_study.json')
if qs:
    p('\n## 量化設定比較（只看驗證集挑選）\n\n| 設定 | MB | 驗證集 macro AUPR | 與 fp32 機率最大差 | 平均差 |\n|---|---|---|---|---|')
    p(f"| fp32（未量化） | {qs['fp32']['mb']} | {qs['fp32']['val_macro_aupr']:.4f} | — | — |")
    for kk, v in qs.items():
        if kk in ('fp32', 'chosen') or 'mb' not in v:
            continue
        p(f"| {kk}{'（採用）' if kk == qs['chosen'] else ''} | {v['mb']} | {v['val_macro_aupr']:.4f} | {v['max_abs_prob_diff']:.3f} | {v['mean_abs_prob_diff']:.4f} |")
