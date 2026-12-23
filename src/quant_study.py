"""比較幾種 int8 量化設定，只用驗證集（訓練合約切出的 10%）挑選，不看測試集。
用法: python quant_study.py <model_dir（含 onnx/model.onnx）> <prep_dir> <out.json>
挑選規則：檔案 < 150 MB 的候選中，驗證集 macro AUPR 最高者 → 存成 onnx/model_quantized.onnx。"""
import json, os, shutil, sys, time
import numpy as np, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer
from sklearn.metrics import average_precision_score

mdir, prep, outp = sys.argv[1:4]
fp32 = os.path.join(mdir, 'onnx', 'model.onnx')
tok = AutoTokenizer.from_pretrained(mdir)
val = [json.loads(l) for l in open(os.path.join(prep, 'val.jsonl'), encoding='utf-8')]
labels = json.load(open(os.path.join(prep, 'labels.json'))); L = len(labels)
Y = np.zeros((len(val), L), dtype=np.int8)
for i, r in enumerate(val):
    Y[i, r['labels']] = 1
has = [c for c in range(L) if Y[:, c].sum()]


def run(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count() or 4
    s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider']); names = [i.name for i in s.get_inputs()]
    P = np.zeros((len(val), L), dtype=np.float32); order = np.argsort([len(r['text']) for r in val])
    for k in range(0, len(val), 32):
        idx = order[k:k + 32]
        x = tok([val[i]['text'] for i in idx], truncation=True, max_length=256, padding=True, return_tensors='np')
        P[idx] = 1 / (1 + np.exp(-s.run(None, {n: x[n].astype(np.int64) for n in names})[0]))
    return P


ref = run(fp32)
res = {'fp32': {'mb': round(os.path.getsize(fp32) / 2**20, 1), 'val_macro_aupr': float(np.mean([average_precision_score(Y[:, c], ref[:, c]) for c in has]))}}
V = {
    'A_matmul_gather_pertensor': dict(op_types_to_quantize=['MatMul', 'Gather'], per_channel=False),
    'B_matmul_gather_perchannel': dict(op_types_to_quantize=['MatMul', 'Gather'], per_channel=True),
    'C_matmul_gather_perchannel_reducerange': dict(op_types_to_quantize=['MatMul', 'Gather'], per_channel=True, reduce_range=True),
    'D_gather_only': dict(op_types_to_quantize=['Gather'], per_channel=False),
    'E_default_all_ops': dict(),
}
# D（只量化詞嵌入）誤差很小但 173 MB；誤差主要來自某些 MatMul 的激活值離群。以下保留部分 FFN 矩陣乘法為 fp32 試試看。
import onnx
_g = onnx.load(fp32, load_external_data=False).graph
_mm = [n.name for n in _g.node if n.op_type == 'MatMul']
ffn_out = [n for n in _mm if '/output/dense/' in n and '/attention/' not in n]
ffn_in = [n for n in _mm if '/intermediate/dense/' in n]
print('MatMul nodes', len(_mm), 'ffn_out', len(ffn_out), 'ffn_in', len(ffn_in), flush=True)
base = dict(op_types_to_quantize=['MatMul', 'Gather'], per_channel=True)
V['F_perchannel_keep_ffn_out_fp32'] = dict(base, nodes_to_exclude=ffn_out)
V['G_perchannel_keep_ffn_in_fp32'] = dict(base, nodes_to_exclude=ffn_in)
V['H_perchannel_keep_last4_ffn_fp32'] = dict(base, nodes_to_exclude=[n for n in ffn_out + ffn_in if any(f'layer.{i}/' in n for i in (8, 9, 10, 11))])
for k, kw in V.items():
    p = os.path.join(mdir, 'onnx', f'q_{k}.onnx')
    t = time.time()
    try:
        extra = {'MatMulConstBOnly': True} if 'MatMul' in kw.get('op_types_to_quantize', ['MatMul']) else {}
        quantize_dynamic(fp32, p, weight_type=QuantType.QInt8, extra_options=extra, **kw)
        P = run(p)
        res[k] = {'mb': round(os.path.getsize(p) / 2**20, 1), 'max_abs_prob_diff': float(np.abs(P - ref).max()), 'mean_abs_prob_diff': float(np.abs(P - ref).mean()),
                  'val_macro_aupr': float(np.mean([average_precision_score(Y[:, c], P[:, c]) for c in has])), 'sec': round(time.time() - t)}
    except Exception as e:
        res[k] = {'error': str(e)[:300]}
    print(k, res[k], flush=True)
ok = [k for k in V if 'mb' in res[k] and res[k]['mb'] < 150]
best = max(ok, key=lambda k: res[k]['val_macro_aupr'])
res['chosen'] = best
shutil.copy(os.path.join(mdir, 'onnx', f'q_{best}.onnx'), os.path.join(mdir, 'onnx', 'model_quantized.onnx'))
for k in V:
    p = os.path.join(mdir, 'onnx', f'q_{k}.onnx')
    if os.path.exists(p):
        os.remove(p)
json.dump(res, open(outp, 'w'), indent=1)
print('fp32', res['fp32'], 'chosen', best)
