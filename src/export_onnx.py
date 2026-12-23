"""checkpoint → transformers.js 目錄結構：config.json、tokenizer*、onnx/model.onnx（fp32）、onnx/model_quantized.onnx（int8 動態量化）。
用法: python export_onnx.py ckpt model_out"""
import json, os, shutil, sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from onnxruntime.quantization import quantize_dynamic, QuantType

ck, out = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(out, 'onnx'), exist_ok=True)
model = AutoModelForSequenceClassification.from_pretrained(ck, attn_implementation='eager').eval()
tok = AutoTokenizer.from_pretrained(ck)
tok.save_pretrained(out)
model.config.save_pretrained(out)
x = tok(['Governing law: State of New York.', 'This Agreement shall be governed by the laws of Taiwan and any dispute'],
        padding=True, return_tensors='pt')
names = [n for n in ('input_ids', 'attention_mask', 'token_type_ids') if n in x]
print('onnx inputs', names)
args = tuple(x[n] for n in names)
pool = getattr(model.config, 'pooling', 'cls')
print('pooling', pool)


class MeanPool(torch.nn.Module):
    """與訓練相同：最後一層隱藏狀態依 attention_mask 取平均 → classifier。輸出名稱仍為 logits，transformers.js 可直接用。"""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, input_ids, attention_mask):
        h = self.m.base_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mk = attention_mask.unsqueeze(-1).to(h.dtype)
        return self.m.classifier((h * mk).sum(1) / mk.sum(1).clamp(min=1))


net = MeanPool(model).eval() if pool == 'mean' else model
if pool == 'mean':
    names = ['input_ids', 'attention_mask']; args = tuple(x[n] for n in names)
fp32 = os.path.join(out, 'onnx', 'model.onnx')
torch.onnx.export(net, args, fp32, input_names=names, output_names=['logits'],
                  dynamic_axes={**{n: {0: 'batch_size', 1: 'sequence_length'} for n in names}, 'logits': {0: 'batch_size'}},
                  opset_version=14, do_constant_folding=True, dynamo=False)
q8 = os.path.join(out, 'onnx', 'model_quantized.onnx')
# 只量化「權重是常數」的 MatMul 與詞嵌入 Gather，注意力分數等動態矩陣乘法保持 fp32，降低量化誤差
quantize_dynamic(fp32, q8, weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gather'],
                 extra_options={'MatMulConstBOnly': True})
# 驗證 onnx 與 torch 一致
import onnxruntime as ort, numpy as np
with torch.no_grad():
    ref = net(*args) if pool == 'mean' else model(**{n: x[n] for n in names}).logits
    ref = ref.numpy()
for p in (fp32, q8):
    s = ort.InferenceSession(p, providers=['CPUExecutionProvider'])
    o = s.run(None, {n: x[n].numpy() for n in names})[0]
    print(os.path.basename(p), 'MB', round(os.path.getsize(p) / 2**20, 1), 'max|logit diff| vs torch', float(np.abs(o - ref).max()))
