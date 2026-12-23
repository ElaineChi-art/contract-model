"""Kaggle GPU：v2 雙語訓練（CUAD 英文＋機器翻譯繁中），匯出 ONNX int8 並用同一支評測程式量分數。
全部公開資料；程式碼取自公開 repo ElaineChi-art/contract-model。"""
import os, subprocess, sys, json
W = '/kaggle/working'; T = '/kaggle/tmp'
os.makedirs(T, exist_ok=True)
def sh(c):
    print('$', c, flush=True); subprocess.run(c, shell=True, check=True)
sh('nvidia-smi --query-gpu=name,memory.total --format=csv || true')
sh('python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())"')
sh('pip install -q onnx onnxruntime opencc-python-reimplemented sacremoses 2>&1 | tail -2')
os.chdir(T)
sh('rm -rf repo && git clone -q --depth 1 https://github.com/ElaineChi-art/contract-model repo')
sh('curl -sL -o data.zip https://github.com/TheAtticusProject/cuad/raw/main/data.zip && unzip -q -o data.zip -d cuad')
sh('python repo/src/prep.py cuad prep')
sh('python repo/src/translate_zh.py prep/train.jsonl prep/train_zh.jsonl 1.0 2>&1 | tail -15')
sh(f'cp prep/train_zh.jsonl {W}/')
sh('python repo/src/train.py --data prep --out ckpt --extra prep/train_zh.jsonl --budget_min 300 --epochs 6 --neg_ratio 3 --bs 32 --lr 1e-4 2>&1 | grep -v Warning')
sh('python repo/src/export_onnx.py ckpt model/contract-clause')
sh(f'cp ckpt/train_log.json prep/data_stats.json {W}/')
for v in ('model_quantized.onnx',):
    sh(f'python repo/src/evaluate_para.py model/contract-clause {v} prep {W}/metrics_{v}.json repo/data/zh_test.jsonl')
sh(f'mkdir -p {W}/contract-clause/onnx && cp model/contract-clause/*.json {W}/contract-clause/ && cp model/contract-clause/onnx/model_quantized.onnx {W}/contract-clause/onnx/')
sh(f'ls -la {W} {W}/contract-clause {W}/contract-clause/onnx')
