"""Kaggle GPU：比較設定（英文 vs 英文＋機器翻譯繁中），匯出 ONNX int8 並用同一支評測程式量分數。
全部公開資料；程式碼取自公開 repo ElaineChi-art/contract-model。"""
import os, subprocess, sys
W = '/kaggle/working'; T = '/kaggle/tmp'
os.makedirs(T, exist_ok=True)
def sh(c):
    print('$', c, flush=True); subprocess.run(c, shell=True, check=True)
sh('nvidia-smi --query-gpu=name,memory.total --format=csv || true')
sh('pip install -q onnx onnxruntime opencc-python-reimplemented sacremoses 2>&1 | tail -2')
os.chdir(T)
sh('rm -rf repo && git clone -q --depth 1 https://github.com/ElaineChi-art/contract-model repo')
sh('curl -sL -o data.zip https://github.com/TheAtticusProject/cuad/raw/main/data.zip && unzip -q -o data.zip -d cuad')
sh('python repo/src/prep.py cuad prep')
if os.path.exists('/kaggle/input'):
    sh('ls -R /kaggle/input | head')
sh('python repo/src/translate_zh.py prep/train.jsonl prep/train_zh.jsonl 1.0 > translate.out 2>&1; tail -3 translate.out')
CFG = {
    'en': '--epochs 8 --neg_ratio 3 --bs 16 --lr 5e-5 --pool mean --head_lr_mult 20',
    'enzh': '--epochs 8 --neg_ratio 3 --bs 16 --lr 5e-5 --pool mean --head_lr_mult 20 --extra prep/train_zh.jsonl',
}
for name, args in CFG.items():
    o = f'{W}/{name}'
    sh(f'mkdir -p {o}/contract-clause/onnx')
    sh(f'PYTHONUNBUFFERED=1 python repo/src/train.py --data prep --out ck_{name} --budget_min 150 {args} 2>&1 | grep -E --line-buffered "^step|sec/step|VAL|extra|device|Error|Traceback|final"')
    sh(f'python repo/src/export_onnx.py ck_{name} m_{name}/contract-clause 2>&1 | grep -E "MB|inputs|Error"')
    sh(f'python repo/src/evaluate_para.py m_{name}/contract-clause model_quantized.onnx prep {o}/metrics.json repo/data/zh_test.jsonl 2>&1 | tail -50')
    sh(f'cp ck_{name}/train_log.json {o}/ && cp m_{name}/contract-clause/*.json {o}/contract-clause/ && cp m_{name}/contract-clause/onnx/model_quantized.onnx {o}/contract-clause/onnx/')
sh(f'cp prep/data_stats.json prep/train_zh.jsonl {W}/')
