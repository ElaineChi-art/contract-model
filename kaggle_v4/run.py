"""Kaggle GPU：最終模型（英文＋機器翻譯繁中）訓練 → ONNX → 只用驗證集挑量化設定 → 同一支評測程式量測試集與中文小測。
全部公開資料；程式碼取自公開 repo ElaineChi-art/contract-model。"""
import os, subprocess
W = '/kaggle/working'; T = '/kaggle/tmp'
os.makedirs(T, exist_ok=True)
def sh(c):
    print('$', c, flush=True); subprocess.run(c, shell=True, check=True)
sh('nvidia-smi --query-gpu=name,memory.total --format=csv || true')
sh('python -c "import torch,transformers,sys;print(sys.version.split()[0],torch.__version__,transformers.__version__)"')
sh('pip install -q onnx onnxruntime opencc-python-reimplemented sacremoses 2>&1 | tail -2')
os.chdir(T)
sh('rm -rf repo && git clone -q --depth 1 https://github.com/ElaineChi-art/contract-model repo && git -C repo log -1 --format=%H')
sh('curl -sL -o data.zip https://github.com/TheAtticusProject/cuad/raw/main/data.zip && unzip -q -o data.zip -d cuad')
sh('python repo/src/prep.py cuad prep')
sh('python repo/src/translate_zh.py prep/train.jsonl prep/train_zh.jsonl 1.0 > translate.out 2>&1; tail -3 translate.out')
ARGS = '--epochs 8 --neg_ratio 3 --bs 16 --lr 5e-5 --pool mean --head_lr_mult 20 --extra prep/train_zh.jsonl'
sh(f'PYTHONUNBUFFERED=1 python repo/src/train.py --data prep --out ck --budget_min 200 {ARGS} > train.out 2>&1; grep -E "sec/step|VAL|extra|trainable|Error|Traceback" train.out; tail -20 train.out')
sh('python repo/src/export_onnx.py ck model/contract-clause 2>&1 | grep -vi warn | tail -8')
sh(f'python repo/src/quant_study.py model/contract-clause prep {W}/quant_study.json')
sh(f'python repo/src/evaluate_para.py model/contract-clause model_quantized.onnx prep {W}/metrics.json repo/data/zh_test.jsonl 2>&1 | tail -50')
sh(f'python repo/src/evaluate_para.py model/contract-clause model.onnx prep {W}/metrics_fp32.json repo/data/zh_test.jsonl 2>&1 | tail -8')
sh(f'mkdir -p {W}/contract-clause/onnx && cp model/contract-clause/*.json {W}/contract-clause/ && cp model/contract-clause/onnx/model_quantized.onnx {W}/contract-clause/onnx/')
sh(f'cp ck/train_log.json prep/data_stats.json translate.out train.out {W}/ && head -c 3000 prep/train_zh.jsonl > {W}/train_zh_sample.jsonl')
sh(f'cp model/contract-clause/onnx/model.onnx {W}/model_fp32.onnx')
sh(f'ls -la {W} {W}/contract-clause {W}/contract-clause/onnx')
