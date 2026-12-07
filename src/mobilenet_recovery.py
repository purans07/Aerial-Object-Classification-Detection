"""Atomic, validated epoch-boundary recovery for MobileNetV2 training."""
from __future__ import annotations
import os
from pathlib import Path
import torch

REQUIRED=('model_state_dict','optimizer_state_dict','scheduler_state_dict','epoch','best_val_loss','best_val_accuracy','history','seed','config')

def save_recovery(path, payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(payload,tmp);os.replace(tmp,path)

def load_recovery(path, model, optimizer, scheduler):
    path=Path(path)
    if not path.is_file(): return None
    try:
        ckpt=torch.load(path,map_location='cpu')
        if any(k not in ckpt for k in REQUIRED): raise ValueError('checkpoint missing required recovery fields')
        model.load_state_dict(ckpt['model_state_dict'],strict=True)
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        return ckpt
    except Exception as exc:
        raise ValueError(f'Invalid MobileNet recovery checkpoint {path}: {exc}') from exc
