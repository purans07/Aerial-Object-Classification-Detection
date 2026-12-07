"""CPU MobileNetV2 transfer learning with epoch-level resume checkpoints."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import torch
from torch import nn
from src.mobilenet_model import MobileNetV2Classifier, make_mobilenet_loader, CLASS_TO_INDEX
from src.mobilenet_recovery import save_recovery, load_recovery
from src.data_preprocessing import seed_everything
from src.predict import _classification_metrics, _save_confusion_matrix
from src.utils import PROJECT_ROOT, load_yaml


def run_training(train_loader, val_loader, model, optimizer, scheduler, output_dir,
                 config, seed=42, max_epochs=15, resume=False):
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    recovery=output_dir/'last_checkpoint.pth'; best_path=output_dir/'best_model.pth'
    lossfn=nn.CrossEntropyLoss(); history=[]; start_epoch=0; best_loss=float('inf');best_acc=0.
    early_stopping_patience=int(config.get('early_stopping_patience',5))
    if resume and recovery.exists():
        ck=load_recovery(recovery,model,optimizer,scheduler)
        start_epoch=int(ck['epoch']);best_loss=float(ck['best_val_loss']);best_acc=float(ck['best_val_accuracy']);history=list(ck['history'])
        print(f'Resuming after completed epoch {start_epoch}',flush=True)
    elif resume:
        print('No recovery checkpoint exists; starting a clean run from the configured initialization.',flush=True)
    payload=None
    best_history_index=max((i for i,row in enumerate(history) if row.get('val_loss')==best_loss),default=-1)
    epochs_without_improvement=len(history)-best_history_index-1
    for epoch in range(start_epoch,max_epochs):
        row={}
        for phase,loader in (('train',train_loader),('val',val_loader)):
            model.train(phase=='train');total=correct=0;loss_sum=0.
            with torch.set_grad_enabled(phase=='train'):
                for x,y in loader:
                    x=x.cpu();y=y.cpu()
                    if phase=='train':optimizer.zero_grad(set_to_none=True)
                    logits=model(x);loss=lossfn(logits,y)
                    if phase=='train':loss.backward();optimizer.step()
                    total+=len(y);correct+=int((logits.argmax(1)==y).sum());loss_sum+=float(loss.detach())*len(y)
            if not total: raise RuntimeError(f'{phase} loader is empty')
            row[phase+'_loss']=loss_sum/total;row[phase+'_accuracy']=correct/total
        scheduler.step(row['val_loss']);row.update(epoch=epoch+1,lr=optimizer.param_groups[0]['lr']);history.append(row)
        improved=row['val_loss']<best_loss
        if improved:
            best_loss=row['val_loss'];best_acc=row['val_accuracy'];epochs_without_improvement=0
        else:
            epochs_without_improvement+=1
        payload={'model_state_dict':model.state_dict(),'state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
          'scheduler_state_dict':scheduler.state_dict(),'epoch':epoch+1,'best_val_loss':best_loss,
          'best_val_accuracy':best_acc,'history':history,'seed':seed,'config':config}
        save_recovery(recovery,payload)
        if improved:save_recovery(best_path,payload)
        (output_dir/'training_history.json').write_text(json.dumps(history,indent=2))
        print(f"epoch {epoch+1}/{max_epochs} train={row['train_accuracy']:.3f} val={row['val_accuracy']:.3f} val_loss={row['val_loss']:.4f}",flush=True)
        if epochs_without_improvement>=early_stopping_patience:break
    if payload is None:
        if not recovery.exists():
            raise RuntimeError('No epoch was completed and no recovery checkpoint exists')
        payload=torch.load(recovery,map_location='cpu')
    save_recovery(output_dir/'final_model.pth',payload)
    return {'history':history,'best_val_loss':best_loss,'best_val_accuracy':best_acc,'completed_epoch':history[-1]['epoch'] if history else start_epoch}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    cfg=load_yaml(PROJECT_ROOT/'config/config.yaml');seed=int(cfg['project']['seed']);seed_everything(seed);torch.set_num_threads(4)
    out=PROJECT_ROOT/'models/mobilenet_v2';out.mkdir(parents=True,exist_ok=True);root=PROJECT_ROOT/'classification_dataset'
    from torchvision.models import MobileNet_V2_Weights
    weights=MobileNet_V2_Weights.DEFAULT
    model=MobileNetV2Classifier(True,weights,True).cpu()
    if not model.pretrained_used or model.network.classifier[-1].out_features!=2:raise RuntimeError('Expected pretrained weights and two-class head')
    conf={'weights':weights.name,'pretrained':True,'class_to_index':CLASS_TO_INDEX,'batch_size':8,'max_epochs':15,'seed':seed,'optimizer':'Adam','learning_rate':.001,'scheduler':'ReduceLROnPlateau','scheduler_patience':2,'early_stopping_patience':5}
    (out/'model_config.json').write_text(json.dumps(conf,indent=2))
    train=make_mobilenet_loader(root,'train',8,seed,weights);val=make_mobilenet_loader(root,'valid',8,seed,weights)
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=.001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',patience=2,factor=.5)
    started=time.monotonic();resume_run=args.resume
    if args.resume and (out/'last_checkpoint.pth').exists():
        try:
            probe=torch.load(out/'last_checkpoint.pth',map_location='cpu')
            if not all(k in probe for k in ('model_state_dict','optimizer_state_dict','scheduler_state_dict','epoch','history')):
                raise ValueError('legacy checkpoint lacks optimizer/scheduler/epoch recovery fields')
        except Exception as exc:
            print(f'Existing checkpoint is not resumable ({exc}); starting a clean pretrained run. Existing files are retained until a new epoch completes.',flush=True)
            # Keep the legacy weights in place until the first new epoch is
            # fully complete; the atomic checkpoint write then replaces them.
            resume_run=False
    try: result=run_training(train,val,model,optimizer,scheduler,out,conf,seed,15,resume_run)
    except KeyboardInterrupt:
        print(f"Interrupted; last completed epoch is in {out/'last_checkpoint.pth'}. Resume with: python -m src.train_mobilenet --resume",flush=True);return
    hist=result['history'];
    import matplotlib.pyplot as plt
    figdir=PROJECT_ROOT/'reports/figures';figdir.mkdir(parents=True,exist_ok=True)
    for key,title,name in [('accuracy','MobileNetV2 accuracy','mobilenet_accuracy.png'),('loss','MobileNetV2 loss','mobilenet_loss.png')]:
        fig,ax=plt.subplots();ax.plot([r['epoch'] for r in hist],[r['train_'+key] for r in hist],label='Train');ax.plot([r['epoch'] for r in hist],[r['val_'+key] for r in hist],label='Validation');ax.set_title(title);ax.set_xlabel('Epoch');ax.legend();fig.tight_layout();fig.savefig(figdir/name,dpi=150);plt.close(fig)
    best=torch.load(out/'best_model.pth',map_location='cpu');model.load_state_dict(best['model_state_dict']);model.eval()
    test=make_mobilenet_loader(root,'test',8,seed,weights);yt=[];yp=[]
    with torch.inference_mode():
        for x,y in test:yt+=y.tolist();yp+=model(x).argmax(1).tolist()
    metrics,report=_classification_metrics(yt,yp);rep=PROJECT_ROOT/'reports';rep.mkdir(exist_ok=True)
    (rep/'mobilenet_evaluation.json').write_text(json.dumps(metrics,indent=2));(rep/'mobilenet_classification_report.txt').write_text(report)
    _save_confusion_matrix(metrics['confusion_matrix'],figdir/'mobilenet_confusion_matrix.png')
    print('training_seconds',time.monotonic()-started,'evaluation',json.dumps(metrics),flush=True)
if __name__=='__main__':main()
