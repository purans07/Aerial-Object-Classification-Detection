import pytest
import torch
from src.mobilenet_recovery import save_recovery,load_recovery

def setup_objects():
 m=torch.nn.Linear(3,2);o=torch.optim.Adam(m.parameters(),lr=.01);s=torch.optim.lr_scheduler.ReduceLROnPlateau(o,patience=0)
 return m,o,s

def payload(m,o,s):
 return {'model_state_dict':m.state_dict(),'optimizer_state_dict':o.state_dict(),'scheduler_state_dict':s.state_dict(),'epoch':4,'best_val_loss':.3,'best_val_accuracy':.8,'history':[{'epoch':4,'val_loss':.3}],'seed':42,'config':{'batch':2}}

def test_atomic_checkpoint_restores_all_states(tmp_path):
 m,o,s=setup_objects();x=payload(m,o,s);p=tmp_path/'last_checkpoint.pth';save_recovery(p,x)
 m2,o2,s2=setup_objects();loaded=load_recovery(p,m2,o2,s2)
 assert loaded['epoch']==4 and loaded['history']==x['history']
 assert loaded['best_val_loss']==.3 and loaded['seed']==42
 assert o2.param_groups[0]['lr']==o.param_groups[0]['lr']
 assert s2.state_dict()==s.state_dict()

def test_missing_and_invalid_checkpoint(tmp_path):
 m,o,s=setup_objects();assert load_recovery(tmp_path/'missing.pth',m,o,s) is None
 p=tmp_path/'bad.pth';torch.save({'epoch':2},p)
 with pytest.raises(ValueError,match='Invalid MobileNet recovery checkpoint'):load_recovery(p,m,o,s)

def test_best_model_not_replaced_by_worse_checkpoint(tmp_path):
 from src.train_mobilenet import run_training
 m=torch.nn.Linear(2,2);o=torch.optim.Adam(m.parameters(),lr=.01);s=torch.optim.lr_scheduler.ReduceLROnPlateau(o,patience=1)
 batches=[(torch.tensor([[1.,0.],[0.,1.]]),torch.tensor([0,1]))]
 cfg={'pretrained':False};run_training(batches,batches,m,o,s,tmp_path,cfg,max_epochs=1)
 best_path=tmp_path/'best_model.pth';best=torch.load(best_path,map_location='cpu')
 before={k:v.clone() for k,v in best['model_state_dict'].items()}
 # Force the resumed epoch to be worse than the recorded best so the test
 # exercises the conditional best-checkpoint write.
 recovery_path=tmp_path/'last_checkpoint.pth';ck=torch.load(recovery_path,map_location='cpu')
 ck['best_val_loss']=-1.;save_recovery(recovery_path,ck)
 m2=torch.nn.Linear(2,2);o2=torch.optim.Adam(m2.parameters(),lr=.01);s2=torch.optim.lr_scheduler.ReduceLROnPlateau(o2,patience=1)
 run_training(batches,batches,m2,o2,s2,tmp_path,cfg,max_epochs=2,resume=True)
 after=torch.load(best_path,map_location='cpu')
 assert after['epoch']==1
 assert all(torch.equal(before[k],v) for k,v in after['model_state_dict'].items())

def test_resume_starts_next_epoch_and_keeps_history(tmp_path):
 from src.train_mobilenet import run_training
 m=torch.nn.Linear(2,2);o=torch.optim.Adam(m.parameters(),lr=.01);s=torch.optim.lr_scheduler.ReduceLROnPlateau(o,patience=1)
 batches=[(torch.tensor([[1.,0.],[0.,1.]]),torch.tensor([0,1]))]
 run_training(batches,batches,m,o,s,tmp_path,{'synthetic':True},max_epochs=1)
 m2=torch.nn.Linear(2,2);o2=torch.optim.Adam(m2.parameters(),lr=.01);s2=torch.optim.lr_scheduler.ReduceLROnPlateau(o2,patience=1)
 result=run_training(batches,batches,m2,o2,s2,tmp_path,{'synthetic':True},max_epochs=2,resume=True)
 assert [row['epoch'] for row in result['history']]==[1,2]
 assert torch.load(tmp_path/'last_checkpoint.pth',map_location='cpu')['epoch']==2
