import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from config import Config
from dataset.dataloader import LongitudinalDataset,collate
from models.network import EGSLM
from utils.losses import compute_losses
from utils.logger import get_logger
from utils.tools import seed_everything,to_device

def fit(csv_path,output,n_visits=3,n_splits=5,fold=None):
    cfg=Config();seed_everything(cfg.seed);log=get_logger();device='cuda' if torch.cuda.is_available() else 'cpu'
    df=pd.read_csv(csv_path)
    # Participant-level outcome proxy for outer stratification; valid only if preconstructed for landmarks.
    people=df.sort_values('visit_time_months').drop_duplicates('patient_id',keep='last')
    ids=people.patient_id.astype(str).values; y=people.event.astype(int).values
    outer=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=cfg.seed)
    Path(output).mkdir(parents=True,exist_ok=True)
    for k,(dev_idx,test_idx) in enumerate(outer.split(ids,y)):
        if fold is not None and k!=fold:continue
        dev_ids,val_ids=train_test_split(ids[dev_idx],stratify=y[dev_idx],test_size=cfg.train_val_fraction,random_state=cfg.seed)
        datasets={name:LongitudinalDataset(csv_path,part,n_visits) for name,part in [('train',dev_ids),('val',val_ids),('test',ids[test_idx]) ]}
        if any(len(d)==0 for d in datasets.values()):raise ValueError('Empty dataset after visit selection; preconstruct eligible cohort first')
        loaders={name:DataLoader(ds,batch_size=cfg.batch_size,shuffle=name=='train',collate_fn=collate,num_workers=cfg.num_workers) for name,ds in datasets.items()}
        model=EGSLM(cfg).to(device)
        downstream=[p for n,p in model.named_parameters() if not n.startswith('encoder.')]
        optimizer=torch.optim.Adam([{'params':downstream,'lr':cfg.lr_downstream},{'params':list(model.encoder.net.layer4.parameters()),'lr':cfg.lr_encoder}])
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=cfg.lr_factor,patience=3) # ASSUMPTION patience
        best=float('inf');bad=0
        for epoch in range(cfg.epochs):
            model.encoder.freeze(fine_tune_last_block=epoch>=cfg.freeze_epochs)
            values={}
            for phase in ['train','val']:
                model.train(phase=='train')
                if phase=='val':model.eval()
                sum_loss=0;count=0
                for batch in loaders[phase]:
                    batch=to_device(batch,device)
                    with torch.set_grad_enabled(phase=='train'):
                        outputs=model(batch['images'],batch['image_mask'],batch['visit_mask'],batch['times'])
                        losses=compute_losses(model,outputs,batch)
                        if phase=='train':
                            optimizer.zero_grad(set_to_none=True)
                            losses['total'].backward();optimizer.step()
                    sum_loss+=losses['survival'].item()*len(batch['event']) if phase=='val' else losses['total'].item()*len(batch['event']);count+=len(batch['event'])
                values[phase]=sum_loss/count
            scheduler.step(values['val'])
            log.info('fold=%d epoch=%d train_total=%.4f val_survival=%.4f',k,epoch+1,values['train'],values['val'])
            if values['val']<best:
                best=values['val'];bad=0
                torch.save({'model':model.state_dict(),'config':vars(cfg),'fold':k,'epoch':epoch},f'{output}/fold{k}_best.pt')
            else:
                bad+=1
                if bad>=cfg.early_patience:break
        # Fixed test predictions; fold held out throughout training.
        ckpt=torch.load(f'{output}/fold{k}_best.pt',map_location=device,weights_only=False)
        model.load_state_dict(ckpt['model']);model.eval()
        records=[]
        with torch.no_grad():
            for batch in loaders['test']:
                batch=to_device(batch,device)
                out=model(batch['images'],batch['image_mask'],batch['visit_mask'],batch['times'])
                for i,pid in enumerate(batch['patient_id']):
                    records.append(dict(patient_id=pid,followup_months=float(batch['followup_months'][i]),event=int(batch['event'][i]),risk_24m=float(1-out['survival'][i,int(24/cfg.months_per_bin)-1]),survival_72m=float(out['survival'][i,-1])))
        pd.DataFrame(records).to_csv(f'{output}/fold{k}_oof.csv',index=False)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--csv',required=True);a.add_argument('--output',default='runs');a.add_argument('--visits',type=int,choices=[3,4],default=3);a.add_argument('--fold',type=int,default=None)
    args=a.parse_args();fit(args.csv,args.output,args.visits,fold=args.fold)
