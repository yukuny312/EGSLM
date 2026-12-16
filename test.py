"""Lightweight inference for saved checkpoints and patient-level CSV."""
import argparse
import torch
from torch.utils.data import DataLoader
from config import Config
from dataset.dataloader import LongitudinalDataset,collate
from models.network import EGSLM
from utils.tools import to_device

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--visits',type=int,default=3)
    a=p.parse_args();device='cuda' if torch.cuda.is_available() else 'cpu'
    ckpt=torch.load(a.checkpoint,map_location=device,weights_only=False)
    cfg=Config(**ckpt['config']);model=EGSLM(cfg).to(device);model.load_state_dict(ckpt['model']);model.eval()
    for batch in DataLoader(LongitudinalDataset(a.csv,n_visits=a.visits),batch_size=cfg.batch_size,collate_fn=collate):
        batch=to_device(batch,device)
        with torch.no_grad():out=model(batch['images'],batch['image_mask'],batch['visit_mask'],batch['times'])
        for pid,curve in zip(batch['patient_id'],out['survival']):print(pid,'2y risk=',float(1-curve[int(24/cfg.months_per_bin)-1]),'6y survival=',float(curve[-1]))
if __name__=='__main__':main()
