"""One CSV row per patient-visit-image; preprocessed images must be available locally."""
import ast
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class LongitudinalDataset(Dataset):
    def __init__(self,csv_path,patient_ids=None,n_visits=3):
        df=pd.read_csv(csv_path)
        mandatory={'patient_id','visit_time_months','image_path','followup_months','event'}
        if not mandatory.issubset(df): raise ValueError(f'Missing columns: {mandatory-set(df)}')
        if patient_ids is not None:df=df[df.patient_id.astype(str).isin(set(map(str,patient_ids)))]
        self.items=[]
        for pid,g in df.groupby('patient_id',sort=False):
            visits=[]
            for time,v in g.groupby('visit_time_months',sort=True):
                visits.append((float(time),v.image_path.tolist()))
            if len(visits)<n_visits:continue
            visits=visits[:n_visits]
            # Outcomes must already be recomputed relative to the selected landmark.
            selected=g[g.visit_time_months==visits[-1][0]]
            if len(selected)==0:raise ValueError('No landmark outcomes')
            row=selected.iloc[0]
            self.items.append((str(pid),visits,float(row.followup_months),int(row.event)))
        self.transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        pid,visits,months,event=self.items[i]
        images=[]
        for _,paths in visits:
            images.append(torch.stack([self.transform(Image.open(p).convert('RGB')) for p in paths]))
        return dict(patient_id=pid,images=images,times=torch.tensor([t-visits[0][0] for t,_ in visits]),followup_months=torch.tensor(months),event=torch.tensor(event))

def collate(batch):
    B=len(batch);T=max(len(b['images']) for b in batch);N=max(im.shape[0] for b in batch for im in b['images'])
    images=torch.zeros(B,T,N,3,224,224)
    image_mask=torch.zeros(B,T,N,dtype=torch.bool)
    visit_mask=torch.zeros(B,T,dtype=torch.bool)
    times=torch.zeros(B,T)
    for i,b in enumerate(batch):
        for t,v in enumerate(b['images']):
            n=v.size(0);images[i,t,:n]=v;image_mask[i,t,:n]=True;visit_mask[i,t]=True;times[i,t]=b['times'][t]
        times[i,len(b['images']):]=times[i,len(b['images'])-1]
    return dict(patient_id=[b['patient_id'] for b in batch],images=images,image_mask=image_mask,visit_mask=visit_mask,times=times,followup_months=torch.stack([b['followup_months'] for b in batch]),event=torch.stack([b['event'] for b in batch]))
