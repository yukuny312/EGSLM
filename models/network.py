"""EGSLM Supplementary B implementation. Assumptions enumerated in README."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

class ImageEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Identity()

    def freeze(self, fine_tune_last_block=False):
        for p in self.net.parameters(): p.requires_grad_(False)
        if fine_tune_last_block:
            for p in self.net.layer4.parameters(): p.requires_grad_(True)
        # Keep frozen BN running stats unchanged.
        self.net.eval()

    def train(self, mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.net.layer1.parameters()):
            self.net.eval()
            if any(p.requires_grad for p in self.net.layer4.parameters()):
                self.net.layer4.train(mode)
        return self

    def forward(self, images): return self.net(images)

class EvidenceExtractor(nn.Module):
    def __init__(self, d=512, slots=4):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(slots,d) * 0.02)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d,d,bias=False) for _ in range(4))
        self.norm = nn.LayerNorm(d)

    def forward(self, embeddings, image_mask):
        # embeddings [B,N,D]; image_mask [B,N]
        query = self.queries.unsqueeze(0).expand(embeddings.size(0), -1, -1)
        logits = torch.matmul(self.wq(query), self.wk(embeddings).transpose(-1,-2)) / math.sqrt(query.size(-1))
        logits = logits.masked_fill(~image_mask[:,None,:], torch.finfo(logits.dtype).min)
        weights = logits.softmax(-1)
        raw = torch.matmul(weights, self.wv(embeddings))
        evidence = self.norm(query + self.wo(raw))
        return evidence, weights, raw

class TimePropagation(nn.Module):
    def __init__(self,d=512,hidden=512,time_dim=512):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(1,hidden),nn.ReLU(),nn.Linear(hidden,time_dim))
        self.transition = nn.Sequential(nn.Linear(2*d+time_dim,hidden),nn.ReLU(),nn.Linear(hidden,d))
        self.log_lambda = nn.Parameter(torch.tensor(-2.0))  # ASSUMPTION initialization

    def forward(self, previous, queries, gaps):
        t = self.time_mlp(torch.log1p(gaps).view(-1,1)).unsqueeze(1).expand(-1,previous.size(1),-1)
        q = queries[None].expand_as(previous)
        delta = self.transition(torch.cat([previous,q,t],-1))
        alpha = -torch.expm1(-F.softplus(self.log_lambda)*gaps).view(-1,1,1)
        return previous + alpha*delta

class EvidenceGate(nn.Module):
    def __init__(self,d=512,hidden=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2*d,hidden),nn.ReLU(),nn.Linear(hidden,d))
    def forward(self,history,evidence):
        gamma = torch.sigmoid(self.mlp(torch.cat([history,evidence],-1)))
        return (1-gamma)*history + gamma*evidence

def sinusoidal_time(months,dim):
    # months [B,T]; continuous sinusoidal position
    x = months.unsqueeze(-1)
    wavelengths = torch.exp(-math.log(10000)*torch.arange(0,dim,2,device=months.device,dtype=months.dtype)/dim)
    out = torch.zeros(*months.shape,dim,device=months.device,dtype=months.dtype)
    out[...,0::2] = torch.sin(x*wavelengths)
    out[...,1::2] = torch.cos(x*wavelengths)
    return out

class EGSLM(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.cfg = config
        d = config.dim
        self.encoder=ImageEncoder(config.pretrained)
        self.extract=EvidenceExtractor(d,config.slots)
        self.propagate=TimePropagation(d,config.transition_hidden,config.transition_time_dim)
        self.gate=EvidenceGate(d,config.transition_hidden)
        self.temporal=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,config.temporal_heads,512,config.temporal_dropout,activation='relu',batch_first=True),config.temporal_layers,enable_nested_tensor=False)
        self.fusion=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,config.fusion_heads,512,config.fusion_dropout,activation='relu',batch_first=True),config.fusion_layers,enable_nested_tensor=False)
        self.pool_w=nn.Linear(d,d)
        self.pool_v=nn.Linear(d,1,bias=False)
        self.survival_head=nn.Linear(d,config.bins)  # ASSUMPTION: no hidden width specified
        self.identity_head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,config.identity_dim))
        self.encoder.freeze(False)

    def forward(self, images, image_mask, visit_mask, times):
        """images [B,T,N,3,224,224], masks bool; times [B,T] months since first visit."""
        B,T,N,C,H,W=images.shape
        if not visit_mask[:,0].all() or not (image_mask.any(-1) | ~visit_mask).all():
            raise ValueError('Every valid visit must contain >=1 image; first visit required')
        valid=image_mask & visit_mask[:,:,None]
        feats=images.new_zeros(B*T*N,self.cfg.dim)
        flat=images.reshape(B*T*N,C,H,W)
        ids=valid.reshape(-1).nonzero(as_tuple=True)[0]
        if ids.numel():
            feats=feats.index_copy(0,ids,self.encoder(flat.index_select(0,ids)))
        feats=feats.reshape(B,T,N,-1)
        states=[]; attn=[]; raw=[]; propagated=[]
        last=None
        for t in range(T):
            # Fill padded visits with valid dummy image to avoid NaN softmax.
            local_mask=image_mask[:,t].clone()
            local_mask[~visit_mask[:,t],0]=True
            ev,a,r=self.extract(feats[:,t],local_mask)
            if t==0:
                z=ev
            else:
                gap=(times[:,t]-times[:,t-1]).clamp_min(0)
                predicted=self.propagate(last,self.extract.queries,gap)
                z=self.gate(predicted,ev)
                z=torch.where(visit_mask[:,t,None,None],z,last)
                propagated.append(predicted)
            states.append(z);attn.append(a);raw.append(r)
            last=z
        states=torch.stack(states,1) # B,T,K,D
        embeddings=states+sinusoidal_time(times-times[:,0:1],self.cfg.dim)[:,:,None,:]
        trajectories=embeddings.permute(0,2,1,3).reshape(B*self.cfg.slots,T,self.cfg.dim)
        causal=torch.triu(torch.ones(T,T,dtype=torch.bool,device=images.device),diagonal=1)
        encoded=self.temporal(trajectories,mask=causal,src_key_padding_mask=(~visit_mask)[:,None,:].expand(B,self.cfg.slots,T).reshape(B*self.cfg.slots,T))
        encoded=encoded.reshape(B,self.cfg.slots,T,self.cfg.dim)
        last_index=visit_mask.long().sum(1)-1
        landmark=encoded[torch.arange(B,device=images.device),:,last_index,:]
        fused_slots=self.fusion(landmark)
        beta=self.pool_v(torch.tanh(self.pool_w(fused_slots))).softmax(dim=1)
        patient=(beta*fused_slots).sum(1)
        logits=self.survival_head(patient)
        hazards=torch.sigmoid(logits)
        return dict(logits=logits,hazards=hazards,survival=torch.cumprod(1-hazards,dim=-1),states=states,attention=torch.stack(attn,1),raw_evidence=torch.stack(raw,1),propagated=torch.stack(propagated,1) if propagated else None)
