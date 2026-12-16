import torch
import torch.nn.functional as F

def survival_nll(logits,followup_months,event,bin_width_months=1):
    """Events in (b[j-1],b[j]]; censoring counts completed intervals only."""
    B,J=logits.shape
    t=followup_months.clamp_min(0)
    event=event.bool()
    event_index=(torch.ceil(t/bin_width_months).long()-1).clamp(0,J-1)
    completed=torch.floor(t/bin_width_months).long().clamp(0,J)
    idx=torch.arange(J,device=logits.device)[None]
    before=idx<event_index[:,None]
    event_at=idx==event_index[:,None]
    cens_before=idx<completed[:,None]
    # Event > horizon contributes only observed event-free interval likelihood
    in_horizon=event & (t<=J*bin_width_months)
    selected_survive=torch.where(in_horizon[:,None],before,cens_before)
    selected_event=in_horizon[:,None]&event_at
    per=-(F.logsigmoid(-logits)*selected_survive + F.logsigmoid(logits)*selected_event).sum(1)
    return per.mean()

def identity_loss(projected,visit_mask,temperature=.1):
    # [B,T,K,C]; previous slot is anchor, next same slot is positive
    B,T,K,C=projected.shape
    if T<2: return projected.sum()*0
    normalized=F.normalize(projected,dim=-1,eps=1e-8)
    sim=torch.einsum('btic,btjc->btij',normalized[:,:-1],normalized[:,1:])/temperature
    valid=(visit_mask[:,:-1]&visit_mask[:,1:]).reshape(-1)
    if not valid.any():return sim.sum()*0
    scores=sim.reshape(-1,K,K)[valid]
    labels=torch.arange(K,device=scores.device).expand(scores.size(0),K).reshape(-1)
    return F.cross_entropy(scores.reshape(-1,K),labels)

def diversity_loss(attention,image_mask,visit_mask,margin=.3):
    B,T,K,N=attention.shape
    if K<2:return attention.sum()*0
    norm=F.normalize(attention,dim=-1,eps=1e-8)
    sim=norm@norm.transpose(-1,-2)
    tri=torch.triu_indices(K,K,offset=1,device=attention.device)
    terms=F.relu(sim[:,:,tri[0],tri[1]]-margin)
    valid=visit_mask&(image_mask.sum(-1)>=2)
    return terms[valid].mean() if valid.any() else terms.sum()*0

def transition_loss(propagated,states,visit_mask):
    if propagated is None:return states.sum()*0
    valid=visit_mask[:,1:]&visit_mask[:,:-1]
    err=F.smooth_l1_loss(propagated,states[:,1:].detach(),reduction='none',beta=1).mean(-1)
    return err[valid].mean() if valid.any() else err.sum()*0

def compute_losses(model,outputs,batch):
    cfg=model.cfg
    surv=survival_nll(outputs['logits'],batch['followup_months'],batch['event'],cfg.months_per_bin)
    ident=identity_loss(model.identity_head(outputs['states']),batch['visit_mask'],cfg.identity_temp)
    div=diversity_loss(outputs['attention'],batch['image_mask'],batch['visit_mask'],cfg.diversity_margin)
    trans=transition_loss(outputs['propagated'],outputs['states'],batch['visit_mask'])
    return dict(total=surv+cfg.lambda_id*ident+cfg.lambda_div*div+cfg.lambda_trans*trans,survival=surv,identity=ident,diversity=div,transition=trans)
