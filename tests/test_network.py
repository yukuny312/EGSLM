import torch
from config import Config
from models.network import EGSLM
from utils.losses import compute_losses

def test_end_to_end_forward_and_backward():
    cfg=Config(pretrained=False,months_per_bin=12)
    model=EGSLM(cfg)
    model.eval()
    batch=dict(images=torch.randn(1,3,1,3,224,224),image_mask=torch.ones(1,3,1,dtype=torch.bool),visit_mask=torch.ones(1,3,dtype=torch.bool),times=torch.tensor([[0.,6.,12.]]),followup_months=torch.tensor([17.]),event=torch.tensor([1]))
    out=model(batch['images'],batch['image_mask'],batch['visit_mask'],batch['times'])
    assert out['hazards'].shape==(1,6)
    assert out['states'].shape==(1,3,4,512)
    assert torch.all(out['survival'][:,1:]<=out['survival'][:,:-1])
    losses=compute_losses(model,out,batch)
    losses['total'].backward()
    assert torch.isfinite(losses['total'])
    assert model.extract.queries.grad is not None
