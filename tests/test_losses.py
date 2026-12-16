import torch
from utils.losses import survival_nll, identity_loss, diversity_loss, transition_loss

def test_survival_event_and_censored():
    logits=torch.zeros(2,3,requires_grad=True)
    # event in interval 2 => 2*log2; censor at 2.3 => 2*log2
    val=survival_nll(logits,torch.tensor([2.,2.3]),torch.tensor([1,0]))
    assert torch.allclose(val,torch.log(torch.tensor(4.)),atol=1e-6)
    val.backward(); assert torch.isfinite(logits.grad).all()

def test_aux_losses_finite():
    states=torch.randn(2,3,4,512,requires_grad=True)
    valid=torch.ones(2,3,dtype=torch.bool)
    attn=torch.softmax(torch.randn(2,3,4,2),-1)
    ident=identity_loss(states,valid)
    div=diversity_loss(attn,torch.ones(2,3,2,dtype=torch.bool),valid)
    trans=transition_loss(states[:,:-1],states,valid)
    assert all(torch.isfinite(t) for t in [ident,div,trans])
