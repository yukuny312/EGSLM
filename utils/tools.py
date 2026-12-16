import random
import numpy as np
import torch

def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def to_device(batch,device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
