from dataclasses import dataclass

@dataclass
class Config:
    seed: int = 42  # Not specified in manuscript
    image_size: int = 224
    dim: int = 512
    slots: int = 4
    identity_dim: int = 128
    identity_temp: float = 0.10
    diversity_margin: float = 0.30
    lambda_id: float = 0.10
    lambda_div: float = 0.01
    lambda_trans: float = 0.05
    temporal_heads: int = 4
    temporal_layers: int = 1
    temporal_dropout: float = 0.25
    fusion_heads: int = 4
    fusion_layers: int = 2
    fusion_dropout: float = 0.15
    months_per_bin: int = 1  # ASSUMPTION: interval count/width not specified in Supplementary
    horizon_months: int = 72
    batch_size: int = 16
    epochs: int = 80
    freeze_epochs: int = 10
    lr_downstream: float = 1e-4
    lr_encoder: float = 1e-5
    early_patience: int = 10
    lr_factor: float = 0.5
    num_workers: int = 0
    pretrained: bool = True
    transition_hidden: int = 512  # ASSUMPTION: widths not specified
    transition_time_dim: int = 512  # ASSUMPTION
    train_val_fraction: float = 0.2  # ASSUMPTION

    @property
    def bins(self):
        if self.horizon_months % self.months_per_bin:
            raise ValueError('Horizon must be divisible by interval width')
        return self.horizon_months // self.months_per_bin
