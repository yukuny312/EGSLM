# EGSLM: manuscript-based PyTorch reproduction (NOT verified exact author code)

Sources: `Evidence Gated Slot Learning for Longitudinal Medical Imaging Prognosis` (user-provided manuscript) and Supplementary A–D.

## Implemented from Supplementary B
- Shared ImageNet pretrained ResNet18 final global 512-d feature, frozen 10 epochs then `layer4` fine-tuned.
- Four persistent query slots; single-head scaled-dot-product cross-attention across *images*, output projection, query residual, LayerNorm.
- Time gap (in months): `MLP_delta(log1p(gap))`; slot-specific transition `MLP_G([prev, query, time])`, `alpha=1-exp(-softplus(lambda_raw)*gap)`; historical state contains no current evidence.
- Elementwise sigmoid gate `MLP_gamma([history,current])` and gated slot update.
- Absolute sinusoidal observation-time encoding; shared one-layer causal temporal transformer independently per slot; two-layer cross-slot transformer, additive attention pooling; discrete hazard/survival head.
- Event/censoring negative log likelihood, cosine contrastive identity loss, attention-overlap margin loss and detached SmoothL1 transition loss with published weights.
- Participant-disjoint five-fold CV scaffolding; checkpoint by validation survival NLL; downstream and layer4 learning rates, schedule, early stopping.

## NOT resolved by the manuscripts (must confirm for exact numerical replication)
1. **Discrete survival interval definition**: text specifies a 6-year horizon but not the number or boundaries of intervals B. Current default uses **72 monthly bins**; this is an explicit assumption, NOT a documented fact.
2. **MLP design** for time embedding, transition, gating, identity hidden width and survival head depth, and learned lambda initialization are unspecified. Current choices are reference implementations only.
3. **Spatial MRI normalization**, slice-selection algorithm / slice counts, AREDS field-of-view crop, image QC, and particular train augmentations are not operationally specified. Dataset reader expects *already preprocessed* 224x224-compatible image files. Source MRI might be 3D and should NOT be treated as a single unprocessed RGB image.
4. Exact patient/visit eligibility and landmark reconstruction require original registry and labels. CSV MUST contain correct landmark-relative follow-up/event for each included visit history. Provided CSV has example schema only.
5. Exact random seeds, inner validation selection, scheduler patience, optimizer weight decay (not specified), LR scheduler minimum LR, and preprocessing channel normalization values are unspecified. ImageNet normalization is assumed.
6. Cross-validation stratification must be applied AFTER generating each landmark-specific eligible cohort. This script expects CSV already filtered to eligible n-visit patients and stratifies with the last available record. If data contains extra future visits, rebuild cohort first.
7. Full LTSA/MIL-LTSA comparative baselines, IPCW time-dependent metrics/ICI and 1000-resample paired bootstrap are NOT implemented here, so it is **not** a full reproduction of reported numerical tables.
8. External OASIS-3 testing requires training a **separate locked ADNI full-development model**, not a single 5-fold model; full-cohort fit driver is NOT implemented.
9. `torchvision` ResNet18 BatchNorm behavior after layer4 unfreezing is an engineering assumption; original manuscript does not state it.

Do not claim paper-level numerical reproduction before resolving the above and rerunning authorized ADNI/OASIS-3/AREDS data.

## CSV
One row per image: `patient_id,visit_time_months,image_path,followup_months,event`. `followup_months` and `event` describe outcomes **after the final input visit**, *not* after individual image rows. Dataset selects the first 3 or 4 visits. `visit_time_months` uses months from a common patient-relative baseline; replicate rows per image.

## Run
```bash
pip install -r requirements.txt
python train.py --csv /path/to/eligible_landmark_data.csv --visits 3 --output runs/adni_3
python test.py --csv /path/to/test_patients.csv --checkpoint runs/adni_3/fold0_best.pt --visits 3
pytest -q
```

## Reproduction scope
Core mathematical implementation is manuscript-grounded. Project is a documented **partial reproduction** and does not invent unavailable original source code, official preprocessing, or outcomes.
