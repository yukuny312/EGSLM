# EGSLM: Evidence-Gated Slot Learning for Longitudinal Medical Imaging Prognosis

## Run
```bash
pip install -r requirements.txt
python train.py --csv /path/to/eligible_landmark_data.csv --visits 3 --output runs/adni_3
python test.py --csv /path/to/test_patients.csv --checkpoint runs/adni_3/fold0_best.pt --visits 3
pytest -q
```
