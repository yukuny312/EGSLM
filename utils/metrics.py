import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

def known_horizon_metrics(event_time_months,event,predicted_risk,horizon=24,threshold=None):
    """Supportive binary metrics; excludes censored-before-horizon; NOT IPCW metrics."""
    t=np.asarray(event_time_months);e=np.asarray(event).astype(bool);r=np.asarray(predicted_risk)
    known=(e&(t<=horizon))|(t>=horizon)
    y=(e&(t<=horizon))[known].astype(int); p=r[known]
    if len(set(y))<2:return {'auc_pr':float('nan'),'auroc_known':float('nan'),'balanced_accuracy':float('nan')}
    return dict(auc_pr=float(average_precision_score(y,p)),auroc_known=float(roc_auc_score(y,p)),balanced_accuracy=(float(balanced_accuracy_score(y,p>=threshold)) if threshold is not None else float('nan')))
