from typing import Dict, Tuple
import numpy as np
import pandas as pd

def demographic_parity(y_pred: np.ndarray, group: np.ndarray) -> Dict[str, float]:
    """Return selection rates by group and their difference/ratio."""
    df = pd.DataFrame({'y_pred': y_pred.astype(int), 'g': group})
    rates = df.groupby('g')['y_pred'].mean()
    overall = df['y_pred'].mean()
    if len(rates) == 2:
        diff = float(abs(rates.iloc[0] - rates.iloc[1]))
        ratio = float(min(rates) / max(rates)) if max(rates) > 0 else 0.0
    else:
        diff, ratio = float(rates.max() - rates.min()), float(rates.min() / rates.max()) if rates.max() > 0 else 0.0
    out = {f"rate_{k}": float(v) for k, v in rates.to_dict().items()}
    out.update({"rate_overall": float(overall), "dp_diff": diff, "dp_ratio": ratio})
    return out

def confusion_by_group(y_true: np.ndarray, y_pred: np.ndarray, group: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({'y_true': y_true.astype(int), 'y_pred': y_pred.astype(int), 'g': group})
    out = []
    for g, sub in df.groupby('g'):
        tp = int(((sub.y_true == 1) & (sub.y_pred == 1)).sum())
        tn = int(((sub.y_true == 0) & (sub.y_pred == 0)).sum())
        fp = int(((sub.y_true == 0) & (sub.y_pred == 1)).sum())
        fn = int(((sub.y_true == 1) & (sub.y_pred == 0)).sum())
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        out.append({'group': g, 'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn, 'TPR': tpr, 'FPR': fpr})
    return pd.DataFrame(out)

def equalized_odds_gap(y_true: np.ndarray, y_pred: np.ndarray, group: np.ndarray) -> Dict[str, float]:
    tbl = confusion_by_group(y_true, y_pred, group)
    if len(tbl) < 2:
        return {"eodds_tpr_gap": 0.0, "eodds_fpr_gap": 0.0}
    tpr_gap = float(abs(tbl.loc[0,'TPR'] - tbl.loc[1,'TPR']))
    fpr_gap = float(abs(tbl.loc[0,'FPR'] - tbl.loc[1,'FPR']))
    return {"eodds_tpr_gap": tpr_gap, "eodds_fpr_gap": fpr_gap}
