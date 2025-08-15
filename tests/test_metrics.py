import numpy as np
from src.utils import demographic_parity, equalized_odds_gap

def test_dp_shape():
    y = np.array([0,1,1,0,1,0])
    g = np.array(['A','A','A','B','B','B'])
    out = demographic_parity(y, g)
    assert 'dp_diff' in out and 'dp_ratio' in out

def test_eo_shape():
    y = np.array([0,1,1,0,1,0])
    yhat = np.array([0,1,0,0,1,1])
    g = np.array(['A','A','A','B','B','B'])
    out = equalized_odds_gap(y, yhat, g)
    assert 'eodds_tpr_gap' in out and 'eodds_fpr_gap' in out
