"""Harm-weighted residual burden R_j = 100 w_j (1 - pi_j) before and after the video (Eq. 14, Table 13)."""
import json, numpy as np, pandas as pd
r = pd.read_pickle('results/res.pkl')
crit = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8']
W = r['W']; w = np.array([W[c] for c in crit]) if isinstance(W, dict) else np.asarray(W, float)
X0, X1 = np.asarray(r['X0'], float), np.asarray(r['X1'], float)
p0, p1 = X0.mean(0), X1.mean(0)
R0, R1 = 100 * w * (1 - p0), 100 * w * (1 - p1)
tab = pd.DataFrame({'w': w.round(3), 'unsafe_after_%': ((1 - p1) * 100).round(1), 'R_pre': R0.round(2), 'R_post': R1.round(2),
                    'reduction_%': ((1 - R1 / R0) * 100).round(1), 'share_post_%': (R1 / R1.sum() * 100).round(1)}, index=crit)
tab['rank_AHP'] = tab['R_post'].rank(ascending=False, method='first').astype(int)
tab['rank_unweighted'] = tab['unsafe_after_%'].rank(ascending=False, method='first').astype(int)
tab = tab.sort_values('R_post', ascending=False)
print(tab.to_string())
print(f"Total burden: {R0.sum():.2f} -> {R1.sum():.2f} ({(1 - R1.sum() / R0.sum()) * 100:.1f}% reduction); "
      f"check 100 - mean RW-MLI: {100 - (100 * X0 @ w).mean():.2f} -> {100 - (100 * X1 @ w).mean():.2f}")
tab.to_csv('results/residual_burden.csv')
json.dump({'total_pre': float(R0.sum()), 'total_post': float(R1.sum())}, open('results/residual_burden.json', 'w'))
