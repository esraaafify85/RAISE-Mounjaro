"""XAI: SHAP global (both targets), local waterfall, SHAP-vs-permutation agreement, dependence."""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
import shap, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
r = pd.read_pickle('results/res.pkl'); d = pd.read_pickle('results/d.pkl')
X0, X1, W, df = r['X0'], r['X1'], r['W'], r['df']
F = pd.DataFrame({'Female': df.female, 'Heard of Mounjaro': df.heard, 'Age 26–45': (df.age_grp == '26–45').astype(int),
                  'Age >45': (df.age_grp == '>45').astype(int), 'Source: social media': (df.source == 'Social media').astype(int),
                  'Source: health prof.': (df.source == 'Health professional').astype(int)})
lab = {'C1': 'Base C1 adverse effects', 'C2': 'Base C2 physician', 'C3': 'Base C3 age', 'C4': 'Base C4 adjunct',
       'C5': 'Base C5 ads', 'C6': 'Base C6 indications', 'C7': 'Base C7 social media', 'C8': 'Base C8 first line'}
for c in X0.columns: F[lab[c]] = X0[c]
F['Base social-media trust'] = d.pre_sm.astype(int); F['Base no. AEs named'] = r['ae'][0]
targets = {'Responder': ((r['T1'] - r['T0']) > 0).astype(int), 'Residual risk': ((X1 * W).sum(1) * 100 < 80).astype(int)}
out = {}; SV = {}
for t, y in targets.items():
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=1).fit(F, y)
    ex = shap.TreeExplainer(rf); sv = ex.shap_values(F); sv1 = sv[1] if isinstance(sv, list) else sv[:, :, 1]
    base = ex.expected_value[1] if np.ndim(ex.expected_value) else ex.expected_value
    mshap = pd.Series(np.abs(sv1).mean(0), index=F.columns)
    pi = permutation_importance(rf, F, y, scoring='roc_auc', n_repeats=50, random_state=0)
    perm = pd.Series(pi.importances_mean, index=F.columns)
    rho = stats.spearmanr(mshap, perm)
    top5s, top5p = set(mshap.nlargest(5).index), set(perm.nlargest(5).index)
    # additivity check
    pred = rf.predict_proba(F)[:, 1]; err = np.abs(base + sv1.sum(1) - pred).max()
    out[t] = dict(top=mshap.sort_values(ascending=False).round(4).head(6).to_dict(), rho=rho.correlation, rho_p=rho.pvalue,
                  overlap=len(top5s & top5p), base=float(base), additivity_err=float(err))
    SV[t] = (sv1, base, rf, pred)
print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
# local explanation: participant with highest predicted residual risk
sv1, base, rf, pred = SV['Residual risk']; i = int(np.argmax(pred))
contrib = pd.Series(sv1[i], index=F.columns); vals = F.iloc[i]
top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:8]
out['local'] = dict(idx=i, pred=float(pred[i]), base=float(base), top={k: [float(v), float(vals[k])] for k, v in top.items()},
                    observed=int(targets['Residual risk'].iloc[i]))
print(out['local'])
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
for ax, t in zip(axs[:2], targets):
    m = pd.Series(np.abs(SV[t][0]).mean(0), index=F.columns).sort_values().tail(8)
    ax.barh(m.index, m.values, color='#1f5f8b'); ax.set_xlabel('Mean |SHAP value|'); ax.set_title(f'(a) Global: {t.lower()}' if t == 'Responder' else f'(b) Global: {t.lower()}', fontsize=9)
    ax.tick_params(axis='y', labelsize=7.5)
ax = axs[2]; cum = base; ys = np.arange(len(top))[::-1]
for y_, (k, v) in zip(ys, top.items()):
    ax.barh(y_, v, left=cum, color='#c0504d' if v > 0 else '#1f5f8b'); cum += v
ax.set_yticks(ys, [f"{k} = {int(vals[k]) if float(vals[k]).is_integer() else vals[k]}" for k in top.index], fontsize=7.5)
ax.axvline(base, color='k', ls=':', lw=.8); ax.axvline(pred[i], color='k', lw=.8)
ax.set_xlim(0.18, max(0.78, pred[i]+0.05)); ax.set_xlabel('Predicted probability of residual risk'); ax.set_title(f'(c) Local: highest-risk participant (p={pred[i]:.2f})', fontsize=9)
fig.tight_layout(); fig.savefig('figures/fig12_xai.png', dpi=200)
json.dump(out, open('results/xai.json', 'w'), indent=1, ensure_ascii=False, default=float)
