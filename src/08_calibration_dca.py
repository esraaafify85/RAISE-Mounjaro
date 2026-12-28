"""Calibration + decision-curve analysis for the residual-risk triage model (out-of-fold)."""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
import statsmodels.api as sm
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r = pd.read_pickle('results/res.pkl'); X0, X1, W = r['X0'], r['X1'], r['W']
y = ((X1 * W).sum(1) * 100 < 80).astype(int).values
base = r['T0'].values.reshape(-1, 1)
models = {'Baseline RW-MLI (logistic)': (make_pipeline(StandardScaler(), LogisticRegression()), base),
          'Random forest (16 features)': (RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=1), None)}
d = pd.read_pickle('results/d.pkl'); df = r['df']
F = pd.concat([X0.add_prefix('b_'), pd.DataFrame({'fem': df.female, 'heard': df.heard, 'a2': (df.age_grp == '26–45').astype(int),
     'a3': (df.age_grp == '>45').astype(int), 'ss': (df.source == 'Social media').astype(int), 'sh': (df.source == 'Health professional').astype(int),
     'smt': d.pre_sm.astype(int), 'ae': r['ae'][0]})], axis=1).values
out = {}; P = {}
for nm, (m, X) in models.items():
    X = F if X is None else X
    ps = np.mean([cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=k), method='predict_proba')[:, 1] for k in range(20)], axis=0)
    P[nm] = ps
    lp = np.log(np.clip(ps, 1e-4, 1 - 1e-4) / (1 - np.clip(ps, 1e-4, 1 - 1e-4)))
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    citl = sm.GLM(y, np.ones_like(lp), offset=lp, family=sm.families.Binomial()).fit().params[0]
    out[nm] = dict(auc=roc_auc_score(y, ps), brier=brier_score_loss(y, ps), slope=float(slope), citl=float(citl), mean_pred=float(ps.mean()), obs=float(y.mean()))
# decision curve
th = np.linspace(0.05, 0.6, 56); N = len(y)
def nb(p, t): tp = ((p >= t) & (y == 1)).sum(); fp = ((p >= t) & (y == 0)).sum(); return tp / N - fp / N * t / (1 - t)
dca = {nm: [nb(p, t) for t in th] for nm, p in P.items()}
dca['Treat all'] = [y.mean() - (1 - y.mean()) * t / (1 - t) for t in th]
for nm in P: out[nm]['nb_at_0.20'] = float(nb(P[nm], 0.20)); out[nm]['nb_at_0.30'] = float(nb(P[nm], 0.30))
out['treat_all_0.20'] = float(dca['Treat all'][list(np.round(th, 2)).index(0.2)])
print(json.dumps(out, indent=1))
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8)); cols = ['#1f5f8b', '#e08a2e']
for c, (nm, p) in zip(cols, P.items()):
    q = pd.qcut(p, 5, duplicates='drop'); g = pd.DataFrame({'p': p, 'y': y, 'q': q}).groupby('q')
    axs[0].plot(g.p.mean(), g.y.mean(), 'o-', color=c, label=f"{nm} (slope {out[nm]['slope']:.2f})")
axs[0].plot([0, 1], [0, 1], ':', color='k', lw=.8); axs[0].set_xlim(0, .8); axs[0].set_ylim(0, .8)
axs[0].set_xlabel('Predicted probability'); axs[0].set_ylabel('Observed proportion'); axs[0].legend(frameon=False, fontsize=7); axs[0].set_title('(a) Calibration (quintiles, out-of-fold)', fontsize=9)
for c, nm in zip(cols + ['#888'], list(P) + ['Treat all']):
    axs[1].plot(th, dca[nm], color=c, lw=1.4, ls='--' if nm == 'Treat all' else '-', label=nm)
axs[1].axhline(0, color='k', lw=.8, label='Treat none'); axs[1].set_ylim(-0.05, 0.25)
axs[1].set_xlabel('Threshold probability for referral'); axs[1].set_ylabel('Net benefit'); axs[1].legend(frameon=False, fontsize=7); axs[1].set_title('(b) Decision-curve analysis', fontsize=9)
fig.tight_layout(); fig.savefig('figures/fig13_calib_dca.png', dpi=200)
json.dump(out, open('results/calib.json', 'w'), indent=1)
