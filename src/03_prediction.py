"""Predictive modelling: who benefits from the video, and who remains at risk afterwards.
Baseline-only predictors; repeated stratified 5-fold CV; LR, RF, GBM; AUC, Brier; permutation importance."""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from sklearn.inspection import permutation_importance
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

r = pd.read_pickle('results/res.pkl'); d = pd.read_pickle('results/d.pkl')
X0, X1, df = r['X0'], r['X1'], r['df']
def k(s): return s.astype(str).str.split(' — ').str[0].str.strip().str.lower()
F = pd.DataFrame(index=d.index)
F['female'] = df.female; F['heard'] = df.heard
F['age_26_45'] = (df.age_grp == '26–45').astype(int); F['age_over45'] = (df.age_grp == '>45').astype(int)
F['src_social'] = (df.source == 'Social media').astype(int); F['src_hcp'] = (df.source == 'Health professional').astype(int)
for c in X0.columns: F['base_' + c] = X0[c]
F['base_sm_score'] = d.pre_sm.astype(int)
F['base_ae_count'] = r['ae'][0]
names = {'female': 'Female', 'heard': 'Heard of Mounjaro', 'age_26_45': 'Age 26-45', 'age_over45': 'Age >45',
         'src_social': 'Source: social media', 'src_hcp': 'Source: health professional',
         'base_C1': 'Baseline C1 adverse effects', 'base_C2': 'Baseline C2 physician', 'base_C3': 'Baseline C3 age',
         'base_C4': 'Baseline C4 adjunct role', 'base_C5': 'Baseline C5 ads', 'base_C6': 'Baseline C6 indications',
         'base_C7': 'Baseline C7 social media', 'base_C8': 'Baseline C8 first line',
         'base_sm_score': 'Baseline social-media trust (1-5)', 'base_ae_count': 'Baseline no. adverse effects named'}
W = r['W']; post = (X1 * W).sum(1) * 100
targets = {
    'Responder (ΔRW-MLI > 0)': ((r['T1'] - r['T0']) > 0).astype(int),
    'Residual risk (post RW-MLI < 80)': (post < 80).astype(int),
}
models = {
    'Logistic (L2)': make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
    'Random forest': RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=1),
    'Gradient boosting': GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=.8, random_state=1),
    'Baseline only (base score)': None,
}
out = {}; rocs = {}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=2026)
for tname, y in targets.items():
    out[tname] = {'prevalence': float(y.mean()), 'n_pos': int(y.sum())}
    for mname, m in models.items():
        aucs, briers = [], []
        oof_all = np.zeros(len(y)); reps = 0
        Xm = F.values if m is not None else r['T0'].values.reshape(-1, 1)
        mm = m if m is not None else make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        for rep in range(20):
            skf = StratifiedKFold(5, shuffle=True, random_state=rep)
            p = cross_val_predict(mm, Xm, y, cv=skf, method='predict_proba')[:, 1]
            aucs.append(roc_auc_score(y, p)); briers.append(brier_score_loss(y, p)); oof_all += p; reps += 1
        oof = oof_all / reps
        out[tname][mname] = dict(auc=float(np.mean(aucs)), auc_lo=float(np.percentile(aucs, 2.5)), auc_hi=float(np.percentile(aucs, 97.5)),
                                 brier=float(np.mean(briers)), brier_null=float(y.mean() * (1 - y.mean())))
        rocs[(tname, mname)] = roc_curve(y, oof)
    # importance from best tree model fitted on all data
    rf = models['Random forest'].fit(F.values, y)
    pi = permutation_importance(rf, F.values, y, scoring='roc_auc', n_repeats=50, random_state=0)
    imp = pd.Series(pi.importances_mean, index=[names[c] for c in F.columns]).sort_values(ascending=False)
    out[tname]['importance'] = imp.round(4).head(8).to_dict()
    lr = models['Logistic (L2)'].fit(F.values, y)
    coefs = pd.Series(lr[-1].coef_[0], index=[names[c] for c in F.columns])
    out[tname]['lr_or_per_sd'] = np.exp(coefs).round(2).sort_values().to_dict()
print(json.dumps(out, indent=1, ensure_ascii=False))
json.dump(out, open('results/pred.json', 'w'), indent=1, ensure_ascii=False)

# Figure: ROC curves + importance
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(2, 2, figsize=(9, 7))
cols = {'Logistic (L2)': '#1f5f8b', 'Random forest': '#e08a2e', 'Gradient boosting': '#7aa974', 'Baseline only (base score)': '#888'}
for i, tname in enumerate(targets):
    ax = axs[i, 0]
    for mname in models:
        fpr, tpr, _ = rocs[(tname, mname)]
        ax.plot(fpr, tpr, color=cols[mname], lw=1.4, label=f"{mname} (AUC {out[tname][mname]['auc']:.2f})")
    ax.plot([0, 1], [0, 1], ':', color='k', lw=.7); ax.set_title(tname, fontsize=9)
    ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate'); ax.legend(frameon=False, fontsize=7, loc='lower right')
    imp = pd.Series(out[tname]['importance']).iloc[::-1]
    axs[i, 1].barh(imp.index, imp.values, color='#1f5f8b'); axs[i, 1].set_xlabel('Permutation importance (ΔAUC)')
    axs[i, 1].tick_params(axis='y', labelsize=7.5)
fig.tight_layout(); fig.savefig('figures/fig6_prediction.png', dpi=200)
