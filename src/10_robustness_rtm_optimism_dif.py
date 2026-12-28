"""Step 10 - Reviewer-requested analyses (Table on regression to the mean; Section 4.x): regression to the mean, optimism-corrected AUC, residual-risk cut-off sensitivity, item DIF."""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
exec(open('src/03_prediction.py').read().split("targets = {")[0])   # builds F, W, post, r, df (shared feature set)
out = {}
pre = (X0 * W).sum(1) * 100; S1 = post; D = S1 - pre
# 1. regression to the mean (Barnett et al. 2005)
rho = float(np.corrcoef(pre, S1)[0, 1]); mu, sd = pre.mean(), pre.std(ddof=1)
def rtm(mask):
    c = pre[mask].mean(); z = (c - mu) / sd
    return float((1 - rho) * (mu - c))   # expected RTM shift for subgroup with mean c
low = pre < pre.median(); high = ~low
out['rtm'] = dict(rho=rho, mean_pre=float(mu), sd_pre=float(sd),
    overall_change=float(D.mean()), overall_expected_rtm=0.0,
    low_n=int(low.sum()), low_pre=float(pre[low].mean()), low_change=float(D[low].mean()), low_rtm=rtm(low),
    high_n=int(high.sum()), high_pre=float(pre[high].mean()), high_change=float(D[high].mean()), high_rtm=rtm(high))
out['rtm']['low_excess'] = out['rtm']['low_change'] - out['rtm']['low_rtm']
out['rtm']['high_excess'] = out['rtm']['high_change'] - out['rtm']['high_rtm']
# ANCOVA-style regression of post on pre: intercept test at mean baseline
import statsmodels.api as sm
Xc = sm.add_constant(pre - mu); m = sm.OLS(S1, Xc).fit(cov_type='HC3')
out['ancova'] = dict(adj_post_at_mean=float(m.params.iloc[0]), adj_change=float(m.params.iloc[0] - mu),
                     ci=[float(m.conf_int().iloc[0, 0] - mu), float(m.conf_int().iloc[0, 1] - mu)], slope=float(m.params.iloc[1]))
# 2. optimism-corrected AUC (Harrell bootstrap, B=200)
rng = np.random.default_rng(2026)
def fitpred(model, Xtr, ytr, Xte):
    return model.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
y = (S1 < 80).astype(int).values
mods = {'Baseline score only': (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), pre.values.reshape(-1, 1)),
        'Random forest (16 features)': (lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=1), F.values)}
out['optimism'] = {}
for nm, (mk, X) in mods.items():
    app = roc_auc_score(y, fitpred(mk(), X, y, X)); opt = []
    for b in range(200):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        mb = mk(); pb = fitpred(mb, X[i], y[i], X[i]); po = mb.predict_proba(X)[:, 1]
        opt.append(roc_auc_score(y[i], pb) - roc_auc_score(y, po))
    out['optimism'][nm] = dict(apparent=float(app), optimism=float(np.mean(opt)), corrected=float(app - np.mean(opt)))
# 3. cut-off sensitivity
out['cutoff'] = {}
for c in [70, 75, 80, 85]:
    yc = (S1 < c).astype(int).values; res = dict(prevalence=float(yc.mean()))
    for nm, (mk, X) in mods.items():
        a = []
        for rep in range(10):
            p = cross_val_predict(mk(), X, yc, cv=StratifiedKFold(5, shuffle=True, random_state=rep), method='predict_proba')[:, 1]
            a.append(roc_auc_score(yc, p))
        res[nm] = float(np.mean(a))
    out['cutoff'][str(c)] = res
# 4. Mantel-Haenszel DIF at baseline, stratified by rest score
dif = {}
for g, grp in [('gender', df.female.values), ('source_hcp', (df.source == 'Health professional').astype(int).values)]:
    rows = []
    for c in X0.columns:
        rest = X0.drop(columns=c).sum(1).values; strata = pd.cut(rest, [-1, 4, 5, 6, 7], labels=False)
        tabs = []
        for s in np.unique(strata):
            mk_ = strata == s; t = np.array([[((grp == 1) & (X0[c].values == 1) & mk_).sum(), ((grp == 1) & (X0[c].values == 0) & mk_).sum()],
                                             [((grp == 0) & (X0[c].values == 1) & mk_).sum(), ((grp == 0) & (X0[c].values == 0) & mk_).sum()]]) + 0.5
            tabs.append(t)
        st = StratifiedTable(tabs); rows.append((c, float(st.oddsratio_pooled), float(st.test_null_odds().pvalue)))
    padj = multipletests([x[2] for x in rows], method='holm')[1]
    dif[g] = {c: dict(or_mh=o, p=p, p_holm=float(q)) for (c, o, p), q in zip(rows, padj)}
out['dif'] = dif
json.dump(out, open('results/robustness_rtm_optimism_dif.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
