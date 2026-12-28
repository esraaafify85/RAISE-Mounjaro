import pandas as pd, numpy as np, json
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar, SquareTable
import statsmodels.formula.api as smf
rng = np.random.default_rng(2026)
d = pd.read_pickle('results/d.pkl')
N = len(d)
def k(s): return s.astype(str).str.split(' — ').str[0].str.strip().str.lower()

# ---------- safe-response binary coding (1 = safe/correct) ----------
def nodr(s): return (k(s) == 'no').astype(int)
def role(s): return (k(s).str.startswith('only a supportive')).astype(int)
def sm(s): return (s.astype(int) <= 2).astype(int)
def ind(s): return (k(s) == 'both').astype(int)
def age(s): return (k(s) == 'no').astype(int)
def se(s): return (k(s) == 'yes').astype(int)
def ad(s): return (k(s) == 'no').astype(int)
def first(s): return (k(s).str.startswith('diet')).astype(int)
items = [  # code, label, pre, post, coder, multinomial-cat-function
 ('C1', 'Adverse-effect awareness', 'pre_se', 'post_se', se),
 ('C2', 'Physician consultation before use', 'pre_nodr', 'post_nodr', nodr),
 ('C3', 'Age-restricted use', 'pre_age', 'post_age', age),
 ('C4', 'Supportive (adjunct) role', 'pre_role', 'post_role', role),
 ('C5', 'Rejection of rapid-weight-loss ads', 'pre_ad', 'post_ad', ad),
 ('C6', 'Approved indications (T2D + obesity)', 'pre_ind', 'post_ind', ind),
 ('C7', 'Scepticism of social-media information', 'pre_sm', 'post_sm', sm),
 ('C8', 'Lifestyle as first-line step', 'pre_first', 'post_first', first),
]
X0 = pd.DataFrame({c: f(d[a]) for c, l, a, b, f in items})
X1 = pd.DataFrame({c: f(d[b]) for c, l, a, b, f in items})

def norm_cat(s):
    v = k(s)
    return v.replace({'morbid obesity only': 'obesity only'})
rows = []
for c, l, a, b, f in items:
    x0, x1 = X0[c], X1[c]
    b_ = int(((x0 == 1) & (x1 == 0)).sum()); c_ = int(((x0 == 0) & (x1 == 1)).sum())
    m = mcnemar([[0, b_], [c_, 0]], exact=(b_ + c_) < 25)
    # Stuart-Maxwell on full categories (or Wilcoxon for ordinal)
    if c == 'C7':
        w = stats.wilcoxon(d[a].astype(int), d[b].astype(int), zero_method='wilcox')
        full = f'Wilcoxon p={w.pvalue:.3g}'
        diff = d[b].astype(int) - d[a].astype(int)
        nz = diff[diff != 0]; rr = stats.rankdata(abs(nz))
        rbc = (rr[nz > 0].sum() - rr[nz < 0].sum()) / rr.sum()
        full_p = w.pvalue
    elif c == 'C1':
        full_p = m.pvalue; full = 'binary'
    else:
        p0, p1 = norm_cat(d[a]), norm_cat(d[b])
        cats = sorted(set(p0) | set(p1))
        tab = pd.crosstab(pd.Categorical(p0, cats), pd.Categorical(p1, cats), dropna=False)
        keep = [i for i in range(len(cats)) if tab.iloc[i, :].sum() + tab.iloc[:, i].sum() > 0]
        st = SquareTable(tab.values, shift_zeros=False).homogeneity()
        full_p = st.pvalue; full = f'SM chi2={st.statistic:.2f} df={st.df}'
    # effect: odds ratio of discordant pairs with Haldane, Cohen's g
    OR = (c_ + .5) / (b_ + .5); g = c_ / (b_ + c_) - .5 if b_ + c_ else 0
    lo, hi = np.exp(np.log(OR) + np.array([-1.96, 1.96]) * np.sqrt(1 / (c_ + .5) + 1 / (b_ + .5)))
    rows.append(dict(code=c, label=l, pre=x0.mean() * 100, post=x1.mean() * 100,
                     diff=(x1.mean() - x0.mean()) * 100, improved=c_, worsened=b_,
                     mcnemar_p=m.pvalue, OR=OR, OR_lo=lo, OR_hi=hi, g=g, full=full, full_p=full_p))
R = pd.DataFrame(rows)
# Holm correction
from statsmodels.stats.multitest import multipletests
R['mcnemar_p_holm'] = multipletests(R.mcnemar_p, method='holm')[1]
# baseline ceiling: max possible gain
R['headroom'] = 100 - R.pre
R['norm_gain'] = R['diff'] / R.headroom * 100  # Hake-type normalised gain
print(R.round(4).to_string())

# ---------- AHP ----------
# A-priori judgments (Saaty 1-9) based on potential for direct patient harm; to be replaced by panel.
crit = [r[0] for r in items]
# scale anchors per criterion (harm tier): C2 consult=9, C1 AE=8, C3 age=7, C4 role=5, C5 ads=5, C6 ind=4, C7 sm=3, C8 first=3
tier = dict(C1=8, C2=9, C3=7, C4=5, C5=5, C6=4, C7=3, C8=3)
def build(t):
    M = len(crit); A = np.ones((M, M))
    for i, a in enumerate(crit):
        for j, b in enumerate(crit):
            diff = t[a] - t[b]
            A[i, j] = (diff + 1) if diff >= 0 else 1 / (1 - diff)
    return A
A = build(tier)
def ahp(A):
    ev, V = np.linalg.eig(A); i = np.argmax(ev.real); w = np.abs(V[:, i].real); w /= w.sum()
    lam = ev.real[i]; M = len(A); CI = (lam - M) / (M - 1); RI = {3: .58, 4: .9, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}[M]
    return w, lam, CI, CI / RI
w, lam, CI, CR = ahp(A)
W = pd.Series(w, index=crit)
print('lambda', lam, 'CI', CI, 'CR', CR); print(W.round(4))

# ---------- composite indices ----------
def score(X, wt): return (X[crit] * wt[crit]).sum(axis=1) * 100
T0, T1 = score(X0, W), score(X1, W)
E0, E1 = X0.mean(axis=1) * 100, X1.mean(axis=1) * 100
def paired(a, b):
    dlt = b - a; wt = stats.wilcoxon(b, a); tt = stats.ttest_rel(b, a)
    dz = dlt.mean() / dlt.std(ddof=1)
    bs = [dlt.sample(N, replace=True, random_state=i).mean() for i in range(2000)]
    return dict(pre_mean=a.mean(), pre_sd=a.std(), post_mean=b.mean(), post_sd=b.std(), delta=dlt.mean(),
                ci=np.percentile(bs, [2.5, 97.5]).tolist(), wilcoxon_p=wt.pvalue, t_p=tt.pvalue, dz=dz,
                improved=int((dlt > 0).sum()), same=int((dlt == 0).sum()), worse=int((dlt < 0).sum()))
comp = dict(AHP=paired(T0, T1), EQ=paired(E0, E1))
print(json.dumps(comp, indent=1, default=float))

# ---------- Monte Carlo robustness ----------
# (a) +-50% multiplicative perturbation, (b) Dirichlet random weights
def mc(kind, n=10000):
    out = []
    for _ in range(n):
        if kind == 'perturb':
            ww = W.values * (1 + rng.uniform(-.5, .5, len(W)))
        else:
            ww = rng.dirichlet(np.ones(len(W)))
        ww = pd.Series(ww / ww.sum(), index=crit)
        dl = score(X1, ww) - score(X0, ww)
        out.append((dl.mean(), dl.mean() / dl.std(ddof=1)))
    return np.array(out)
mc_p = mc('perturb'); mc_d = mc('dirichlet')
robust = {k: dict(delta_med=float(np.median(v[:, 0])), delta_lo=float(np.percentile(v[:, 0], 2.5)),
                  delta_hi=float(np.percentile(v[:, 0], 97.5)), dz_med=float(np.median(v[:, 1])),
                  dz_lo=float(np.percentile(v[:, 1], 2.5)), dz_hi=float(np.percentile(v[:, 1], 97.5)),
                  pos=float((v[:, 0] > 0).mean()))
          for k, v in dict(perturb=mc_p, dirichlet=mc_d).items()}
print(json.dumps(robust, indent=1))
# leave-one-criterion-out
loo = {}
for c in crit:
    ww = W.drop(c); ww = ww / ww.sum()
    dl = (X1[ww.index] * ww).sum(1) * 100 - (X0[ww.index] * ww).sum(1) * 100
    loo[c] = (dl.mean(), dl.mean() / dl.std(ddof=1))
print('LOO', {k: tuple(round(x, 3) for x in v) for k, v in loo.items()})

# ---------- determinants of gain ----------
df = pd.DataFrame(dict(delta=T1 - T0, base=T0, post=T1))
df['female'] = (k(d.sex) == 'female').astype(int)
ag = k(d.age)
df['age_grp'] = np.where(ag.str.startswith('18') | ag.str.startswith('under'), '≤25', np.where(ag.str.startswith('26') | ag.str.startswith('36'), '26–45', '>45'))
s = k(d.src)
df['source'] = np.where(s.str.startswith('social'), 'Social media',
               np.where(s.str.startswith('pharm') | s.str.startswith('doctor'), 'Health professional', 'Other/peer'))
df['heard'] = (k(d.heard) == 'yes').astype(int)
df['changed'] = k(d.changed)
df['clear'] = k(d.clear)
mod = smf.ols('delta ~ base + female + C(age_grp, Treatment("≤25")) + C(source, Treatment("Social media")) + heard', df).fit(cov_type='HC3')
print(mod.summary().tables[1]); print('R2', mod.rsquared, 'n', mod.nobs)
mod2 = smf.ols('post ~ base + female + C(age_grp, Treatment("≤25")) + C(source, Treatment("Social media")) + heard', df).fit(cov_type='HC3')
print(mod2.summary().tables[1])
print(df.groupby('source')[['base', 'post', 'delta']].agg(['mean', 'count']).round(2))
print(df.groupby('age_grp')[['base', 'post', 'delta']].mean().round(2))
print(df.groupby('changed')[['base', 'delta']].mean().round(2))
# baseline by source Kruskal
print('KW base by source', stats.kruskal(*[g.base for _, g in df.groupby('source')]).pvalue)
print('KW delta by source', stats.kruskal(*[g.delta for _, g in df.groupby('source')]).pvalue)
# self-reported change vs objective gain (Spearman)
cm = df.changed.map(lambda x: 2 if x.startswith('yes, sig') else 1 if x.startswith('yes, a') else 0)
print('spearman self-report vs delta', stats.spearmanr(cm, df.delta))

# ---------- adverse-effect breadth ----------
def cnt(s):
    s = s.fillna('').astype(str)
    return s.apply(lambda x: 0 if x.strip() in ('', 'nan') else len([p for p in x.split(',') if p.strip()]))
ae0, ae1 = cnt(d.pre_sel), cnt(d.post_sel)
print('AE breadth', ae0.mean(), ae1.mean(), stats.wilcoxon(ae1, ae0).pvalue)
# side-effect options
from collections import Counter
def opts(s):
    c = Counter()
    for x in s.dropna().astype(str):
        for p in x.split(','):
            p = p.strip().split(' — ')[0].lower()
            c[p] += 1
    return c
print(opts(d.pre_sel).most_common(12)); print(opts(d.post_sel).most_common(12))
# attention points
print(opts(d.attn).most_common(10))
# transition matrices
trans = {}
for c, l, a, b, f in items:
    trans[c] = pd.crosstab(norm_cat(d[a]) if c != 'C7' else d[a], norm_cat(d[b]) if c != 'C7' else d[b])
print(trans['C4']); print(trans['C6'])
# internal consistency KR-20 at baseline / post
def kr20(X):
    k_ = X.shape[1]; p = X.mean(); return k_ / (k_ - 1) * (1 - (p * (1 - p)).sum() / X.sum(1).var(ddof=1))
print('KR20', kr20(X0), kr20(X1))

pd.to_pickle(dict(R=R, W=W, A=A, lam=lam, CI=CI, CR=CR, comp=comp, robust=robust, loo=loo, df=df,
                  mod=mod.summary2().tables[1], mod2=mod2.summary2().tables[1], mod_r2=(mod.rsquared, mod2.rsquared),
                  T0=T0, T1=T1, E0=E0, E1=E1, mc_p=mc_p, mc_d=mc_d, ae=(ae0, ae1), X0=X0, X1=X1,
                  attn=opts(d.attn), sel0=opts(d.pre_sel), sel1=opts(d.post_sel), trans=trans,
                  kr=(kr20(X0), kr20(X1))), 'results/res.pkl')
