"""Additional analyses: psychometrics, transitions, subgroups (forest), SHAP, sensitivity, graphical abstract."""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r = pd.read_pickle('results/res.pkl'); d = pd.read_pickle('results/d.pkl')
X0, X1, W, df = r['X0'], r['X1'], r['W'], r['df']
T0, T1 = r['T0'], r['T1']; N = len(d)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
out = {}
def k(s): return s.astype(str).str.split(' — ').str[0].str.strip().str.lower()

# ---- 2. psychometrics (baseline) ----
ps = []
for X, tag in [(X0, 'pre'), (X1, 'post')]:
    tot = X.sum(1)
    hi = tot >= tot.quantile(.73); lo = tot <= tot.quantile(.27)
    for c in X.columns:
        rest = tot - X[c]
        rpb = stats.pointbiserialr(X[c], rest)[0] if X[c].std() > 0 else np.nan
        ps.append(dict(item=c, time=tag, difficulty=X[c].mean(), r_it=rpb, D=X[c][hi].mean() - X[c][lo].mean()))
P = pd.DataFrame(ps); out['psy'] = P.round(3).to_dict('records'); print(P.round(2).to_string())

# ---- 3. transitions figure ----
def norm(s): return k(s).replace({'morbid obesity only': 'obesity only'})
items = [('C2 Use without a doctor?', 'pre_nodr', 'post_nodr', ['yes', 'not sure', 'no']),
         ('C3 Any age?', 'pre_age', 'post_age', ['yes', 'not sure', 'no']),
         ('C5 Rapid-loss ad?', 'pre_ad', 'post_ad', ['yes', 'maybe', 'no']),
         ('C6 Approved for', 'pre_ind', 'post_ind', ['obesity only', 'type 2 diabetes only', 'other', 'both']),
         ('C4 Mounjaro is', 'pre_role', 'post_role', None),
         ('C8 First step', 'pre_first', 'post_first', None)]
fig, axs = plt.subplots(2, 3, figsize=(11, 7))
trans = {}
for ax, (t, a, b, cats) in zip(axs.flat, items):
    p0, p1 = norm(d[a]), norm(d[b])
    if cats is None: cats = sorted(set(p0) | set(p1))
    tab = pd.crosstab(pd.Categorical(p0, cats), pd.Categorical(p1, cats), dropna=False)
    trans[t] = tab.values.tolist()
    short={'a substitute for diet and exercise':'Substitute','easier and faster than other weight-loss drugs':'Easier/faster','i don’t know':'Don\'t know',"i don't know":"Don't know",'only a supportive treatment':'Supportive only','stronger than diet and exercise':'Stronger','type 2 diabetes only':'T2D only','obesity only':'Obesity only','diet and exercise':'Diet & exercise'}
    lab = [short.get(c, c[:1].upper()+c[1:])[:18] for c in cats]
    ax.imshow(tab.values, cmap='Blues')
    for i in range(len(cats)):
        for j in range(len(cats)):
            v = tab.values[i, j]; ax.text(j, i, v, ha='center', va='center', fontsize=8, color='white' if v > tab.values.max() * .55 else 'black')
    ax.set_xticks(range(len(cats)), lab, rotation=35, ha='right', fontsize=7); ax.set_yticks(range(len(cats)), lab, fontsize=7)
    ax.set_title(t, fontsize=9); ax.set_xlabel('Post-video', fontsize=8); ax.set_ylabel('Pre-video', fontsize=8)
fig.tight_layout(); fig.savefig('figures/fig7_transitions.png', dpi=200)
out['trans'] = trans

# ---- 4. subgroups forest ----
dl = T1 - T0
groups = {'All': pd.Series(True, index=d.index),
          'Female': df.female == 1, 'Male': df.female == 0,
          'Age ≤25': df.age_grp == '≤25', 'Age 26–45': df.age_grp == '26–45', 'Age >45': df.age_grp == '>45',
          'Heard of Mounjaro': df.heard == 1, 'Not heard before': df.heard == 0,
          'Source: social media': df.source == 'Social media', 'Source: health professional': df.source == 'Health professional',
          'Source: other/peer': df.source == 'Other/peer'}
rows = []
rng = np.random.default_rng(1)
for g, m in groups.items():
    x = dl[m].values; bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    rows.append(dict(group=g, n=int(m.sum()), mean=x.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), dz=x.mean() / x.std(ddof=1)))
F = pd.DataFrame(rows); out['forest'] = F.round(2).to_dict('records'); print(F.round(2))
# interaction tests
out['inter'] = {nm: float(stats.mannwhitneyu(dl[a], dl[b]).pvalue) for nm, a, b in
                [('sex', df.female == 1, df.female == 0), ('heard', df.heard == 1, df.heard == 0)]}
out['inter']['age'] = float(stats.kruskal(*[dl[df.age_grp == g] for g in ['≤25', '26–45', '>45']]).pvalue)
out['inter']['source'] = float(stats.kruskal(*[dl[df.source == g] for g in df.source.unique()]).pvalue)
print(out['inter'])
fig, ax = plt.subplots(figsize=(6.5, 4.2)); y = np.arange(len(F))[::-1]
ax.errorbar(F['mean'], y, xerr=[F['mean'] - F.lo, F.hi - F['mean']], fmt='s', color='#1f5f8b', ecolor='#1f5f8b', capsize=2, ms=4)
ax.axvline(0, color='k', lw=.7); ax.axvline(F['mean'][0], color='#e08a2e', ls='--', lw=.8)
ax.set_yticks(y, [f"{g} (n={n})" for g, n in zip(F.group, F.n)], fontsize=8); ax.set_xlabel('Mean ΔRW-MLI (95% bootstrap CI)')
fig.tight_layout(); fig.savefig('figures/fig8_forest.png', dpi=200)

# ---- 5. SHAP for residual-risk RF ----
import shap
from sklearn.ensemble import RandomForestClassifier
Fx = pd.DataFrame({'Female': df.female, 'Heard of Mounjaro': df.heard, 'Age 26–45': (df.age_grp == '26–45').astype(int),
                   'Age >45': (df.age_grp == '>45').astype(int), 'Source: social media': (df.source == 'Social media').astype(int),
                   'Source: health prof.': (df.source == 'Health professional').astype(int)})
lab = {'C1': 'Base C1 adverse effects', 'C2': 'Base C2 physician', 'C3': 'Base C3 age', 'C4': 'Base C4 adjunct',
       'C5': 'Base C5 ads', 'C6': 'Base C6 indications', 'C7': 'Base C7 social media', 'C8': 'Base C8 first line'}
for c in X0.columns: Fx[lab[c]] = X0[c]
Fx['Base social-media trust'] = d.pre_sm.astype(int); Fx['Base no. AEs named'] = r['ae'][0]
y = ((X1 * W).sum(1) * 100 < 80).astype(int)
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=1).fit(Fx, y)
sv = shap.TreeExplainer(rf).shap_values(Fx)
sv1 = sv[1] if isinstance(sv, list) else sv[:, :, 1]
imp = pd.Series(np.abs(sv1).mean(0), index=Fx.columns).sort_values(ascending=False)
out['shap'] = imp.round(4).head(10).to_dict(); print(imp.head(8))
plt.figure(); shap.summary_plot(sv1, Fx, show=False, max_display=10, plot_size=(7, 4.2))
plt.tight_layout(); plt.savefig('figures/fig9_shap.png', dpi=200); plt.close('all')

# ---- 6. sensitivity ----
def score(XA, XB, w=W):
    a = (XA * w).sum(1) * 100; b = (XB * w).sum(1) * 100; dd = b - a
    return dd.mean(), dd.mean() / dd.std(ddof=1), stats.wilcoxon(dd[dd != 0]).pvalue
sens = []
sens.append(('Primary analysis (AHP weights)',) + score(X0, X1))
m = ~k(d.age).str.startswith('under')
sens.append(('Excluding participant aged <18 (n=153)',) + score(X0[m], X1[m]))
Y0, Y1 = X0.copy(), X1.copy(); Y0['C6'] = (norm(d.pre_ind) == 'type 2 diabetes only').astype(int); Y1['C6'] = (norm(d.post_ind) == 'type 2 diabetes only').astype(int)
sens.append(('C6 coded per US label (T2D only correct)',) + score(Y0, Y1))
Y0, Y1 = X0.copy(), X1.copy(); Y0['C7'] = (d.pre_sm.astype(int) <= 3).astype(int); Y1['C7'] = (d.post_sm.astype(int) <= 3).astype(int)
sens.append(('C7 cut-off ≤3 instead of ≤2',) + score(Y0, Y1))
Y0, Y1 = X0.copy(), X1.copy()
for c, a, b in [('C2', 'pre_nodr', 'post_nodr'), ('C3', 'pre_age', 'post_age'), ('C5', 'pre_ad', 'post_ad')]:
    Y0[c] = (~k(d[a]).isin(['yes'])).astype(int); Y1[c] = (~k(d[b]).isin(['yes'])).astype(int)
sens.append(('Uncertain answers counted as safe (C2, C3, C5)',) + score(Y0, Y1))
sens.append(('Equal weights',) + score(X0, X1, pd.Series(1 / 8, index=W.index)))
ww = W.drop('C8'); ww = ww / ww.sum()
sens.append(('Excluding ceiling item C8',) + score(X0[ww.index], X1[ww.index], ww))
S = pd.DataFrame(sens, columns=['analysis', 'delta', 'dz', 'p']); out['sens'] = S.to_dict('records'); print(S.round(3))
json.dump(out, open('results/extra.json', 'w'), indent=1, ensure_ascii=False, default=float)

# ---- graphical abstract ----
import matplotlib.image as im
fig = plt.figure(figsize=(12, 5)); fig.patch.set_facecolor('white')
ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, 12); ax.set_ylim(0, 5)
def box(x, y, w, h, title, body, col):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=col, ec='#444', lw=.8))
    ax.text(x + w / 2, y + h - .3, title, ha='center', va='top', fontsize=11, weight='bold')
    ax.text(x + w / 2, y + h - .75, body, ha='center', va='top', fontsize=9, linespacing=1.4)
box(.2, .3, 2.6, 4.4, 'Population', 'Paired bilingual survey\nN = 154, Egypt\n87% had heard of Mounjaro\n44% first heard on\nsocial media', '#eef2f6')
ax.add_artist(matplotlib.offsetbox.AnnotationBbox(matplotlib.offsetbox.OffsetImage(im.imread('figures/frames/f5.png'), zoom=.33), (1.5, 1.35), frameon=False))
box(3.1, .3, 2.6, 4.4, 'Intervention', 'AI-generated narrative\nvideo, 2 min 37 s\nPharmacy-student made,\nclinically supervised', '#fff4e6')
ax.add_artist(matplotlib.offsetbox.AnnotationBbox(matplotlib.offsetbox.OffsetImage(im.imread('figures/frames/f6.png'), zoom=.33), (4.4, 1.35), frameon=False))
box(6.0, .3, 2.8, 4.4, 'Method', 'AHP harm-based weights\n(CR = 0.022)\n↓\nRW-MLI (0–100)\n↓\n20,000 Monte Carlo\nweight checks\n↓\nML prediction (CV)', '#eaf5ea')
box(9.1, .3, 2.7, 4.4, 'Results', 'RW-MLI 72.0 → 86.3\nΔ = 14.3, dz = 0.62\n6/8 domains improved\nSide-effect awareness\n60% → 86%\n100% of weight sets > 0\nResidual risk AUC 0.81', '#f3ecf7')
for x in [2.85, 5.75, 8.85]: ax.annotate('', (x + .22, 2.5), (x, 2.5), arrowprops=dict(arrowstyle='-|>', color='#444', lw=1.5))
fig.savefig('figures/graphical_abstract.png', dpi=200)
print('done')
