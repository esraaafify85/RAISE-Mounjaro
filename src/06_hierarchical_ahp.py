"""Hierarchical AHP (Knowledge, Safety, Behaviour), domain sub-indices, with/without AHP comparison,
Holm-adjusted significance + effect-size figure, and circular p-value-weight comparison."""
import pandas as pd, numpy as np, json
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r = pd.read_pickle('results/res.pkl'); X0, X1, Wflat, R = r['X0'], r['X1'], r['W'], r['R']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
RI = {1: 0, 2: 0, 3: .58, 4: .90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}
def ahp(A):
    A = np.array(A, float); ev, V = np.linalg.eig(A); i = np.argmax(ev.real)
    w = np.abs(V[:, i].real); w /= w.sum(); lam = ev.real[i]; n = len(A)
    CI = (lam - n) / (n - 1) if n > 2 else 0.0; CR = CI / RI[n] if RI[n] else 0.0
    return w, lam, CI, CR
def tier_matrix(t):
    n = len(t); A = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            dlt = t[i] - t[j]; A[i, j] = dlt + 1 if dlt >= 0 else 1 / (1 - dlt)
    return A
tier = dict(C1=8, C2=9, C3=7, C4=5, C5=5, C6=4, C7=3, C8=3)
dom = {'Safety (S)': ['C2', 'C3'], 'Knowledge (K)': ['C1', 'C6', 'C4', 'C8'], 'Behaviour (B)': ['C5', 'C7']}
# level 1: domain pairwise matrix (S > K > B), judgments on Saaty scale
D = np.array([[1, 2, 4], [1 / 2, 1, 3], [1 / 4, 1 / 3, 1]])
wd, lamd, CId, CRd = ahp(D)
out = {'domain_matrix': D.tolist(), 'domain_w': dict(zip(dom, wd.round(4))), 'domain_lam': lamd, 'domain_CR': CRd}
glob = {}; local = {}
for (dn, items), wdn in zip(dom.items(), wd):
    A = tier_matrix([tier[c] for c in items]); wl, lam, CI, CR = ahp(A)
    local[dn] = dict(items=items, w=wl.round(4).tolist(), lam=lam, CR=CR, A=A.round(3).tolist())
    for c, v in zip(items, wl): glob[c] = wdn * v
Wh = pd.Series(glob)[X0.columns]; out['local'] = local; out['global_h'] = Wh.round(4).to_dict()
print('domain w', out['domain_w'], 'CR', round(CRd, 4)); print(local); print(Wh.round(3))

def paired(a, b):
    dl = b - a; nz = dl[dl != 0]
    return dict(pre=a.mean(), post=b.mean(), delta=dl.mean(), dz=dl.mean() / dl.std(ddof=1) if dl.std() > 0 else np.nan,
                p=stats.wilcoxon(nz).pvalue if len(nz) else 1.0,
                ci=np.percentile([dl.sample(len(dl), replace=True, random_state=i).mean() for i in range(2000)], [2.5, 97.5]).tolist())
# domain sub-indices (local weights, 0-100)
sub = {}
for dn, info in local.items():
    w = pd.Series(info['w'], index=info['items'])
    sub[dn] = paired((X0[w.index] * w).sum(1) * 100, (X1[w.index] * w).sum(1) * 100)
out['sub'] = sub; print(pd.DataFrame(sub).T.round(3))
# p-value (circular) weights for comparison
neglog = -np.log10(R.set_index('code').full_p)
Wp = (neglog / neglog.sum())[X0.columns]
schemes = {'Equal weights (unweighted)': pd.Series(1 / 8, index=X0.columns), 'Flat AHP (harm tiers)': Wflat,
           'Hierarchical AHP (K–S–B)': Wh, 'p-value-derived weights (circular)': Wp}
comp = {}
for nm, w in schemes.items():
    comp[nm] = paired((X0 * w).sum(1) * 100, (X1 * w).sum(1) * 100)
    comp[nm]['w_C2'] = float(w['C2']); comp[nm]['w_C1'] = float(w['C1'])
out['comp'] = comp; out['Wp'] = Wp.round(4).to_dict(); print(pd.DataFrame(comp).T.round(3))
# contribution of safety-critical items (C1, C2, C3) to the gain
for nm, w in schemes.items():
    dpi = X1.mean() - X0.mean(); contrib = 100 * w * dpi
    comp[nm]['share_safety'] = float(contrib[['C1', 'C2', 'C3']].sum() / contrib.sum())
print({k: round(v['share_safety'], 3) for k, v in comp.items()})
json.dump(out, open('results/hier.json', 'w'), indent=1, default=float)

# ---- Figure: Holm-adjusted significance and effect size ----
Rs = R.sort_values('mcnemar_p_holm', ascending=False)
lbl = {'C1': 'C1 Adverse effects', 'C2': 'C2 Physician consultation', 'C3': 'C3 Age restriction', 'C4': 'C4 Adjunct role',
       'C5': 'C5 Advertising', 'C6': 'C6 Indications', 'C7': 'C7 Social media', 'C8': 'C8 First-line step'}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
y = np.arange(len(Rs)); nl = -np.log10(Rs.mcnemar_p_holm)
col = ['#1f5f8b' if p < .05 else '#c0504d' for p in Rs.mcnemar_p_holm]
axs[0].barh(y, nl, color=col); axs[0].axvline(-np.log10(.05), color='k', ls='--', lw=.8)
for i, (v, p) in enumerate(zip(nl, Rs.mcnemar_p_holm)):
    axs[0].text(v + .1, i, 'p<0.001' if p < .001 else f'p={p:.3f}', va='center', fontsize=7.5)
axs[0].set_yticks(y, [lbl[c] for c in Rs.code]); axs[0].set_xlabel('−log10(Holm-adjusted McNemar p)'); axs[0].set_title('(a) Statistical significance', fontsize=9)
axs[1].errorbar(Rs.OR, y, xerr=[Rs.OR - Rs.OR_lo, Rs.OR_hi - Rs.OR], fmt='o', color='#1f5f8b', ecolor='#1f5f8b', capsize=2)
axs[1].axvline(1, color='k', lw=.8); axs[1].set_xscale('log'); axs[1].set_xlabel('Discordant-pair odds ratio (95% CI, log scale)')
axs[1].set_title('(b) Effect size', fontsize=9)
fig.tight_layout(); fig.savefig('figures/fig10_signif_effect.png', dpi=200)
# ---- Figure: hierarchical weights + sub-indices ----
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
x = np.arange(8); wdt = .2
for k, (nm, w) in enumerate(schemes.items()):
    axs[0].bar(x + (k - 1.5) * wdt, w.values * 100, wdt, label=nm, color=['#bbb', '#1f5f8b', '#7aa974', '#c0504d'][k])
axs[0].set_xticks(x, X0.columns); axs[0].set_ylabel('Weight (%)'); axs[0].legend(frameon=False, fontsize=7); axs[0].set_title('(a) Weighting schemes', fontsize=9)
names = list(sub); pre = [sub[n]['pre'] for n in names]; post = [sub[n]['post'] for n in names]
xx = np.arange(3); axs[1].bar(xx - .18, pre, .36, color='#9aa5b1', label='Pre-video'); axs[1].bar(xx + .18, post, .36, color='#1f5f8b', label='Post-video')
for i, n in enumerate(names): axs[1].text(i, max(pre[i], post[i]) + 2, f"Δ={sub[n]['delta']:.1f}\n$d_z$={sub[n]['dz']:.2f}", ha='center', fontsize=7.5)
axs[1].set_xticks(xx, names); axs[1].set_ylim(0, 112); axs[1].set_ylabel('Sub-index (0–100)'); axs[1].legend(frameon=False, fontsize=7, loc='upper center', ncol=2, bbox_to_anchor=(0.5, -0.12))
axs[1].set_title('(b) Domain sub-indices', fontsize=9)
fig.tight_layout(); fig.savefig('figures/fig11_hier.png', dpi=200)
print('ok')
