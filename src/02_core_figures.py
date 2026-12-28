import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r=pd.read_pickle('results/res.pkl'); R=r['R']; W=r['W']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
C0,C1='#9aa5b1','#1f5f8b'
# Fig1 dumbbell
f,ax=plt.subplots(figsize=(7.2,4)); Rs=R.sort_values('diff')
y=np.arange(len(Rs))
for i,(a,b) in enumerate(zip(Rs.pre,Rs.post)): ax.plot([a,b],[i,i],color='#cfd6dd',lw=3,zorder=1)
ax.scatter(Rs.pre,y,color=C0,s=45,label='Pre-video',zorder=2); ax.scatter(Rs.post,y,color=C1,s=45,label='Post-video',zorder=3)
ax.set_yticks(y,[f"{c}  {l}" for c,l in zip(Rs.code,Rs.label)])
for i,(p,b) in enumerate(zip(Rs.mcnemar_p_holm,Rs.post)): ax.text(max(b,Rs.pre.iloc[i])+1.5,i,('p<0.001' if p<.001 else f'p={p:.3f}'),va='center',fontsize=8,color='#444')
ax.set_xlim(40,108); ax.set_xlabel('Participants giving the safe/correct response (%)'); ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(0.5,1.1),ncol=2)
f.tight_layout(); f.savefig('figures/fig1_items.png',dpi=200)
# Fig2 weights AHP vs equal
f,ax=plt.subplots(figsize=(6.5,3.2)); x=np.arange(8)
ax.bar(x-.2,W.values*100,.4,color=C1,label='AHP (risk-based)'); ax.bar(x+.2,[12.5]*8,.4,color=C0,label='Equal weights')
ax.set_xticks(x,W.index); ax.set_ylabel('Weight (%)'); ax.legend(frameon=False)
for i,v in enumerate(W.values*100): ax.text(i-.2,v+.6,f'{v:.1f}',ha='center',fontsize=7.5)
f.tight_layout(); f.savefig('figures/fig2_weights.png',dpi=200)
# Fig3 paired composite distribution + delta histogram
T0,T1=r['T0'],r['T1']; f,axs=plt.subplots(1,2,figsize=(7.5,3.3))
axs[0].violinplot([T0,T1],showmedians=True); axs[0].set_xticks([1,2],['Pre','Post']); axs[0].set_ylabel('RW-MLI (0–100)')
dl=T1-T0; axs[1].hist(dl,bins=np.arange(-50,80,7.5),color=C1,edgecolor='white'); axs[1].axvline(0,color='k',lw=.8)
axs[1].set_xlabel('Individual change, ΔRW-MLI'); axs[1].set_ylabel('Participants')
f.tight_layout(); f.savefig('figures/fig3_composite.png',dpi=200)
# Fig4 robustness
f,ax=plt.subplots(figsize=(6.5,3))
ax.hist(r['mc_d'][:,0],bins=60,color=C0,alpha=.8,label='Random Dirichlet weights')
ax.hist(r['mc_p'][:,0],bins=60,color=C1,alpha=.8,label='AHP weights ±50%')
ax.axvline(r['comp']['AHP']['delta'],color='k',ls='--',lw=1,label='Base AHP')
ax.axvline(0,color='#b33',lw=1); ax.set_xlabel('Mean change in composite index (points)'); ax.set_ylabel('Simulations'); ax.legend(frameon=False,fontsize=8)
f.tight_layout(); f.savefig('figures/fig4_robust.png',dpi=200)
# Fig5 baseline vs gain
df=r['df']; f,ax=plt.subplots(figsize=(5.5,3.6))
cols={'Social media':'#1f5f8b','Health professional':'#e08a2e','Other/peer':'#7aa974'}
for s,g in df.groupby('source'): ax.scatter(g.base+np.random.uniform(-1,1,len(g)),g.delta,s=16,alpha=.7,color=cols[s],label=f'{s} (n={len(g)})')
z=np.polyfit(df.base,df.delta,1); xx=np.linspace(0,100,10); ax.plot(xx,np.polyval(z,xx),'k',lw=1)
ax.axhline(0,color='#999',lw=.6); ax.set_xlabel('Baseline RW-MLI'); ax.set_ylabel('ΔRW-MLI'); ax.legend(frameon=False,fontsize=8)
f.tight_layout(); f.savefig('figures/fig5_baseline.png',dpi=200)
print('ok')
