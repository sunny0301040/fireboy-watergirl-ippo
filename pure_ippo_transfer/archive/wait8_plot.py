"""Wait8 outcome and paired timing figure."""
from wait8_analysis import *
a=D/'analysis'
s=data(a/'observed_support.csv')
stages=['0','0.5','1','1.1','1.2','1.25','1.5','2']
keys=['S0','S0.5','S1','Short','Medium','S2b','S2a','S2']
fig,axs=plt.subplots(2,1,figsize=(10,7),layout='constrained',height_ratios=[1.35,1])
ax=axs[0]
for j,(l,p,c,t) in enumerate([('initial','sample','#8b99ad','Initial sampled'),('selected','sample','#00766a','Wait8 sampled'),('selected','max','#3b5aa0','Wait8 greedy')]):
    values=[next(int(v['skill']) for v in s if v['stage']==k and v['model']==l and v['policy']==p) for k in stages]
    bars=ax.bar([i+.25*(j-1) for i in range(8)],values,.235,label=t,color=c)
    ax.bar_label(bars,fontsize=9,padding=2)
ax.set_xticks(range(8),keys)
ax.set_ylim(0,35)
ax.set_ylabel('Complete episodes out of 30')
ax.axvline(2.5,linestyle=':',color='#748496')
ax.legend(ncol=3,loc='upper right',bbox_to_anchor=(1,1.18),frameon=False)
ax.set_title('Wait8 U003    /    Held-out outcomes',loc='left',pad=17,weight='bold')
ax=axs[1]
rows=data(D/'challenge/paired.csv')
rr=[r for r in rows if r['a']=='early' and r['b']=='late']
rr.sort(key=lambda r:(int(r['off_a']),int(r['off_b'])))
for i,r in enumerate(rr,1):
    x,y=int(r['off_a']),int(r['off_b'])
    ax.plot([i,i],[x,y],lw=2,color='#bb5232')
    ax.scatter(i,x,facecolors='white',edgecolors='#214367',s=56,label='Early start' if i==1 else None,zorder=3)
    ax.scatter(i,y,color='#cc502a',s=13,label='Late start' if i==1 else None,zorder=4)
ax.set_xlim(.25,30.75)
ax.set_xlabel('Paired seed, ordered by release time')
ax.set_ylabel('Button release frame')
ax.set_title('27 of 30 pairs released on the same frame',loc='left',weight='bold')
ax.legend(loc='upper left',ncol=2,frameon=False)
for ax in axs:
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.18)
fig.savefig(a/'outcomes.png',dpi=165)
print('outcomes.png')
