from wait9b_analysis import *
v=data(A/'evaluation.csv');jumps=data(A/'jump_summary.csv')
fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
for j,(key,label,color) in enumerate([('wait8','Wait8','#8596ad'),('temp_only','Temp only','#bc6b20'),('wait9','Wait9','#007269')]):
    def item(tab):return next(r for r in tab if r['model']==key and r['policy']=='sample' and r.get('experiment',r.get('split'))=='primary' and r.get('stage','2')=='2')
    r=item(v)
    vals=[int(item(jumps)['verified'])]+[int(r[k]) for k in ('held2','contact','board','wait_ok','skill')]
    bars=ax[0].bar([i+.26*(j-1) for i in range(6)],vals,.24,label=label,color=color)
    ax[0].bar_label(bars,padding=2,fontsize=9)
ax[0].set_xticks(range(6),['Takeoff','Held x2','Contact','Board','Wait','Finish'])
ax[0].set_ylabel('Episodes out of 30')
ax[0].set_ylim(0,35)
ax[0].set_title('S2    /    Matched stochastic tests')
ax[0].legend(loc='upper right',frameon=False)
d=data(D/'delay_followup/episodes.csv')
for key,k,c,label in [('first_supported','0','#007269','Near: contact'),('first_off','0','#304d89','Near: release'),('first_off','2','#c26a25','Far: release without contact')]:
    z=[r for r in d if r['variant']==k]
    ax[1].plot([int(r['delay'])*8 for r in z],[int(r[key]) for r in z],'o-',color=c,label=label)
assert [(r['first_supported'],r['first_off']) for r in d if r['variant']=='0']==[(r['first_supported'],r['first_off']) for r in d if r['variant']=='1']
ax[1].set_xticks([0,8,16,32,64])
ax[1].set_title('Delayed Watergirl input    /    Greedy policy')
ax[1].set_xlabel('External input delay (frames)')
ax[1].set_ylabel('Event frame')
ax[1].legend(loc='upper left',frameon=False,fontsize=9)
for a in ax:
    a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
    a.spines[['right','top']].set_visible(False)
fig.savefig(A/'verified_outcomes.png',dpi=145)
