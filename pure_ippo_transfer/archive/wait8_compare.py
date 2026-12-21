"""Summarize matched outcomes, support at the release decision and paired interventions. No Chrome or PPO."""
from wait8_analysis import *
def episode_stats(path,fname='actions.csv'):
    acts=defaultdict(list)
    for v in data(path/fname):acts[v['seed']].append(v)
    group=data(path/'episodes.csv')
    assert len(group)==len(acts)==30
    for e in group:
        a=acts[e['seed']]
        assert len(a)==int(e['steps'])
        before=None if not e['first_off'] else a[(int(e['first_off'])-1)//8]
        e['seen']=int(before['w_supported_before']) if before else 0
        e['saw_wait']=int(e['wait_ok'])*e['seen']
        e['saw_success']=int(e['skill'])*e['seen']
        e['contact']=int(bool(e['first_supported']))
        e['by8']=int(bool(e['first_off']) and int(e['first_off'])<=8)
        e['held']=int(a[0]['b22'])
        e['wjump']=int(int(a[0]['wa'])>=3)
    return group
def count(group):
    return {k:sum(int(e[k]) for e in group) for k in 'held wjump by8 contact wait_ok saw_wait skill saw_success early top safe timeout death'.split()}
def main():
    summary=[];paired=[]
    for k in ('0','0.5','1','1.1','1.2','1.25','1.5','2'):
        for label,pol in [('initial','sample'),('selected','sample'),('selected','max'),('selected','random')]:
            group=episode_stats(D/'test'/label/('s'+k)/pol)
            summary.append(dict(stage=k,model=label,policy=pol,**count(group)))
            if label=='initial':baseline=group
            elif pol=='sample':
                c=Counter(dict.fromkeys(('both','lost','gained','neither'),0))
                for a,b in zip(baseline,group):
                    assert (a['seed'],a['variant'])==(b['seed'],b['variant'])
                    c[['neither','gained','lost','both'][int(a['skill'])*2+int(b['skill'])]]+=1
                paired.append(dict(stage=k,**c))
    for kind in ('early','late','interrupt','partner'):
        group=episode_stats(D/'challenge'/kind,'steps.csv')
        summary.append(dict(stage=kind,model='challenge',policy='sample',**count(group)))
    out=D/'analysis'
    emit(out/'paired_effect.csv',paired)
    emit(out/'observed_support.csv',summary)
    pairs=data(D/'challenge/paired.csv')
    tab=[]
    for a,b in [('early','late'),('late','interrupt'),('late','partner')]:
        for v in pairs:
            if v['a']!=a or v['b']!=b:continue
            if not all(v[k] for k in ['support_a','support_b','off_a','off_b']):continue
            x,y,t,u=[int(v[k]) for k in ['support_a','support_b','off_a','off_b']]
            if x>=y:continue
            tab.append(dict(a=a,b=b,seed=v['seed'],delay=y-x,off_delta=u-t,adjusted=int(u>t),both_wait_ok=int(v['wait_a'])*int(v['wait_b']),both_skill=int(v['skill_a'])*int(v['skill_b'])))
    if tab:emit(out/'actual_delays.csv',tab)
    print('paired rows',len(paired),'outcome groups',len(summary),'delayed contact pairs',len(tab))
if __name__=='__main__':main()
