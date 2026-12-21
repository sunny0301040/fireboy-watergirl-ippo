"""Independent audit. Preserve original physical proxy and every recorded performance outcome."""
from wait9b_analysis import *
runs=[]
for label in ['train','test']:
    e=data(T/'episodes.csv' if label=='train' else E/'episodes.csv')
    acts=data(T/'steps.csv' if label=='train' else E/'actions.csv')
    column='episode' if label=='train' else 'case_id'
    groups=defaultdict(list)
    for a in acts:groups[a[column]].append(a)
    for v in e:
        if v['stage']!='2':continue
        g=groups[v[column]]
        z=[r for r in g if int(r['jump_action']) and int(r['takeoff'])]
        runs.append(dict(split=v.get('experiment','train'),model=v.get('model','train'),policy=v.get('policy','train'),episode=v[column],seed=v.get('seed',''),variant=v['variant'],physical=int(v['ground_launch']),action=int(v['jump_action']),verified=int(bool(z)),first=z[0]['step'] if z else '',skill=int(v['skill'])))
emit(A/'jump_audit.csv',runs)
gr=defaultdict(list)
for v in runs:gr[v['split'],v['model'],v['policy']].append(v)
s=[]
for (split,model,pol),g in gr.items():
    row=dict(split=split,model=model,policy=pol,n=len(g),**{k:ssum(g,k) for k in ('physical','action','verified','skill')})
    s.append(row);print(row)
emit(A/'jump_summary.csv',s)
assert all(not row['skill'] or row['verified'] for row in runs)
