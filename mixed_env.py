"""Shared V2 with real partial ascent at reset. No policy or rewards before the boundary."""
from exit_train import *
M=Z.parent/'20261218_mixed_s2026'
TR=M/'train'
ST=(0,0.5,1)
WEIGHT={0:3,0.5:4,1:3}
ASC=(40,80,112)
def plan(count):
    n=sum(count.values())
    return max(ST,key=lambda k:(n*WEIGHT[k]-10*count[k],WEIGHT[k]))
def source(label):
    if label=='fresh':return None
    return (TRAIN if label=='b35' else DEST)/'checkpoints'/('u'+label[1:]+'.pt')
def initial(label):
    assert label in ('e10','e15','b35','fresh')
    q=build('fresh')
    if label!='fresh':
        p=source(label)
        old=restore_b(35) if label=='b35' else restore_exit(int(label[1:]))
        assert sha(p)==rows(p.parents[2]/'analysis/checkpoints.csv')[int(label[1:])]['sha256' if label=='b35' else 'sha']
        assert q.feature_names==old.feature_names
        for r in ROLES:q.models[r].load_state_dict(old.models[r].state_dict())
        assert digest(q)==digest(old)
    assert all(not opt.state for opt in q.optimizers.values())
    return q
def protect():
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==BASE
    files=[p for root in ('checkpoints','experiments','reports','demonstrations') for p in Path(root).rglob('*') if p.is_file() and M not in p.parents and p.name!='pure_ippo_mixed_curriculum.md' and '__pycache__' not in p.parts]
    files += [p for p in Path('.').iterdir() if p.is_file() and not p.name.startswith(('mixed_','test_mixed_'))]
    h={str(p):sha(p) for p in files}
    if (M/'before.json').exists():assert read(M/'before.json')==h
    else:save(M/'before.json',h)
    assert read(DEST/'effective_config.json')['source']=='random'
    assert read(TRAIN/'effective_config.json')['initial']['selected']['weights']==digest(model('warm1'))
    print('verified old files',len(h),flush=True)
def ascent(j):
    return [(0,0,24),(1,0,min(32,ASC[j]-24))]+([(0,0,ASC[j]-56)] if ASC[j]>56 else [])
class MixedEpisode(ExitEpisode):
    def __init__(self,s,k,j,n=None):
        super().__init__(s,1 if k==.5 else k,0 if k==.5 else j,n)
        if k==.5:
            e=self.e
            self.stage=k;self.var=j
            # Continue the genuine low-platform history. Carry only physical detector
            # state across the boundary. Track.observe assumes release is after begin.
            old=self.tracker
            t=ExitTrack(k)
            for name in vars(LiftTracker()):
                setattr(t,name,copy.deepcopy(getattr(old,name)))
            t.alt=copy.deepcopy(old.alt)
            self.prefix=[]
            for f,w,frames in ascent(j):
                e._release()
                for group,a in zip(KEYS,(f,w)):
                    for i in ACTION_KEYS[a]:e.page.keyboard.down(group[i])
                x=e.page.evaluate('n=>__fwEnv.advance(n)',frames)
                assert x['physics_frames']==frames and not x['ending']
                data=e.page.evaluate('()=>__fwEnv.trace')
                assert len(data)==frames
                for z in data:
                    LiftTracker.observe(t,z);t.alt.observe(z)
                    assert supported(z) and all(z[r]['alive'] for r in ROLES)
                self.prefix.extend(data)
            e._release()
            assert t.trip and target(t.trip) and t.trip['release'] and not t.trip['top']
            assert 405<z['lift']<490 and z['lift']<self.prefix[-2]['lift'] and not z['b22'] and not z['b20']
            assert z[F]['support'] and not z[F]['button'] and not t.events and not t.alt.events
            self.init_frames+=len(self.prefix)
            t.laston=False
            t.ready(z)
            for key,v in [('descent',1.),('board',1.),('rise',(496-z['lift'])/96)]:
                t.give(key,v);t.credit(key,v)
            self.tracker=t;self.lastz=z
            e._last_live=x['snapshot'];e.rewards.reset(e._last_live)
            self.xy=pos(e._last_live)
            self.obs=self.encode(e._observations(e._last_live),z,(-1,-1))
        self.init_credit=self.tracker.credits.copy()
        self.left_early=False
        assert self.e.steps==0 and not self.tracker.done()
        assert all(len(x)==120 and x[107]==1 and not any(x[110:116]) for x in self.obs.values())
    def play(self,a):
        r,end,p=super().play(a)
        t=self.tracker
        if self.stage in (.5,1):
            for i,z in enumerate(self.frames,t.t-t.start-len(self.frames)+1):
                if (t.top_at is None or i<t.top_at) and not z[W]['ride']:self.left_early=True
        if self.stage in ST:assert p['descent']==p['board']==0.
        if self.stage==0:assert p['rise']==p['top']==0.
        assert r[F]==r[W] and all(0<=p[key]<=CAP2[key]+1e-6 for key in CAP2)
        return r,end,p
    def result(self):
        z=super().result()
        if self.stage==.5:z.update(pre_release=1,released=0,release_tick=None)
        else:z.update(pre_release=0)
        z.update(early_exit=int(self.left_early),init_rise=self.init_credit['rise'])
        return z
def begin(s,k,j,n=None):
    for i in range(3):
        try:return MixedEpisode(s,k,j,n)
        except Timeout:
            if i==2:raise
            print('retry before first decision',k,j,n,flush=True)
            s.close();s.open()
def measure(q,ob):
    x=torch.tensor(ob[W],dtype=torch.float32,requires_grad=True)
    dist=q.models[W].distribution(x)
    g=torch.autograd.grad(dist.probs[3:].sum(),x)[0]
    keys=['device_30.y','device_30.vy','self_ride30','support','partner_button22']
    d={key:float(x[q.feature_names.index(key)].detach()) for key in keys}
    d.update({'grad_'+key:float(g[q.feature_names.index(key)]) for key in keys})
    with torch.no_grad():d.update(stats(q,ob))
    d['pjump']=sum(d['wp'+str(i)] for i in [3,4,5])
    return d

