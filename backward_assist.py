"""Independent mechanical attribution for forest_01, Button 22 -> Platform 30.
Batch control logs and live signals use the same detector. No reward or gate changes.
"""
from coop_train import *
import ast
NEW=RUN.parent/'20261217_backward_s2026'
def stream(path):
    for row in rows(path):
        yield {F:ast.literal_eval(row['f']),W:ast.literal_eval(row['w']),'lift':float(row['lift']),'b22':int(row['b22']),'b20':int(row['b20'])}

class AssistV2:
    def __init__(self):
        self.t=0
        self.events=[]
        self.dead=False
        self.safe=0
        self.prior=False
        self.reset_motion()
    def reset_motion(self):
        self.anchor=self.owner=self.release=self.board=None
        self.bottom=False
        self.height=None
        self.carried=0.
    def observe(self,v):
        self.t+=1
        f,w,y=v[F],v[W],v['lift']
        if not (f['alive'] and w['alive']):self.dead=True
        if self.events or self.dead or self.prior:return
        safe=w['support'] and not w['ride'] and abs(w['vy'])<=30 and 928<=w['x']<=1072 and 312<=w['y']<=322
        self.safe=self.safe+1 if safe else 0
        if self.safe>=3:self.prior=True
        if v['b20'] or w['button'] or f['button']==20:
            self.reset_motion();return
        if v['b22']:
            if self.release:
                self.owner=None;self.bottom=False
                self.release=self.board=self.height=None
                self.carried=0.
            if f['button']==22:
                if self.anchor is None and y<=420:self.anchor=self.t
                if self.anchor and self.owner is None:self.owner=self.t
                if self.owner and y>=490:self.bottom=True
            return
        if not self.release:
            if self.owner and self.bottom and y>=480:
                self.release=self.t
            else:
                self.owner=None;self.bottom=False
                if y<=420:self.reset_motion()
                return
        age=self.t-self.release
        if age>240 or (self.board is None and (age>8 or y<480)):
            self.reset_motion();return
        ride=w['ride'] and w['support']
        if self.board is None:
            if not ride:return
            self.board=self.t;self.height=y
        if self.carried<16:
            if not ride:
                self.reset_motion();return
            self.carried=max(self.carried,self.height-y)
        if self.carried>=16:
            if w['ground'] and w['support'] and abs(w['vy'])<=30 and not ride and w['y']>380:
                self.reset_motion();return
            if self.safe>=3:
                self.events.append(dict(helper=F,rider=W,button=22,anchor=self.anchor,press=self.owner,release=self.release,carry_start=self.board,land=self.t,rise=self.carried))
def audit():
    data=[]
    for p in sorted((NEW/'physics').glob('*.csv')):
        if p.stem=='summary':continue
        tr=LiftTracker();v2=AssistV2()
        z=list(stream(p))
        for v in z:tr.observe(v);v2.observe(v)
        def runs(test):
            return [(g[0],g[-1]) for k,r in itertools.groupby(enumerate(z,1),key=lambda it:test(it[1])) if k and (g:=[i for i,v in r])]
        down=runs(lambda v:v['b22'])
        rides=runs(lambda v:v[W]['ride'] and v[W]['support'])
        i=rides[0][0] if rides else 0
        x=dict(case=p.stem,on=str(down),owned=str(runs(lambda v:v['b22'] and v[F]['button']==22)),supported_ride=str(rides),first_y=z[i-1]['lift'] if i else None,speed60=(z[i-1]['lift']-z[i-2]['lift'])*60 if i else None,first_carry=z[i-1]['lift']-z[rides[0][1]-1]['lift'] if i else None,safe=int(W in tr.arrivals),strict=len(tr.events),v2=len(v2.events),events=str(v2.events))
        data.append(x)
        print(p.stem,x['strict'],x['v2'],x['safe'],x['first_carry'],x['events'])
    csvout(NEW/'attribution_v2.csv',data)
if __name__=='__main__':audit()

