"""Export learning curves from completed CSV rows; no browser required."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np


def read_rows(path):
    if not path.exists():return []
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def rolling(values,window=20):
    values=np.asarray(values,dtype=float)
    return [float(values[max(0,i-window+1):i+1].mean()) for i in range(len(values))]


def plot_run(folder,previous_run=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(folder);episodes=read_rows(folder/'episodes.csv');updates=read_rows(folder/'updates.csv')
    if previous_run and Path(previous_run).resolve()!=folder.resolve():
        episodes=read_rows(Path(previous_run)/'episodes.csv')+episodes
        updates=read_rows(Path(previous_run)/'updates.csv')+updates
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for ax in axes.flat:ax.grid(alpha=.25)
    for ax,title in zip(axes.flat,('Episode return','Success rate (rolling 20 episodes)','Gems (rolling 20 episodes)','Policy loss','Value loss','Policy entropy')):ax.set_title(title)
    if episodes:
        x=[int(r['env_steps']) for r in episodes];returns=[float(r['team_return']) for r in episodes]
        axes[0,0].plot(x,returns,alpha=.35,label='episode');axes[0,0].plot(x,rolling(returns),label='rolling 20');axes[0,0].legend()
        axes[0,1].plot(x,rolling([float(r['success']) for r in episodes]));axes[0,1].set_ylim(-.03,1.03)
        axes[0,2].plot(x,rolling([float(r['gems_collected']) for r in episodes]));axes[0,2].set_ylim(-.2,7.2)
    else:
        for ax in axes[0]:ax.text(.5,.5,'No complete episode yet',ha='center',transform=ax.transAxes)
    for role in ('fireboy','watergirl'):
        rows=[r for r in updates if r['role']==role];x=[int(r['env_steps']) for r in rows]
        for ax,key in zip(axes[1],('policy_loss','value_loss','entropy')):
            ax.plot(x,[float(r[key]) for r in rows],label=role);ax.legend()
    for ax in axes.flat:ax.set_xlabel('Joint environment steps')
    fig.savefig(folder/'training_curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,key in zip(axes.flat,('approx_kl','clip_fraction','grad_norm','actor_parameter_change')):
        for role in ('fireboy','watergirl'):
            rows=[r for r in updates if r['role']==role]
            ax.plot([int(r['env_steps']) for r in rows],[float(r[key]) for r in rows],label=role)
        ax.set_title(key);ax.set_xlabel('Joint environment steps');ax.grid(alpha=.25);ax.legend()
    fig.savefig(folder/'optimizer_diagnostics.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_folder',type=Path);p.add_argument('--previous',type=Path);args=p.parse_args()
    plot_run(args.run_folder,args.previous);print('Saved:',(args.run_folder/'training_curves.png').resolve())


if __name__=='__main__':main()
