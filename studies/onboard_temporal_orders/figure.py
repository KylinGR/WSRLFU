"""Actual on-head images and separately integrated height trajectories from the prespecified first blocked layout."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--first',action='store_true',help='First blocked physical world in registry order, without restricting initial occupancy');args=parser.parse_args()
world=0 if args.first else 2
old=world//2
base=HERE/f'test_raw/000/w{world}'
jobs=[base/f't{old}/selective',base/f't{1-old}/selective']
rows=[json.loads((p/'mission.json').read_text()) for p in jobs]
for r in rows:
    assert r['config']['old']==old and r['config']['new']==0 and r['config']['stratum']=='blocked'
assert not rows[0]['returned'] and rows[1]['returned']
assert [o['sha'] for o in rows[0]['reads']]==[o['sha'] for o in rows[1]['reads'][:2]]
plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
fig=plt.figure(figsize=(10.8,5.8),layout='constrained')
gs=fig.add_gridspec(2,3,height_ratios=[1,1.10])
for j,(p,name,title,txt) in enumerate([(jobs[0],'historical','A   Departure, lower floor',('Occupied berth' if old else 'Empty berth, stencil visible')),(jobs[0],'balcony','B   Dispatch, upper floor','Shelf blocks both cargo and stencil'),(jobs[1],'dock_return','C   Return, lower floor','Empty berth, stencil visible')]):
    ax=fig.add_subplot(gs[0,j]);ax.imshow(Image.open(p/(name+'.png')));ax.set_title(title,loc='left',fontsize=10.5,fontweight='bold');ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel(txt,fontsize=9)
    for sp in ax.spines.values():sp.set_visible(False)
ax=fig.add_subplot(gs[1,:]);colors=['#006e8e','#ad512b']
for j,(r,p,color) in enumerate(zip(rows,jobs,colors)):
    tr=np.load(p/'trace.npz')['trajectory']
    desc=("Occupied" if r["target"] else "Empty")+" at either time?"
    ans="Yes" if r["declared"] else "No"
    what="now unknown" if j==0 else "after revisit"
    label=f"{desc}   {ans}, {what}   ({r['elapsed']:.1f} s)"
    ax.plot(tr[:,0],tr[:,3],color=color,lw=2.4 if j==0 else 1.7,ls='-' if j==0 else '--',label=label)
    for q in r['reads']:
        k=np.argmin(abs(tr[:,0]-q['time']));ax.scatter(tr[k,0],tr[k,3],s=37 if j==0 else 20,color=color,zorder=4,edgecolor='white',linewidth=.7)
ax.set_title('D   Changing the work order changes the measured Go2 trajectory',loc='left',fontsize=10.5,fontweight='bold')
ax.spines[['top','right']].set_visible(False);ax.set_ylabel('Body height (m)');ax.set_xlabel('Simulated time (s)');ax.grid(axis='y',alpha=.18);ax.set_xlim(-.9,73);ax.set_ylim(.03,3.5);ax.legend(loc='upper right',frameon=True,fontsize=9)
folder=HERE/'figures';folder.mkdir(exist_ok=True)
stem='paired_orders_first' if args.first else 'paired_orders'
fig.savefig(folder/(stem+'.png'),dpi=160);fig.savefig(folder/(stem+'.pdf'),metadata={'CreationDate':None})
plt.close(fig)
