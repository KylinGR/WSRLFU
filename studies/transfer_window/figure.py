"""Actual saved images and measured Go2/cargo trajectories from the first paired examples."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
HERE=Path(__file__).resolve().parent
def arm(i,l,p):
    d=HERE/'test_raw'/f'{i:03}'/f's{l}c1'/p
    with np.load(d/'motion.npz',allow_pickle=False) as data:t=data['track']
    return d,json.loads((d/'episode.json').read_bytes()),t
def main():
    plt.rcParams.update({'font.size':8.2,'pdf.fonttype':42})
    fig=plt.figure(figsize=(10.9,6.9),layout='constrained');outer=fig.add_gridspec(2,1,height_ratios=[1,1])
    examples=[(0,0,'wait','descend','A   Open upper view, fast dispatch'),(1,1,'descend','late','B   Blocked upper view, slow dispatch')]
    info=[]
    for idx,(i,l,first,second,title) in enumerate(examples):
        a=arm(i,l,first);b=arm(i,l,second);bay=arm(i,l,'bayes');assert a[1]['prediction']==1 and b[1]['prediction']==-1 and a[1]['completed'] and b[1]['completed']
        assert a[1]['receipts'][1]['raw_sha']==b[1]['receipts'][1]['raw_sha']
        cells=outer[idx].subgridspec(2,4,width_ratios=[1,1,1,1.52],height_ratios=[.12,1])
        box=fig.add_subplot(cells[0,:]);box.axis('off');box.text(0,0,title+f"     |     Full-feature Bayes action: {bay[1]['action']}",weight='bold',fontsize=10.4)
        options=[(a,'preview','Before decision, upstairs'),(a,'window','Wait upstairs' if first=='wait' else 'Descend immediately'),(b,'window','Descend immediately' if second=='descend' else 'Revisit after retirement')]
        for j,(route,kind,subtitle) in enumerate(options):
            folder,row,_=route;q=next(q for q in row['receipts'] if q['kind']==kind);ax=fig.add_subplot(cells[1,j])
            ax.imshow(Image.open(folder/(kind+'.png')));ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel(subtitle+f"\n{q['time']-row['decision']:+.1f} s from decision",fontsize=8.2)
            for sp in ax.spines.values():sp.set_visible(False)
        col=cells[1,3].subgridspec(2,1,hspace=.12,height_ratios=[1,1]);ax=fig.add_subplot(col[0]);bx=fig.add_subplot(col[1],sharex=ax)
        for (path,r,tr),clr,ls,label in [(a,'#007282','-','Wait' if first=='wait' else 'Immediate'),(b,'#b55a2c','--','Immediate' if second=='descend' else 'Late')]:
            time=tr[:,0]-r['decision'];mask=time.take(range(len(time)))>=-1
            ax.plot(time[mask],tr[mask,3],color=clr,lw=1.4,ls=ls,label=label)
            bx.plot(time[mask],tr[mask,-2],color=clr,lw=1.2,ls=ls)
            q=next(q for q in r['receipts'] if q['kind']=='window');at=q['time']-r['decision'];j=np.argmin(abs(time-at));ax.scatter(at,tr[j,3],color=clr,s=14,zorder=5)
        ax.set_ylabel('Body z (m)');bx.set_ylabel('Rail (m)');bx.set_xlabel('Seconds since decision');ax.tick_params(labelbottom=False);ax.legend(frameon=False,loc='lower right',fontsize=7,ncol=2)
        for axs in (ax,bx):axs.spines[['top','right']].set_visible(False);axs.grid(axis='y',alpha=.14)
        ax.set_ylim(.1,3.35);bx.set_ylim(-.16,1.91)
        info.append(dict(layout=i,cargo=1,lead=a[1]['assignment']['lead'],actions=[first,second],bank_action=bay[1]['action'],window_times=[round(q[1]['receipts'][-1]['time']-q[1]['decision'],4) for q in (a,b)]))
    folder=HERE/'figures';folder.mkdir(exist_ok=True);fig.savefig(folder/'window.pdf',metadata={'CreationDate':None});fig.savefig(folder/'window.png',dpi=150)
    (folder/'sources.json').write_text(json.dumps(info,indent=2)+'\n');plt.close(fig)
if __name__=='__main__':main()
