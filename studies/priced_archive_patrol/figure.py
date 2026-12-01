"""Two interpretable continuous fitted decision figures. Vector output from certified polygons."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Polygon
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
D=json.loads((P/'envelope.json').read_bytes())
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'axes.labelsize':8})
colors={('side',):('#157D7C','Take the side view'),('read0',):('#E6AB54','Read downstairs history'),('read1',):('#9D6B9D','Read upstairs history'),('read0','read1'):('#A8A6CB','Either history first')}
fig,axs=plt.subplots(1,3,figsize=(8.45,2.92),gridspec_kw={'width_ratios':[1,1,1.12]})
def val(row,d,f):
    b,s,n=row['coef'];return b+d*s+f*n
def region(ax,service):
    planes=D[service]['planes'];shapes={}
    for row in planes:
        xy=np.array(row.get('polygon',[]))
        if xy.shape[0]<3:continue
        area=abs(np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1)))/2
        if area<1.e-7:continue
        x,f=xy.mean(axis=0);best=min(val(r,x,f) for r in planes)
        acts=tuple(sorted({r['a'] for r in planes if abs(val(r,x,f)-best)<1e-7}))
        k=tuple(np.round(row['coef'],7))
        if k not in shapes:ax.add_patch(Polygon(xy,closed=True,facecolor=colors[acts][0],edgecolor=colors[acts][0],lw=.45));shapes[k]=True
    ax.axhline(8,color='#2e3440',ls='--',lw=.8)
    ax.plot(.15,8,marker='o',mec='#171c1b',mfc='white',ms=4.4,mew=.9,ls='')
    ax.set(xlim=(0,.5),ylim=(0,16),xticks=[0,.25,.5],yticks=[0,8,16],xlabel='Maintenance mismatch probability')
region(axs[0],'free-clock');region(axs[1],'late12')
axs[0].set_ylabel('Fee per record (s-equivalent)')
axs[0].set_title('A   Instant archive access',loc='left',weight='bold',fontsize=8.4)
axs[1].set_title('B   12 s to read after moving',loc='left',weight='bold',fontsize=8.4)
ax=axs[2];info=D['late12'];x=np.linspace(0,.5,601);m=info['minimax']
risk=np.min([val(r,x,8) for r in info['planes']],axis=0)
mix=np.sum([p['weight']*val(info['planes'][p['plane']],x,8) for p in m['complete_policy_mix']],axis=0)
chord=risk[0]+x*(risk[-1]-risk[0])/.5
ax.plot(x,mix,c='#79558C',lw=1.6,label='Deployable mixture')
ax.plot(x,risk,c='#255D69',lw=1.6,label='Known mismatch rate')
ax.plot(x,chord,c='#6f7983',ls=':',lw=1.1,label='Endpoint chord')
ax.set(xlim=(0,.5),xticks=[0,.25,.5],xlabel='Maintenance mismatch probability',ylabel='Expected loss (s-equivalent)')
ax.legend(frameon=False,loc='lower right',fontsize=6.8,handlelength=1.5)
ax.set_title('C   Fixed fee of 8',loc='left',weight='bold',fontsize=8.4)
h=[Patch(facecolor=c,label=l) for c,l in colors.values()]
fig.legend(handles=h,loc='lower center',bbox_to_anchor=(.36,-.005),ncol=2,frameon=False,fontsize=7)
fig.subplots_adjust(left=.07,right=.995,bottom=.29,top=.9,wspace=.56)
fig.savefig(P/'continuous_decisions.pdf',bbox_inches='tight',pad_inches=.035);fig.savefig(P/'continuous_decisions.png',dpi=180,bbox_inches='tight',pad_inches=.035)
