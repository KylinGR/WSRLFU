"""Plot paired aggregate effects, including newly available and opposing readings."""
from argparse import ArgumentParser
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def plot(output):
    paired=json.loads((HERE/'verification.json').read_text())['complete_pairs']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    fig,(left,right)=plt.subplots(1,2,figsize=(7.3,2.4),layout='constrained')
    for delay,color in (('4','#087e8b'),('12','#ad4429')):
        row=paired[delay];c=row['counts']
        same=c['same_signed']+c['opposed']
        numbers=[same+c['lost'],same+c['gained']]
        y=np.array(numbers)/row['matched_jobs']*100
        left.plot([0,1],y,'o-',color=color,lw=2.2,ms=6,label=f"{delay}-s wait, {row['matched_jobs']} pairs")
        for x,(v,n) in enumerate(zip(y,numbers)):
            offset=5 if delay=='12' and x==0 else -8
            left.text(x,v+offset,f"{n}/{row['matched_jobs']}",fontsize=7.2,color=color,ha='center')
    left.set(xticks=[0,1],xticklabels=['At chosen station','After the wait'],xlim=(-.32,1.32),ylim=(0,100),ylabel='Queries with a signed laser reading (%)')
    left.legend(loc='upper right',fontsize=6.5)
    left.set_title('A   Same target along a recorded route',loc='left',fontweight='bold',fontsize=9)
    c=paired['12']['counts']
    categories=[('Lost','lost','#ad4429'),('Gained','gained','#087e8b'),('Reversed','opposed','#80649a'),('Same sign','same_signed','#46636b'),('Open at both','both_open','#9ca5a8')]
    y=np.arange(len(categories))
    right.barh(y,[c[v[1]] for v in categories],color=[v[2] for v in categories],height=.64)
    for i,(_,name,_) in enumerate(categories):
        right.text(c[name]+1,i,str(c[name]),va='center',fontsize=8)
    right.set_yticks(y,[v[0] for v in categories]);right.invert_yaxis()
    right.set(xlabel='Queries with both acquisitions',xlim=(0,56))
    right.set_title('B   Outcomes of the 73 twelve-second pairs',loc='left',fontweight='bold',fontsize=9)
    for ax in (left,right):
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(output,dpi=180,metadata={'CreationDate':None})


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('output',type=Path)
    plot(p.parse_args().output)
