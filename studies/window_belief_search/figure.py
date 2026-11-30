"""First native 31-s, drum, signed-DP example for each observed side-symbol branch with a shared unreadable front symbol."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
def make():
    plan=json.loads((HERE/'plans.json').read_text())['0.875']['exact_signed'];examples={}
    for i in range(18):
        p=HERE/'online_raw'/f'{i:03d}'/'31_1'/'exact_signed'
        row=json.loads((p/'episode.json').read_bytes());r={v['kind']:v for v in row['receipts']}
        if row['first']!='side' or not {'front','side','cargo'}<=r.keys():continue
        f=r['front']['f'];front=(f[4]>=15 if f[2]==1 else f[2]>=2 and f[3]>=7 and f[4]>=max(7,.022*f[3]**2))
        if front:continue
        k=row['continuation']
        if k in ('wait','descend') and k not in examples:examples[k]=(p,row,r)
    assert set(examples)=={'wait','descend'},list(examples)
    fig=plt.figure(figsize=(7.3,3.35));gs=fig.add_gridspec(2,4,width_ratios=[1,1,1,1.30],hspace=.24,wspace=.09,left=.015,right=.99,bottom=.13,top=.86)
    for j,k in enumerate(('wait','descend')):
        p,row,receipts=examples[k];times=[]
        for m,role in enumerate(('front','side','cargo')):
            q=receipts[role];ax=fig.add_subplot(gs[j,m]);ax.imshow(Image.open(p/(role+'.png')),interpolation='nearest');ax.set_axis_off()
            if j==0:ax.set_title(('Front balcony','Paid side view','Paid item view')[m],fontsize=9,fontweight='bold',pad=4)
            ax.text(.035,.045,f'{q["time"]-row["decision"]:+.1f} s',transform=ax.transAxes,color='white',fontsize=7,backgroundcolor='#252525');times.append(q['time'])
        ax=fig.add_subplot(gs[j,3]);tr=np.load(p/'motion.npz')['track'];ax.plot(tr[:,0]-row['decision'],tr[:,3],lw=1.55,color=('#247079','#965426')[j])
        for tm in times:ax.plot(tm-row['decision'],np.interp(tm,tr[:,0],tr[:,3]),'o',ms=3,color='#252525')
        ax.set_xlim(-4,58);ax.set_ylim(0,3.7);ax.set_yticks((.5,2.8),labels=('0.5','2.8'));ax.tick_params(labelsize=6,length=2,pad=2)
        ax.set_xticks((0,20,40));ax.text(.96,.08 if j==0 else .90,('Wait upstairs','Descend, read, return')[j],ha='right',va='center',transform=ax.transAxes,fontsize=7)
        ax.spines[['top','right']].set_visible(False);ax.set_ylabel('Height (m)',fontsize=7,labelpad=2)
        if j==0:ax.set_title('Measured Go2 path',fontsize=9,fontweight='bold',pad=4)
        if j==1:ax.set_xlabel('Seconds after front decision',fontsize=7,labelpad=1)
    dest=HERE/'figures';dest.mkdir(exist_ok=True);fig.savefig(dest/'side_view.pdf');fig.savefig(dest/'side_view.png',dpi=220);plt.close(fig)
    (dest/'side_view_index.json').write_text(json.dumps({k:{'i':v[1]['config']['i'],'source':str(v[0].relative_to(HERE)),'receipt_digests':{r:q['raw_sha'] for r,q in v[2].items()}} for k,v in examples.items()},indent=2)+'\n')
if __name__=='__main__':make()
