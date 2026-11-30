"""Two-panel figure from the registered estimates and independently audited counts."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent

def build():
    d=json.loads((HERE/'results.json').read_text())
    a=json.loads((HERE/'audit.json').read_text())
    assert d['N']==320 and d['joint_primary_pass'] and a['primary_and_method_max_discrepancy']<1e-9
    primary=d['primary']['estimates']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':'#8b989a','axes.linewidth':.65,'text.color':'#172c39',
        'axes.labelcolor':'#172c39','xtick.color':'#43545b','ytick.color':'#172c39'})
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.08),gridspec_kw={'width_ratios':[1,1.08]})
    fig.subplots_adjust(left=.095,right=.975,top=.723,bottom=.28,wspace=.39)
    teal='#156b72';ink='#243947';first='#596b74';pale='#dce3e4'
    titles=['Value of an early origin check','Correct service with origin unknown']
    subtitles=['Origin ranked first vs last · simultaneous 95% CI','After passing · both origin readings unmeasured']
    for ax,title,subtitle,tag in zip(axes,titles,subtitles,'ab'):
        ax.set_title(title,loc='left',fontsize=10.1,fontweight='bold',y=1.32,pad=0)
        ax.text(0,1.19,subtitle,transform=ax.transAxes,fontsize=7.65,ha='left',va='bottom')
        ax.text(-.115,1.34,tag,transform=ax.transAxes,fontsize=11,fontweight='bold',ha='right')
        ax.set(ylim=(-.46,1.55),yticks=[1,0],yticklabels=['Up','Down'])
        ax.tick_params(axis='y',length=0,pad=4)
        ax.tick_params(axis='x',length=3,pad=3.5)
    ax,right=axes
    for g,row,top,last in [('up',1,'lowest','highest'),('down',0,'highest','lowest')]:
        value=primary[g+' relative value high-origin minus low-origin need']
        mu=value['point'];lo=value['lo'];hi=value['hi']
        ax.hlines(row,0,mu,color=pale,lw=1.0,zorder=0)
        ax.errorbar(mu,row,xerr=[[mu-lo],[hi-mu]],fmt='o',markersize=5.2,lw=1.6,capsize=3,
                    capthick=1.3,color=teal,zorder=2)
        ax.annotate(f'{mu:.2f}',xy=(mu,row),xytext=(0,8),textcoords='offset points',
                    va='bottom',ha='center',fontsize=8.05,color=ink)
        first_cell=d['cells'][g+'/'+top];last_cell=d['cells'][g+'/'+last]
        m=last_cell['correct_supported_service_origin_unknown'];n=last_cell['assigned']
        m0=first_cell['correct_supported_service_origin_unknown'];n0=first_cell['assigned']
        assert n0==n==320 and m0==0
        diff=100*(m/n-m0/n0)
        assert abs(diff-100*primary[g+' successful abstention difference']['point'])<1e-8
        right.hlines(row,0,diff,color=pale,lw=1.2)
        right.plot(0,row,marker='o',ms=5.3,mfc='white',mec=first,mew=1.3,zorder=3)
        right.plot(diff,row,marker='o',ms=5.5,color=teal,zorder=3)
        right.annotate(f'First  {m0}/{n0}',(0,row),xytext=(0,8),textcoords='offset points',
                       ha='left',va='bottom',fontsize=8.0,color=first)
        right.annotate(f'Last  {m}/{n}',(diff,row),xytext=(0,8),textcoords='offset points',
                       ha='right',va='bottom',fontsize=8.,color=teal,fontweight='semibold')
    ax.set(xlim=(-.2,14),xticks=(0,3,6,9,12),xlabel='Increase in inspection value (s)')
    right.set(xlim=(-2,101),xticks=(0,25,50,75,100),xlabel='Share of all issued orders (%)')
    for a in axes:a.xaxis.labelpad=5
    out=HERE/'figures';out.mkdir(exist_ok=True)
    # Suppress machine-dependent PDF creation timestamps in the archived vector.
    fig.savefig(out/'priority_confirmation.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(out/'priority_confirmation.png',dpi=320)
    plt.close(fig)

if __name__=='__main__':build()
