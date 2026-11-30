"""Draw local metric reconstructions for every case passing all geometric stress tests."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from register import ROOT,load,queries
from source import write

def draw(cache):
    sel=json.loads((ROOT/'perturbations.json').read_text())['checks'];cases=[r for r in sel if r['all_six'] and r['all_margins']];cases.sort(key=lambda r:(r['visit']!='office1-6',r['visit']))
    src=json.loads((ROOT/'measurements.json').read_text());registry=json.loads((cache/'sampling.json').read_text());z=zipfile.ZipFile(cache/'truth.zip')
    colors={'old':'#B96315','fresh':'#116D7D','grey':'#737A80','dark':'#202831'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelcolor':colors['dark'],'text.color':colors['dark'],'xtick.color':'#4D5257','ytick.color':'#4D5257'})
    fig=plt.figure(figsize=(7.2,4.5));grid=fig.add_gridspec(3,2,height_ratios=[2.2,.77,.40],wspace=.26,hspace=.56,left=.085,right=.98,top=.81,bottom=.06)
    fig.text(.085,.959,'An old viewpoint can reveal a changed laser return',weight='bold',fontsize=13)
    numerical=[]
    for col,c in enumerate(cases):
        visit=c['visit'];old=visit.split('-')[0]+'-1';a,_=load(cache,old,registry[old],z);b,_=load(cache,visit,registry[visit],z);row=next(x for x in src if x['visit']==visit and x['query']==c['query']);q=queries(a)[c['query']]['x'];e,l=row['menu'];v=b[l['station']]['o'][:2]-q[:2];v=-v/np.linalg.norm(v);perp=np.array([-v[1],v[0]])
        def local(p):
            d=np.asarray(p)[...,:2]-q[:2]
            return np.stack((d@v,d@perp),axis=-1)
        ax=fig.add_subplot(grid[0,col]);pts=local([s['o'] for i,s in b.items() if e['station']<=i<=l['station']]);ax.plot(pts[:,0],pts[:,1],color='#B7BEC1',lw=2.5,zorder=1)
        fr=b[e['station']];early=local(fr['o']);late=local(b[l['station']]['o'])
        ax.plot(*early,marker='o',ms=6,mfc='white',mec=colors['grey']);ax.plot(*late,marker='^',ms=7,mfc=colors['fresh'],mec=colors['fresh'])
        records={}
        for t,st,color in [('old',a[l['archive']],colors['old']),('fresh',b[l['station']],colors['fresh'])]:
            traces=[]
            for sh in st['shots']:
                rel=q-sh['o'];r=sh['r'];d=sh['d'];along=(rel*d).sum(axis=1);per=np.linalg.norm(np.cross(rel,d),axis=1);candidates=(np.sqrt(per**2+(r-along)**2)<=.13) if t=='old' else ((per<=.08)&(r-along>=.30))
                candidates&=(along>0)&np.isfinite(r);assert candidates.any();j=int(np.argmin(np.where(candidates,per,np.inf)))
                end=sh['o'][j]+d[j]*r[j];traces.append(dict(gap=float(r[j]-along[j]),perp=float(per[j]),start=local(sh['o'][j]).tolist(),end=local(end).tolist(),sha=sh['sha']))
            records[t]=traces
            rr=traces[1];p=np.array(rr['start']);w=np.array(rr['end']);disp=w-p
            if w[0]>.8:w=p+disp*((.8-p[0])/disp[0])
            ax.plot([p[0],w[0]],[p[1],w[1]],color=color,ls='--' if t=='old' else '-',lw=2.1,zorder=2 if t=='fresh' else 3)
            if t=='old':ax.scatter(*p,marker='s',s=36,fc='none',ec=color,zorder=7);ax.scatter(*np.array(rr['end']),marker='o',s=17,fc=color,ec='white',linewidth=.4,zorder=6)
            elif np.array(rr['end'])[0]>.8:ax.plot(*w,marker='>',color=color,ms=5)
        ax.scatter(0,0,marker='+',s=85,lw=1.4,color=colors['dark'],zorder=9)
        label='A    Office' if col==0 else 'B    Café'
        subtitle='OptiTrack registration' if col==0 else 'laser-map registration'
        ax.set_title(label+'  |  '+subtitle,loc='left',fontsize=9.2,weight='bold',pad=6)
        # Same metre scale on x and y. Keep the relative placement of both physical stations.
        ax.set_aspect('equal',adjustable='datalim');ax.margins(x=.12,y=.22);ax.set_xlabel('Along later viewing ray (m)',fontsize=7.5,labelpad=1)
        if col==0:ax.set_ylabel('Lateral offset (m)',fontsize=7.5)
        ax.axhline(0,c='#D9DCDE',lw=.5,zorder=0);ax.tick_params(labelsize=7,length=2,pad=2)
        ax2=fig.add_subplot(grid[1,col]);oldgap=np.array([x['gap'] for x in records['old']]);newgap=np.array([x['gap'] for x in records['fresh']]);cap=max(1.,max(newgap)*1.10)
        ax2.axvspan(-.13,.13,color='#ECEDEF');ax2.axvline(.30,ls=':',c='#848B8E',lw=.8)
        for y,x,color in [(1,oldgap,colors['old']),(0,newgap,colors['fresh'])]:
            for k,f in enumerate(x):ax2.scatter(min(f,cap*.985),y+(k-1)*.16,color=color,s=13,edgecolor='white',linewidth=.3)
        ax2.set_xlim(-.40,cap);ax2.set_yticks([0,1],['Revisit','Archive']);ax2.set_ylim(-.45,1.45);ax2.set_xlabel('Measured range beyond query (m)',fontsize=7.5,labelpad=1);ax2.spines['left'].set_visible(False);ax2.tick_params(length=2,labelsize=7,pad=2)
        txt=fig.add_subplot(grid[2,col]);txt.axis('off');txt.text(0,.90,'Independent depth-camera audit',fontsize=8,weight='bold',transform=txt.transAxes);txt.text(0,.16,'Unknown → unknown' if col==0 else 'Through → through',fontsize=8.5,transform=txt.transAxes)
        numerical.append(dict(visit=visit,query=c['query'],locations=records,physical_spacing_m=row['separation_m'],seconds=row['separation_s']))
    handles=[Line2D([],[],marker='o',mfc='white',mec=colors['grey'],ls='none',label='Early station'),Line2D([],[],marker='s',mfc='none',mec=colors['old'],ls='--',color=colors['old'],label='Archived late ray'),Line2D([],[],marker='^',color=colors['fresh'],label='Revisit late ray'),Line2D([],[],marker='+',ls='none',color=colors['dark'],label='Same query')]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.08,.936),frameon=False,ncol=4,columnspacing=1.5,fontsize=7.6,handlelength=1.7,borderpad=0)
    folder=ROOT/'figures';folder.mkdir(exist_ok=True);fig.savefig(folder/'registered_revisits.pdf',metadata={'CreationDate':None});fig.savefig(folder/'registered_revisits.png',dpi=220);plt.close(fig);write(ROOT/'figure_values.json',numerical)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);draw(p.parse_args().cache)
