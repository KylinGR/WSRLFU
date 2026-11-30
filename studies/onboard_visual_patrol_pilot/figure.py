"""A direct-view developer intervention: every photograph is a saved native on-board camera exposure."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
here=Path(__file__).resolve().parent
base=here/'atrium_development'
b=base/'001/selective';o=base/'003/selective'
data=[json.loads((p/'mission.json').read_text()) for p in (b,o)]
assert data[0]['returned'] and not data[1]['returned']
fig=plt.figure(figsize=(10.8,5.55),layout='constrained')
gs=fig.add_gridspec(2,3,width_ratios=[1,1,1.5])
def pic(row,col,path,title):
    ax=fig.add_subplot(gs[row,col]);ax.imshow(Image.open(path));ax.set_title(title,fontsize=10.3,loc='left',fontweight='bold');ax.set_axis_off()
pic(0,0,b/'historical.png','A  Lower berth before ascent')
pic(0,1,b/'balcony.png','B  From the balcony, shelf in view')
pic(1,0,o/'balcony.png','C  Same berth, open sightline')
pic(1,1,b/'dock_return.png','D  Downstairs verification')
ax=fig.add_subplot(gs[:,2])
for path,row,color,label in [(b,data[0],'#0C6888','Shelf blocks the berth'),(o,data[1],'#A34B21','Open balcony sightline')]:
    tr=np.load(path/'trace.npz')['trajectory'];ax.plot(tr[:,0],tr[:,3],color=color,lw=1.75,label=label)
    for rd in row['reads']:
        t=rd['time'];idx=np.argmin(abs(tr[:,0]-t));ax.scatter(t,tr[idx,3],color=color,s=31,zorder=3,edgecolors='white',linewidth=.7)
ax.set_title('E  Measured Go2 body height',fontsize=10.3,loc='left',fontweight='bold')
ax.set_xlabel('Simulated seconds');ax.set_ylabel('Height above lower floor (m)');ax.legend(loc='upper right',fontsize=8.5,frameon=False)
ax.set_xlim(-2,73);ax.set_ylim(.05,3.6);ax.grid(axis='y',alpha=.17);ax.spines[['top','right']].set_visible(False)
fig.suptitle('A cart moved into the berth while the robot rode upstairs',x=.02,ha='left',fontsize=14,fontweight='bold')
out=here/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'direct_observation.pdf',bbox_inches='tight',metadata={'CreationDate':None})
fig.savefig(out/'direct_observation.png',bbox_inches='tight',dpi=150);plt.close(fig)
