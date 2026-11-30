"""Plot the exact signed-cost curves and their strict service boundary."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import load, matrices, policy_value, SINGLE, partition, HERE

def main():
    train,_ = load('fit',18)
    test,_ = load('test',60)
    _,fit,terminal = matrices(train,.5,True)
    _,held,_ = matrices(test,.5,True,terminal)
    side = (held[0,4]+held[1,5])/2
    fig, ax=plt.subplots(figsize=(6.7,3.8),layout='constrained')
    for channel, label, color, style in [
            ('flagged','Truthful reveal or explicit erasure','#166974','-'),
            ('symmetric','Noisy binary signal','#a44924','-')]:
        boundaries=partition(fit,SINGLE,.5,channel)
        x=sorted({0.,1.}.union(np.linspace(0,1,501),
                  (np.clip(t+e,0,1) for t in boundaries for e in [-1e-8,0,1e-8])))
        y=[policy_value(fit,held,SINGLE,.5,channel,d)[0]-side for d in x]
        ax.plot(x,y,color=color,ls=style,lw=2,label=label)
    base=held.mean(axis=0)[2]-side
    ax.hlines(base,0,1,color='#333333',lw=1.4,ls='--',
              label='Noisy binary signal, every job must be signed')
    ax.scatter([1],[base],s=26,facecolor='white',edgecolor='#333333',zorder=5)
    ax.scatter([1],[(held[0,4]+held[1,2])/2-side],s=22,color='#333333',zorder=5)
    ax.axhline(0,color='#777777',lw=.6)
    ax.set(xlim=(-.01,1.02),ylim=(-.35,8.6),
           xlabel='Total variation between early signals from the two gates',
           ylabel='Excess cost over paid side view\n(equivalent seconds per job)')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,fontsize=8,loc='lower left',bbox_to_anchor=(0,.1))
    fig.savefig(HERE/'leakage.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(HERE/'leakage.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    main()
