from pathlib import Path
import os,tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'paperb-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import numpy as np
import json
P=Path(__file__).resolve().parents[1]
OUT=P/'manuscript'
OUT.mkdir(exist_ok=True)
teal,red,muted,navy='#006c68','#a34220','#475e70','#172e44'
os.environ['SOURCE_DATE_EPOCH']='1798588800'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#a6b6bf','ytick.color':muted,'xtick.color':muted,'ytick.major.size':0,'xtick.major.size':3,'axes.labelcolor':navy,'axes.titlecolor':navy,'text.color':navy})
def save(fig,name):
    fig.savefig(OUT/name,dpi=240,facecolor='white')
    plt.close(fig)
def oxford():
    data=pd.read_csv(P/'records/oxford_reanalysis.csv')
    fig,axs=plt.subplots(1,2,figsize=(8.4,2.67))
    fig.subplots_adjust(left=.075,right=.98,bottom=.22,top=.82,wspace=.24)
    for ax,(field,label,c) in zip(axs,[('input','Input to the fourth call',red),('hr_mse','Final reconstruction',teal)]):
        v=data.pivot(index='identity',columns='sigma',values=field)
        v=v.loc[:,.025:.045]
        x=v.columns.values*1000
        b=v.mean(axis=0).to_numpy()
        t=np.flatnonzero(b>0)[0]
        xi=x[t-1]+(x[t]-x[t-1])*(-b[t-1])/(b[t]-b[t-1])
        ax.grid(axis='y',color='#e1e7e9',linewidth=.6)
        ax.axhline(0,color=navy,lw=.85)
        ax.axvspan(28.43973,39.36891,facecolor='#f5f0df',zorder=-5)
        ax.set_title(label,loc='left',fontsize=10.5,fontweight='bold')
        ax.plot(x,b,color=c,lw=2,marker='o',ms=4.5)
        ax.scatter([xi],[0],s=38,facecolor='white',edgecolor=c,lw=1.5,zorder=5)
        ax.text(xi-.22,ax.get_ylim()[1]*.13,f'{xi:.2f}',ha='right',va='bottom',color=c,weight='bold')
        ax.set_xticks([25,29,32,35,38,41,45])
        ax.set_xlabel('Measurement noise  σ × 1,000',fontsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    save(fig,'oxford.pdf')
def effects():
    s=json.loads((P/'analysis/summary.json').read_text())['contrasts']['50_0.25']
    fig,axs=plt.subplots(1,2,figsize=(8.4,2.59),sharey=True)
    fig.subplots_adjust(left=.085,right=.99,bottom=.24,top=.77,wspace=.14)
    for ax,(k,label) in zip(axs,[('sr','Bicubic ×4'),('blur','Gaussian blur')]):
        ax.set_title(label,loc='left',fontsize=10.5,fontweight='bold')
        ax.axhline(0,color=navy,lw=.8)
        ax.grid(axis='y',color='#dce3e7',lw=.6)
        for j,(m,c,t) in enumerate([('cm',teal,'CM4IR'),('pnp',red,'PnP-CM')]):
            z=np.array([s[f'{k}_{m}_{i}'] for i in (2,4)])
            ax.errorbar(np.array([0.,1.])+(j-.5)*.06,z[:,0],yerr=[z[:,0]-z[:,1],z[:,2]-z[:,0]],capsize=3,marker='os'[j],ms=5,lw=1.7,color=c,label=t)
        ax.set_xlim(-.28,1.28)
        ax.set_xticks([0,1],['Call 2','Call 4'])
    axs[0].set_ylabel('Opposite − aligned (dB)')
    axs[1].legend(loc='lower right',bbox_to_anchor=(1,1.01),ncol=2,frameon=False,borderaxespad=0,fontsize=8.3)
    save(fig,'timing.pdf')
def images():
    z=pd.read_csv(P/'analysis/primary_images.csv')
    fig,ax=plt.subplots(figsize=(8.4,2.65))
    fig.subplots_adjust(left=.10,right=.98,top=.86,bottom=.24)
    ax.axhline(0,color=navy,lw=.8)
    ax.grid(axis='y',color='#dce3e7',lw=.6)
    for x in (2.5,5.5):ax.axvline(x,color='#c8d5da',lw=.7)
    for i,t in enumerate(['Bedroom','Faces','Kodak']):
        ax.text((i+.5)/3,1.06,t,fontsize=10,weight='bold',ha='center',transform=ax.transAxes)
    ix=np.arange(9)
    for i,r in z.iterrows():
        ax.plot([i,i],[r.blur_I,r.sr_I],lw=1.25,color='#90a7b3')
    ax.scatter(ix,z.sr_I,label='Bicubic ×4',marker='o',color=teal,s=27,zorder=4)
    ax.scatter(ix,z.blur_I,label='Blur',marker='s',color=red,s=24,zorder=4)
    ax.set_ylabel('Interaction (dB)');ax.set_xlim(-.5,8.5)
    ax.set_xticks(ix,[s.replace('bed','').replace('kod','').replace('face','') for s in z.identity])
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),frameon=False,ncol=2,fontsize=8.7)
    save(fig,'images.pdf')
if __name__=='__main__':
    oxford()
    if (P/'analysis/summary.json').exists():effects();images()

