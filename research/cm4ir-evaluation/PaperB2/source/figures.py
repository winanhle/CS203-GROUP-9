from pathlib import Path
import os
os.environ['SOURCE_DATE_EPOCH']='1798588800'
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parents[1]
out=P/'paper'
ink='#162f4b';sea='#006c6a';rust='#af4923'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,
                     'axes.edgecolor':'#a3b3be','xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False})
def design():
    f,ax=plt.subplots(figsize=(7.0,1.74))
    ax.axis('off');ax.set_xlim(0,10);ax.set_ylim(0,3.35)
    def label(x,y,s,**kw):ax.text(x,y,s,va='center',ha='center',**kw)
    for i,s in enumerate(['a','b']):
        label(4.65+i*3.5,3.03,'Final read  '+s,weight='bold')
        y=1.97-i*1.24
        label(1.38,y,'Calls 1–3 use  '+s,weight='bold',size=9.5)
        for j,t in enumerate(['a','b']):
            x=4.65+j*3.5
            ax.add_patch(FancyBboxPatch((x-1.61,y-.51),3.22,1.02,boxstyle='round,pad=0.02,rounding_size=0.10',
                                         linewidth=.8,edgecolor=sea if i==j else rust,facecolor='#e6f4f2' if i==j else '#fcf1e9'))
            label(x,y,('Reuse' if i==j else 'Cross')+'    '+s+t,color=sea if i==j else rust,weight='bold',size=11)
    f.subplots_adjust(0,0,1,1);f.savefig(out/'design.pdf',dpi=300);plt.close(f)
def paired():
    g=pd.read_csv(P/'analysis/confirm_images.csv')
    def get(m,c):return g[(g.solver==m)&(g.test==c)&(g.op=='sr')].set_index('image').psnr
    a=get('cm','shared').sort_values()
    b=get('cm','flip').reindex(a.index)
    x=np.arange(1,len(a)+1)
    f,axs=plt.subplots(1,2,figsize=(7.15,2.62),gridspec_kw={'width_ratios':[1.18,1]})
    for ax in axs:
        ax.grid(axis='y',color='#dfe5e9',lw=.65);ax.axhline(0,color=ink,lw=.85);ax.set_axisbelow(True)
        ax.set_xticks([1,8,16,24,32]);ax.tick_params(axis='both',labelsize=8,length=0)
        ax.set_xlim(.3,32.7)
    axs[0].vlines(x,np.minimum(a,b),np.maximum(a,b),color='#a8bec5',lw=.75)
    axs[0].scatter(x,a,s=11,c=sea,label='Original')
    axs[0].scatter(x,b,s=9,c=rust,marker='s',label='Exchange')
    for j,(m,label) in enumerate([('pnp','PnP-CM'),('dp','DPIR-4')]):
        axs[1].scatter(x,get(m,'shared').reindex(a.index),s=12,c=sea if j==0 else rust,marker='o' if j==0 else 's',label=label)
    for ax,title in zip(axs,['CM4IR feedback test','Proximal controls']):
        ax.set_title(title,color=ink,weight='bold',fontsize=10,pad=8)
        ax.set_xlabel('Image rank',fontsize=8,labelpad=2)
        ax.legend(fontsize=8,loc='upper center',frameon=False,ncol=2,bbox_to_anchor=(.5,-.20),columnspacing=.75,handletextpad=.14)
    axs[0].set_ylabel('Reuse minus cross (dB)',fontsize=9)
    f.subplots_adjust(left=.09,right=.99,bottom=.29,top=.86,wspace=.27)
    f.savefig(out/'paired.pdf',dpi=320);plt.close(f)
if __name__=='__main__':
    design()
    if (P/'analysis/confirm_images.csv').exists():paired()
