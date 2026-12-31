"""Typeset figures from numerical scores alone."""
from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parents[1]
P=R.parent/'PaperA1'
D=('cat','bed')
M=('psnr','lpips')
read=lambda p:json.loads(p.read_bytes())
import os,csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as pl
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
T=R/'tables'; F=R/'paper'/'fig';F.mkdir(parents=True,exist_ok=True)
os.environ['SOURCE_DATE_EPOCH']='1798588800'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
 'axes.spines.right':False,'axes.linewidth':.55,'axes.labelsize':8,'axes.titlesize':8.5,'axes.titleweight':'bold',
 'axes.edgecolor':'#9da9b2','xtick.labelsize':7,'ytick.labelsize':7,'text.color':'#162b40','axes.labelcolor':'#162b40',
 'xtick.color':'#24374a','ytick.color':'#24374a','xtick.major.size':2,'ytick.major.size':2,'lines.linewidth':1.3})
teal='#007974';navy='#24476d';red='#b74c2b';grey='#9aadb9';ice='#e7eef5'
fx=read(T/'effects.json');new=fx['new'];full=fx['full']
tags=[('cat_25','Cat .025'),('cat_50','Cat .050'),('bed_25','Bedroom .025'),('bed_50','Bedroom .050')]
def save(f,name):
    f.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.025,dpi=300,metadata={'Creator':'Restoration study'})
    pl.close(f)
def grid(ax,way='x'):
    ax.grid(axis=way,color='#dce3e8',linewidth=.55,zorder=0);ax.set_axisbelow(True)
def architecture():
    f,a=pl.subplots(figsize=(5.2,2.20));a.set_xlim(0,5.2);a.set_ylim(0,2.20);a.axis('off')
    def box(x,y,w,h,txt,color=navy,fill=ice):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=.035',
                         ec=color,fc=fill,lw=.8))
        a.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=8.15,color=color,linespacing=1.3)
    def line(x,y,u,v,col=navy):
        a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',lw=.9,color=col,mutation_scale=8,shrinkA=1,shrinkB=0))
    box(.02,.865,.68,.5,'Noisy LR\n64 × 64')
    box(1.,1.50,1.29,.51,'Lift reading\n'+r'$Vm+t_2Q\xi_2$')
    box(2.65,1.50,1.05,.51,'CM at $t_2$\n256 × 256')
    box(4.05,1.50,1.11,.51,'CM at $t_3,t_4$\n256 × 256')
    box(2.17,.66,1.53,.53,'Mix in $P$ with $G_j$\nCarry history in $Q$',teal,'#e6f3f0')
    box(1.,.055,1.29,.48,'DRUNet once\n64 × 64',teal,'#e6f3f0')
    box(4.05,.65,1.11,.55,'Correct $P$\n'+r'$b=0.65$',teal,'#e6f3f0')
    box(4.05,.055,1.11,.35,'Clip RGB')
    for y in [1.755,.295]:
        a.plot([.35,.35,.81],[1.12,y,y],color=navy,lw=.85,zorder=-1);line(.8,y,.98,y)
    line(2.31,1.755,2.635,1.755);line(3.175,1.48,3.175,1.205)
    a.plot([3.71,3.86,3.86],[.995,.995,1.755],c=teal,lw=.8);line(3.84,1.755,4.03,1.755,teal)
    line(4.60,1.48,4.60,1.212)
    a.plot([2.31,3.85,3.85],[.29,.29,.77],c=teal,lw=.8);line(3.84,.77,4.03,.77,teal)
    a.text(3.03,.38,'Denoised target $z$',ha='center',color=teal,fontsize=7.5)
    line(4.60,.63,4.60,.415)
    line(.71,1.09,2.155,1.09);a.text(1.42,1.18,'Same reading',ha='center',fontsize=7.1)
    save(f,'scheme')
def forest():
    f,axs=pl.subplots(1,2,figsize=(4.9,1.85),sharey=True,gridspec_kw={'wspace':.12})
    labels=tags+[('macro_pooled','Equal domains')]
    for j,(m,title) in enumerate([('psnr','PSNR change (dB)'),('lpips','LPIPS change')]):
        a=axs[j];grid(a);a.axvline(0,c='#748290',lw=.7)
        for i,(k,name) in enumerate(labels):
            v=new[k]['effects']['loop-delta'];l,h=v['ci'][m];x=v['avg'][m]
            col=navy if i==4 else teal if (x>0)==(j==0) else red
            a.errorbar(x,4-i,xerr=[[x-l],[h-x]],fmt='D' if i==4 else 'o',ms=4,color=col,lw=1.35,capsize=2)
        a.set_title(title);a.set_ylim(-.48,4.48);a.set_yticks(range(5),[k[1] for k in labels][::-1])
        a.set_xticks([-.05,.05,.15,.25] if not j else [-.03,-.02,-.01,0]);a.set_xlim((-.105,.329) if not j else (-.034,.003))
        a.axhline(.5,color=grey,lw=.5);a.tick_params(axis='y',length=0)
    save(f,'effects')
def decomposition():
    f,a=pl.subplots(figsize=(4.8,1.76));grid(a,'y')
    for pos,(k,n,c) in enumerate([('row','Measured',navy),('null','Null space',red),('mse','Total',teal)]):
        v=[new[h]['effects']['loop-delta']['avg'][k]*1e6 for h,_ in tags]
        a.bar(np.arange(4)+(pos-1)*.235,v,.216,label=n,color=c)
    a.axhline(0,c='#394958',lw=.65);a.set_xticks(range(4),[n for _,n in tags]);a.set_ylabel('MSE change × $10^6$')
    a.legend(loc='lower center',bbox_to_anchor=(.5,.98),ncol=3,frameon=False,fontsize=7.7,handlelength=1.3)
    save(f,'parts')
def scatter():
    scores=list(csv.DictReader((T/'scores.csv').open()))
    a={(r['domain'],int(r['index']),int(r['sigma']),r['method']):np.array([float(r[m]) for m in M[:2]]) for r in scores if r['source']=='additional'}
    f,axes=pl.subplots(1,2,figsize=(4.95,2.15),sharey=True,gridspec_kw={'wspace':.08})
    for t,ax in zip(D,axes):
        ids=sorted(i for tag,i,j,k in a if tag==t and k=='loop' and j==25)
        v=np.array([np.mean([a[t,i,j,'loop']-a[t,i,j,'delta'] for j in [25,50]],axis=0) for i in ids])
        ax.axhline(0,c=grey,lw=.6);ax.axvline(0,c=grey,lw=.6);grid(ax,'both')
        for mask,c in [((v[:,0]>0)&(v[:,1]<0),teal),((v[:,0]<0)&(v[:,1]>0),red),((v[:,0]<0)==(v[:,1]<0),navy)]:
            ax.scatter(*v[mask].T,s=7,alpha=.68,edgecolors='none',c=c)
        ax.set_xlim(-1.3,1.14);ax.set_ylim(-.124,.038);ax.set_xticks([-1,-.5,0,.5,1])
        ax.set_xlabel('PSNR change (dB)');ax.set_title(('Cat' if t=='cat' else 'Bedroom')+f'  ·  n = {len(ids)}')
    axes[0].set_ylabel('LPIPS change');save(f,'scatter')
def calibrate():
    d=list(csv.DictReader((T/'diagnostics.csv').open()))
    f,axs=pl.subplots(1,2,figsize=(4.95,2.13),sharey=True,gridspec_kw={'wspace':.1})
    for k,a in zip(('loop','delta'),axs):
        grid(a,'both');a.plot([-.3,.55],[-.3,.55],c='#414f5b',ls='--',lw=.8)
        for t,c in zip(D,(navy,red)):
            data=[r for r in d if r['domain']==t and r['method']==k]
            x,y,w=np.array([[float(r[j]) for j in ('adaptive','optimum','weight')] for r in data]).T
            idx=np.array_split(np.argsort(x,kind='stable'),8)
            a.plot([np.average(x[u],weights=w[u]) for u in idx],[np.average(y[u],weights=w[u]) for u in idx],'-o',color=c,ms=3.5,label='Cat' if t=='cat' else 'Bedroom')
        a.set_xlim(-.25,.54);a.set_ylim(-.46,.72);a.set_title('A1' if k=='loop' else 'CM4IR');a.set_xlabel('Predicted gain')
        a.set_xticks([-.2,0,.2,.4]);a.legend(frameon=False,loc='upper left',fontsize=7.2,handlelength=1)
    axs[0].set_ylabel('Weighted oracle gain');save(f,'calibration')
def spectrum():
    f,axes=pl.subplots(1,2,figsize=(4.95,1.70),gridspec_kw={'wspace':.3})
    # Derive the exact one-dimensional reflected sampling matrix.
    t=np.abs((np.arange(16)-7.5)/4)
    w=np.where(t<=1,1.5*t**3-2.5*t**2+1,-.5*t**3+2.5*t**2-4*t+2);w/=w.sum()
    a=np.zeros((64,256))
    for j in range(64):
        for i,k in enumerate(w):
            u=4*j+i-6;a[j,-u-1 if u<0 else 511-u if u>255 else u]+=k
    s=np.linalg.svd(a,compute_uv=False);s=np.sort(np.outer(s,s).ravel())
    scales=read(P/'analysis/spectral.json')
    for ax,sd in zip(axes,[.025,.05]):
        q=2*sd/s;grid(ax,'both')
        for j,col in [(2,navy),(3,teal)]:
            row=scales[str(sd)]['rows'][j];g=np.minimum(1,row['tau']/q)
            assert abs(np.mean(g<1)-row['active'])<1e-8
            ax.plot(s,g,color=col,label=f'Slot {j+1}',lw=1.6)
        ax.set_ylim(.3,1.06);ax.set_title(r'$\sigma=$'+f'{sd:.3f}');ax.set_xlabel('Singular value')
        ax.legend(frameon=False,loc='lower right',ncol=1,fontsize=7.3,handlelength=1.2)
    axes[0].set_ylabel('Gain');save(f,'spectrum')
def risk():
    f,a=pl.subplots(figsize=(4.7,1.85))
    d=list(csv.DictReader((T/'diagnostics.csv').open()))
    grid(a,'both');a.axvline(0,color=grey,lw=.7);a.axhline(0,color=grey,lw=.7)
    x=np.linspace(-.08,.54,100)
    for (key,label),col,sty in zip(tags,[navy,navy,red,red],['-','--','-','--']):
        t,s=key.split('_');v=[r for r in d if r['domain']==t and r['sigma']==s and r['method']=='loop']
        w,c=np.array([[float(r['weight']),float(r['cross'])/float(r['before'])] for r in v]).mean(0)
        g=-c/(2*w);a.plot(x,100*(x*x*w+x*c),sty,c=col,label=label)
        a.plot(g,100*(g*g*w+g*c),'o',ms=3.6,c=col)
    a.set_ylabel('Relative MSE change (%)');a.set_xlabel('Common extra gain')
    a.legend(fontsize=7.1,frameon=False,ncol=2,loc='upper left',columnspacing=.8,handlelength=1.4)
    save(f,'risk')
def gallery(name,keys,methods):
    # Repository figures use scores alone, with no raster data or embedded examples.
    raw=list(csv.DictReader((T/'scores.csv').open(encoding='utf8')))
    lookup={(r['domain']+'_'+r['index']+'_'+r['sigma'],r['method']):r for r in raw}
    f,ax=pl.subplots(1,2,figsize=(5.15,1.65),gridspec_kw={'wspace':.16})
    rows=[];labels=[];cols=[]
    for k in keys:
        t,i,s=k.split('_')
        for h,title,c in methods:
            r=lookup[(k,h)];rows.append((float(r['psnr']),float(r['lpips'])))
            labels.append(('Cat ' if t=='cat' else 'Room ')+i+'   '+title);cols.append(c)
    y=np.arange(len(rows))[::-1]
    for j,a in enumerate(ax):
        v=np.array(rows)[:,j];dx=max(.002,float(np.ptp(v)))
        grid(a);a.set_title(['PSNR (dB)   ↑','LPIPS   ↓'][j])
        a.set_xlim(v.min()-.10*dx,v.max()+.58*dx);a.set_ylim(-.55,len(rows)-.45)
        a.scatter(v,y,color=cols,s=19,zorder=3)
        a.set_yticks(y,labels if j==0 else ['']*len(y));a.tick_params(axis='y',length=0)
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.xaxis.set_major_formatter(FormatStrFormatter('%.1f' if not j else '%.2f'))
        for x,u in zip(v,y):a.text(x+.06*dx,u,f'{x:.3f}' if not j else f'{x:.4f}',va='center',fontsize=7.0)
        a.axhline(len(methods)-.5,color=grey,lw=.6)
    save(f,name)
def inputs():
    f,a=pl.subplots(figsize=(5.,.92));a.set_xlim(0,5);a.set_ylim(0,.92);a.axis('off')
    for x,w,c,t in [(0.02,1.33,navy,'Noisy RGB\n64 × 64'),(1.66,1.68,teal,'Four network calls\nKnown noise level'),(3.65,1.33,navy,'RGB estimate\n256 × 256')]:
        a.add_patch(FancyBboxPatch((x,.12),w,.67,boxstyle='round,pad=.012,rounding_size=.04',fc=ice,ec=c,lw=.8))
        a.text(x+w/2,.46,t,ha='center',va='center',color=c,fontsize=8.5)
    for x in [1.35,3.34]:a.add_patch(FancyArrowPatch((x,.46),(x+.31,.46),arrowstyle='-|>',mutation_scale=10,color=navy,lw=1))
    save(f,'intro')
if __name__=='__main__':
    architecture();forest();decomposition();scatter();calibrate();spectrum();risk();inputs()
    two=[('delta','CM4IR',navy),('loop','A1',teal)]
    three=two+[('loop_adapt','A1 + fit',red)]
    gallery('safe',['cat_236_50','bed_278_50'],two)
    gallery('main',['cat_268_25','bed_61_25'],three)
    gallery('failure',['cat_118_50','bed_278_50'],three)
