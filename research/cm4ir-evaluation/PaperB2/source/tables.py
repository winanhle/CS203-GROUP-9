"""Produce LaTeX tables directly from the image-wise estimates. No inference."""
from readout import *
D=P/'paper'
def tex(f,lines):
    (D/(f+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')
def tab(f,spec,titles,rows):
    tex(f,[r'\begin{center}\small\setlength{\tabcolsep}{5pt}\begin{tabular}{@{}'+spec+r'@{}}\toprule',
           ' & '.join(titles)+r'\\ \midrule',*[' & '.join(map(str,row))+r'\\' for row in rows],
           r'\bottomrule\end{tabular}\end{center}'])
def num(x,n=1):return f'${x:+.{n}f}$'
def ci(x,n=1):return f'${x[0]:+.{n}f}' +r'\;['+f'{x[1]:.{n}f},{x[2]:.{n}f}]$'
def output():
    dev=read(O/'dev_summary.json');confirm=read(O/'confirm_summary.json')
    dec=read(O/'decision.json')
    sp={'cm':'CM4IR','pnp':'PnP-CM','dp':'DPIR-4'}
    rows=[]
    for k in ['sr','blur']:
        for m,v in sp.items():
            z=dev[k+'_'+m+'_shared'];u=dev[k+'_'+m+'_matched']
            rows.append(['SR' if k=='sr' else 'Blur',v,num(z['inputC'][0]),num(z['C'][0]),ci(z['psnr'],3),num(u['C'][0])])
    tab('dev','llrrrr',['Task','Solver',r'$\Cin$',r'$\Cout$',r'$\Delta_{\rm dB}$ [95\% interval]',r'Matched $\Cout$'],rows)
    names={'sr_cm_shared':'SR / CM4IR','sr_cm_flip':'SR / exchanged','sr_pnp_shared':'SR / PnP-CM','sr_dp_shared':'SR / DPIR-4','blur_cm_shared':'Blur / CM4IR','sr_cm_matched':'SR / CM matched','sr_pnp_matched':'SR / PnP matched'}
    def v(k,f):return confirm[k][f][0]
    tab('test','lrrr',['Setting',r'$\Cin$',r'$\Cout$ [95\% interval]',r'$\Delta_{\rm dB}$ [95\% interval]'],
        [[lab,num(v(k,'inputC')),ci(confirm[k]['C']),ci(confirm[k]['psnr'],3)] for k,lab in names.items()])
    tab('scores','lrrrrrr',['Setting','Odd','Even',r'$\Delta$SSIM',r'$\Delta$LPIPS',r'$\Delta$RMSE',r'$C<0$'],
        [[lab,num(v(k,'odd')),num(v(k,'even')),num(v(k,'ssim'),4),num(v(k,'lpips'),4),num(v(k,'clean_rmse')*1000,3),str(confirm[k]['negative'])+'/32'] for k,lab in names.items()])
    rows=[]
    for key,z in dec['secondary'].items():
        k,field=key.rsplit('_',1)
        rows.append([names[k],r'$\Delta_{\rm dB}$' if field=='psnr' else r'$\Cout$',ci(z['interval'],3 if field=='psnr' else 1),'Met' if z['passed'] else 'Missed'])
    tab('adjust','llrl',['Secondary contrast','Scale',r'Mean [adjusted interval]','Rule'],rows)
    rot=pd.read_csv(O/'rotation_means.csv').set_index(['solver','test'])
    tab('stress','lrrrrr',['Solver',r'$R(0)$',r'$R(1/2)$',r'$R(1)$','Midpoint error','Relative error'],
        [[sp[m],*[f'{z["final_"+f]:.2f}' for f in ['at0','mid','at1']],num(z.final_dev,4),f'{abs(z.final_dev/z.final_gap)*100:.2f}'+r'\%'] for (m,cond),z in rot.iterrows() if cond=='base'])
    tab('vary','lrrrr',['Solver','Lower','Selected','Higher','No feedback'],
        [[sp[m],*[num(rot.loc[(m,c),'final'],2) for c in ['low','base','high']],num(rot.loc[(m,'mute'),'final'],2) if m=='cm' else '---'] for m in ['cm','pnp']])
    macros={'mainD':num(v('sr_cm_shared','psnr'),3),'pnpD':num(v('sr_pnp_shared','psnr'),3),'flipD':num(v('sr_cm_flip','psnr'),3),
            'dRange':r'$\mathrm{'+f'{dec["loo_psnr"][0]:.3f}' +r'}$ to $'+f'{dec["loo_psnr"][1]:.3f}$',
            'numPos':str(dec['D_positive']),'minutes':str(round(sum(read(O/(k+'_audit.json'))['seconds'] for k in ['dev','confirm','rotation'])/60,1))}
    tex('numbers',[r'\newcommand{\%s}{%s}'%(k,x) for k,x in macros.items()])
if __name__=='__main__':output()

