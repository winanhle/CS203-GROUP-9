"""Post hoc finite-pair target-sensitivity check. No neural calls or pixel access."""
import csv
import json
import hashlib
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis'
def read(f):
    return json.loads(f.read_text(encoding='utf-8'))

def process(split):
    folder = ROOT / 'records' / split
    audit = read(OUT / f'{split}_audit.json')
    rows = []
    for filename, checksum in sorted(audit['hashes'].items()):
        f = folder / filename
        assert hashlib.sha256(f.read_bytes()).hexdigest() == checksum
        record = read(f)
        tag, i, op, sigma, draw, solver = record['case']
        for test in ['shared','flip','matched']:
            if test not in record:
                continue
            pre = record[test]['initial']
            out = record[test]['final']
            # These energies and dot products are in [0,1] intensity coordinates.
            odd, even, w, mid = out['odd'], out['even'], math.sqrt(out['interaction']), math.sqrt(out['center'])
            assert min(w,mid,abs(odd)) > 0  # observed records have no degenerate case
            assert abs(out['C'] - odd - even) < 1e-10
            assert abs(sum(out['mse'])/4 - mid**2 - out['carry'] - out['direct'] - w**2) < 1e-10
            assert abs(even) <= 4*mid*w+1e-12
            rstar = abs(odd)/(4*w)
            # The ball has an ORACLE radius here. The clean target is used only for evaluation.
            robust = mid < rstar
            assert not robust or odd*out['C']>0
            rows.append(dict(split=split,image=tag+str(i),draw=draw,op=op,solver=solver,probe=test,
                             radius=rstar,oracle_center_error=mid,ratio=rstar/mid,
                             input_agrees=int(pre['C']*out['C']>0),odd_agrees=int(odd*out['C']>0),
                             same_direction=int(even*odd>0),all_directions=int(robust),
                             lower=odd-4*mid*w,upper=odd+4*mid*w))
    assert len(rows)==audit['crossings']
    return rows

def counts(rows):
    ids = sorted({r['image'] for r in rows})
    per = [all(r['all_directions'] for r in rows if r['image']==i) for i in ids]
    return dict(images=len(ids),pairs=len(rows),input_matches=sum(r['input_agrees'] for r in rows),
                odd_matches=sum(r['odd_agrees'] for r in rows),reinforced=sum(r['same_direction'] for r in rows),
                median_ratio=statistics.median(r['ratio'] for r in rows),covered_pairs=sum(r['all_directions'] for r in rows),
                covered_images=sum(per))

def main():
    panels={k:process(k) for k in ['dev','confirm']}
    data=panels['dev']+panels['confirm']
    with (OUT/'target_pairs.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    report={}
    for key,rows in panels.items():
        report[key]={'pooled':counts(rows)}
        for name in sorted({(r['op'],r['solver'],r['probe']) for r in rows}):
            result=counts([r for r in rows if (r['op'],r['solver'],r['probe'])==name])
            report[key]['_'.join(name)]=result
        print(key, report[key]['pooled'])
    (OUT/'target_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    tab=[r'\begin{center}\small\setlength{\tabcolsep}{6pt}\begin{tabular}{@{}lrrrr@{}}\toprule',
         r'Setting & Median $r_*/r_0$ & Reinforced & Pairs & Images\\ \midrule']
    for key,name in [('sr_cm_shared','SR / CM4IR'),('sr_cm_flip','SR / exchanged'),('sr_pnp_shared','SR / PnP-CM'),
                     ('sr_dp_shared','SR / DPIR-4'),('blur_cm_shared','Blur / CM4IR'),('sr_cm_matched','SR / CM matched'),
                     ('sr_pnp_matched','SR / PnP matched')]:
        v=report['confirm'][key]
        assert v['pairs']==36 and v['images']==32
        tab.append(name+' & {median_ratio:.2f} & {reinforced}/36 & {covered_pairs}/36 & {covered_images}/32'.format(**v)+r'\\')
    tab.append(r'\bottomrule\end{tabular}\end{center}')
    (ROOT/'paper/target_table.tex').write_text('\n'.join(tab)+'\n',encoding='utf-8')
if __name__=='__main__':
    main()
