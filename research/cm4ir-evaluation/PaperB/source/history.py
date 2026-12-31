"""Read-only audit. No originals, including archived verification reports, are rewritten."""
import sys,csv,json,hashlib,runpy,os,zipfile,collections,re
from pathlib import Path
B=Path(sys.argv[1]).resolve()
A=B/'00_Research_Preservation'
here=Path(__file__).resolve().parents[1]/'records'
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def dump(n,x): (here/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
ids=rows(A/'EVIDENCE_INDEX.csv')
reg=rows(A/'EXPERIMENT_HISTORY.csv')
idx=rows(A/'FILE_INVENTORY.csv')
counts=collections.Counter()
nfile=collections.Counter()
for root,ds,fs in os.walk(B,followlinks=False):
    for f in fs: nfile[Path(root).relative_to(B).parts[0] if root!=str(B) else 'root']+=1
    ds[:]=[d for d in ds if not os.path.isjunction(Path(root)/d)]
for row in idx: counts[row['location_status']]+=1
history=dict(evidence=sorted({r['claim_id'] for r in ids}),entries=len(reg),registry=dict(collections.Counter(x['source'] for x in reg)),files_indexed=len(idx),status=dict(counts),folder_counts_excluding_junctions=dict(nfile))
print(history,flush=True)
digest={}
bad=[]
for l in (A/'PACKAGE_SHA256.txt').read_text(encoding='utf8').strip().splitlines():
    h,f=l.split('  ',1)
    if not (A/f).is_file() or sha((A/f).read_bytes())!=h:bad.append(f)
    digest[f]=h
history.update(hashes=len(digest),mismatches=bad)
z=B/'00_Research_Preservation_v1.0.zip'
history['zip_verified']=sha(z.read_bytes())==Path(str(z)+'.sha256').read_text(encoding='utf-8-sig').split()[0]
print('Archive',len(digest),len(bad),history['zip_verified'],flush=True)
docs={}; unseen=[]
for area in ('00_Research_Preservation','01_Supervisor_Consultation','outputs','research','work','tmp'):
    for root,ds,fs in os.walk(B/area):
        ds[:]=[d for d in ds if d not in ['.git','deps','__pycache__'] and not os.path.isjunction(Path(root)/d)]
        for name in fs:
            p=Path(root)/name
            if p.suffix.lower() not in ('.md','.tex','.py','.jsonl','.rst','.csv','.yml','.yaml','.json','.txt'): continue
            if p.name=='PACKAGE_SHA256.txt': continue
            raw=p.read_bytes()
            h=sha(raw)
            counts[p.suffix]+=1
            if h in docs:continue
            s=raw.decode('utf-8-sig',errors='replace')
            docs[h]=dict(path=p.relative_to(B).as_posix(),chars=len(s),lines=len(s.splitlines()),paperB=len(re.findall(r'\bpaper[ _-]?B\b',s,re.I)),sections=[line[:140] for line in s.splitlines() if line.startswith(('# ','## '))][:40] if p.suffix=='.md' else [])
            if p.suffix=='.md' and docs[h]['paperB']:unseen.append(docs[h]['path'])
history['unique_texts']=len(docs)
history['text_counts']={k:v for k,v in counts.items() if k.startswith('.')}
history['PaperB_in_md']=unseen
dump('history.json',history)
print('Paper B references:',unseen,flush=True)
if bad:raise ValueError('Snapshot has changed')
src=runpy.run_path(str(A/'audit_evidence.py'),run_name='historical_read_only')
x={k:src[k]() for k in ('feedback','course','landscape')}
history['matched_reaggregation']=x==json.loads((A/'VERIFICATION_RESULTS.json').read_text())
dump('history.json',history)
dump('reaggregation.json',x)
print('Matched',history['matched_reaggregation'],x['landscape'],flush=True)

