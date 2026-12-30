"""EP006 manifest preflight and paired final scorer. Python 3.10+, standard library."""
import csv, json, hashlib, sys, random, math
from pathlib import Path
from collections import Counter, defaultdict

LABELS = ('healthy','engine_knock','misfire')
DIGEST = '348880708e7aa362a291406c9be74f13fc7fa424c3862a751988e2667d50a9da'

def check(ok, message):
    if not ok:
        raise ValueError(message)

def rows(path):
    with open(path, encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def audit(path):
    check(hashlib.sha256(Path(path).read_bytes()).hexdigest()==DIGEST, 'Manifest changed. Reconcile revision before scoring.')
    data=rows(path)
    check(len({r['file_name'] for r in data})==len(data)==1067,'Duplicate file or unexpected count')
    groups=defaultdict(set)
    counts=Counter()
    for r in data:
        for col in ('group','sha256','source_recording','knock_source'):
            if r[col]: groups[col,r[col]].add(r['split'])
        if r['synthetic']=='False': counts[r['split']+'/'+r['label']]+=1
    check(all(len(v)==1 for v in groups.values()),'Cross-split reuse')
    return data,dict(counts)

def score(y,p):
    matrix=[[0]*3 for _ in LABELS]
    for a,b in zip(y,p,strict=True): matrix[a][b]+=1
    metrics=[]
    for i in range(3):
        tp=matrix[i][i]; n=sum(matrix[i]); pred=sum(row[i] for row in matrix)
        metrics.append(dict(precision=tp/max(1,pred),recall=tp/max(1,n),f1=2*tp/max(1,n+pred),support=n))
    return dict(macro_f1=sum(m['f1'] for m in metrics)/3, by_label=dict(zip(LABELS,metrics)),actual_rows=matrix)

def medal(b,c):
    if c<=b:return 'No medal'
    for t,name in [(0.95,'Platinum'),(.90,'Gold'),(.85,'Silver'),(.75,'Bronze')]:
        if c>=t:return name
    return 'No medal'

def predictions(path,ids):
    out={}
    for r in rows(path):
        k=r['file_name']
        check(k not in out,'Duplicate prediction')
        v=[float(r[label]) for label in LABELS]
        check(all(math.isfinite(x) and 0<=x<=1 for x in v) and abs(sum(v)-1)<1e-4,'Invalid probabilities')
        out[k]=max(range(3),key=v.__getitem__)
    check(set(out)==set(ids),'Prediction files must cover exactly the 111 non-synthetic test clips')
    return [out[k] for k in ids]

def final(data,base,candidate):
    items=[r for r in data if r['split']=='test' and r['synthetic']=='False']
    ids=[r['file_name'] for r in items]
    y=[LABELS.index(r['label']) for r in items]
    check([y.count(i) for i in range(3)]==[53,42,16],'Wrong subset')
    b=predictions(base,ids); c=predictions(candidate,ids)
    sb,sc=score(y,b),score(y,c)
    group=defaultdict(list)
    for i,r in enumerate(items):group[r['group']].append(i)
    rng=random.Random(606); samples=[]; blocks=list(group.values())
    for _ in range(5000):
        idx=[i for g in rng.choices(blocks,k=len(blocks)) for i in g]
        yy=[y[i] for i in idx]
        if len(set(yy))<3:continue
        def f(p):return score(yy,[p[i] for i in idx])['macro_f1']
        samples.append(f(c)-f(b))
    samples.sort()
    bb,cc=sb['macro_f1'],sc['macro_f1']
    return dict(label_order=LABELS,baseline=sb,candidate=sc,delta=cc-bb,
                paired_group_ci95=[samples[int(q*(len(samples)-1))] for q in (.025,.975)],
                valid_bootstraps=len(samples),provisional_medal=medal(bb,cc))

if __name__=='__main__':
    if len(sys.argv) not in (2,4):sys.exit('python benchmark.py manifest.csv [baseline.csv candidate.csv]')
    data,counts=audit(sys.argv[1])
    result=counts if len(sys.argv)==2 else final(data,*sys.argv[2:])
    print(json.dumps(result,indent=2))
