import json,glob,subprocess,itertools,os
# pick best hyper-parameter per (dataset, method) on mean validation accuracy of development seed 0
best={}
for f in glob.glob('results/*_s0_*.json'):
    r=json.load(open(f))
    if r['method']=='camp': continue
    k=(r['dataset'],r['method'])
    if r['dataset']=='keyboard' and r['hp'].get('R')==100: continue
    if k not in best or r['val_acc']>best[k][0]: best[k]=(r['val_acc'],r['hp'])
json.dump({f'{a}|{b}':v for (a,b),v in best.items()},open('results/selected_hp.json','w'),indent=1)
jobs=[]
for seed in [1,2,3,4,5]:
    for d in ['health','recsys','keyboard']:
        for m in ['local','fedavg','fedavg_ft','perfedavg','pfedme','ditto','fedrep','fedala']:
            hp=best[(d,m)][1]
            jobs.append(f"{d} {m} {seed} "+" ".join(f"{k}={v}" for k,v in hp.items()))
        jobs.append(f"{d} camp {seed}")
        jobs.append(f"{d} camp {seed} kappa=0.0 ablate=0")
open('final.txt','w').write("\n".join(j.strip() for j in jobs)+"\n")
print(len(jobs)); print(best)
