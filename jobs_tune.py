D={'keyboard':(300,20,10,99),'health':(100,20,10,36),'recsys':(100,10,50,691)}
grid={'local':lambda d:[f"T={int(t)}" for t in [0.5*D[d][0]*D[d][1]*D[d][2]/D[d][3]*x for x in (1,2,4)]],
 'fedavg':lambda d:[""],'fedavg_ft':lambda d:["F=5","F=20","F=50"],'perfedavg':lambda d:["F=1","F=5","F=20"],
 'pfedme':lambda d:["lam=1.0","lam=15.0"],'ditto':lambda d:["lam=0.01","lam=0.1","lam=1.0"],
 'fedrep':lambda d:["Eh=5","Eh=10","Eh=30"],'fedala':lambda d:["eta_ala=0.1","eta_ala=1.0"]}
for d in ['keyboard','health','recsys']:
    for m,g in grid.items():
        for a in g(d): print(f"{d} {m} 0 {a}".strip())
