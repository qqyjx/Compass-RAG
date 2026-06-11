#!/usr/bin/env python3
"""Contention-robust DECISION-attainment from per-query arm logs (perq.json).

For each cell, score whether the method's CHOSEN arm SHOULD meet the SLO using a
stable per-(host,ef) NOMINAL latency (median of all measured latencies for that
ef across the whole grid -- robust to co-tenant spikes), independent of when
contention hit. Windowed like the measured metric. Writes decision_attainment.json.
"""
import json, glob, sys, collections, statistics as st
TAGS = sys.argv[1:] or ["fullgrid_main","growthgrid"]
WIN = 20; CAL = 1000  # mirror config.SLO_WINDOWS / CALIBRATION_QUERIES
# 1) build per-(host,ef) nominal latency = median over ALL logged measured lats
lat_by = collections.defaultdict(list)
for tag in TAGS:
    for f in glob.glob(f"experiments/runs/{tag}/*/perq.json"):
        host = "pgvector_hnsw" if "pgvector" in f else "faiss_hnsw"
        for ef, slo, lat in json.load(open(f)):
            if ef is not None: lat_by[(host,ef)].append(lat)
nominal = {k: st.median(v) for k,v in lat_by.items() if v}
# 2) decision-attainment per cell
out = {}
for tag in TAGS:
    for f in glob.glob(f"experiments/runs/{tag}/*/perq.json"):
        cell = f.split("/")[-2]; host = "pgvector_hnsw" if "pgvector" in f else "faiss_hnsw"
        recs = json.load(open(f))
        if not recs: continue
        # window split
        n=len(recs); import numpy as np
        att=0; cnt=0
        for ix in np.array_split(range(n), min(WIN,n)):
            if len(ix)==0: continue
            cnt+=1
            mlat=st.mean([nominal.get((host,recs[i][0]), recs[i][2]) for i in ix])  # nominal latency of chosen arm
            mslo=st.mean([recs[i][1] for i in ix])
            if mlat<=mslo: att+=1
        out[cell]= att/cnt if cnt else None
json.dump(out, open("paper_artifacts/decision_attainment.json","w"), indent=1)
# print summary by (regime,host,method)
agg=collections.defaultdict(list)
for cell,v in out.items():
    p=cell.split("__")  # regime__host__method__seedN
    if len(p)>=3 and v is not None: agg[(p[0],p[1],p[2])].append(v)
print("decision-attainment (争用无关, mean/3seed):")
for k in sorted(agg):
    print(f"  {k[0]:<11}{k[1]:<14}{k[2]:<16} {st.mean(agg[k]):.2f}")
