#!/usr/bin/env python3
"""Aggregate a grid tag into per-(regime,host,method) mean±std over seeds."""
import json, glob, sys, collections, statistics as st
TAG = sys.argv[1] if len(sys.argv)>1 else "fullgrid_main"
acc = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(f"experiments/runs/{TAG}/*/run.json"):
    d=json.load(open(f)); m=d.get("metrics",{})
    k=(d["regime"],d["host"],d["method"])
    for fld in ["recall_mean","slo_attainment","latency_mean_ms","slo_mean_ms"]:
        v=m.get(fld)
        if v is not None: acc[k][fld].append(float(v))
def ms(xs): 
    if not xs: return "  -  "
    return f"{st.mean(xs):.3f}" + (f"±{st.pstdev(xs):.3f}" if len(xs)>1 else "")
METH=["static_best","faiss_auto","random_pareto","cluster_oracle","temporal_oracle","compass"]
for host in ["faiss_hnsw","pgvector_hnsw"]:
    print(f"\n===== {host} =====  (recall | attain, mean±std over seeds)")
    print(f"{'regime':<11}{'method':<16}{'recall':>14}{'attain':>14}{'#seed':>6}")
    for reg in ["static","drift","multiclass","growth"]:
        for me in METH:
            k=(reg,host,me)
            if k not in acc: continue
            r=acc[k]; n=len(r.get('recall_mean',[]))
            print(f"{reg:<11}{me:<16}{ms(r.get('recall_mean',[])):>14}{ms(r.get('slo_attainment',[])):>14}{n:>6}")
        if (reg,host,'compass') in acc: print()
# headline: per non-stationary regime, compass attain vs static_best attain
print("\n=== HEADLINE: 非平稳regime attain对比 (compass vs static_best, 越高越好) ===")
for host in ["faiss_hnsw","pgvector_hnsw"]:
    for reg in ["drift","multiclass"]:
        c=acc.get((reg,host,'compass'),{}).get('slo_attainment',[])
        s=acc.get((reg,host,'static_best'),{}).get('slo_attainment',[])
        o=acc.get((reg,host,'temporal_oracle'),{}).get('slo_attainment',[])
        if c and s: print(f"  {host:<14}{reg:<11} compass={ms(c)}  static={ms(s)}  oracle={ms(o)}")
