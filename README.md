# Compass

**Online vector-index tuning under non-stationary latency SLOs for retrieval-augmented generation.**

Compass is a drop-in wrapper that sits outside any host approximate-nearest-neighbor (ANN)
index and tunes its search width online, from query feedback alone, with no offline training
and no modification to the host library. It is built for retrieval-augmented generation (RAG)
serving, where the latency budget moves with load and the corpus keeps growing, so a single
fixed operating point cannot stay both within budget and accurate.

This repository is the code-and-data supplement to our paper (under review). It contains the
full method implementation, the baselines and workload generators, the measured results behind
every table and figure, and the scripts that produced them.

## What Compass does

The wrapper runs four stages over the live query stream:

1. **Online semantic clustering** of queries with streaming `k`-means + lightweight coresets,
   reusing the embedding model the RAG pipeline already runs.
2. **Per-cluster Pareto-frontier tracking** of the recall–latency trade-off with a
   Gaussian-process contextual bandit whose acquisition is Pareto hypervolume improvement.
3. **SLO-projected arm selection under a recall floor**: at query time it returns the
   recall-maximizing search width whose predicted latency (inflated by a learned posterior
   margin) stays within the latency SLO, never operating below a recall floor.
4. **Growth-triggered warm partial rebuild** that reindexes only the affected clusters while
   serving continues.

It wraps FAISS and pgvector HNSW hosts through a uniform adapter, without touching the host
library source.

## Headline result

On BEIR, across four workload regimes (static, drift, growth, multi-class) and two HNSW hosts
(FAISS, pgvector), under a **time-varying latency SLO**:

- Fixed configurations and even offline per-cluster / temporal oracles fall to an
  SLO-attainment as low as **0.40** once the budget is non-stationary.
- The offline temporal oracle, which has seen the workload time profile, **collapses under
  corpus growth** (attainment 0.40 / 0.58) as its schedule goes stale against the enlarging index.
- Online **Compass holds 0.73–0.98 SLO-attainment** at recall competitive with the strongest
  budget-meeting baseline. An ablation shows the recall floor is what converts per-cluster
  tuning into reliable attainment, lifting it by up to **0.23** at near-unchanged recall.

All numbers are three-seed means; the raw measured grid is in [`results/main_results.json`](results/main_results.json).

## Repository layout

```
experiments/
  compass/        Compass framework: clustering, GP Pareto bandit, SLO selector, rebuild, wrapper
  hosts/          Host adapters: pgvector, FAISS HNSW / IVFPQ, DiskANN
  baselines/      Static-best, FAISS-auto, Random-Pareto, Cluster-Oracle, Temporal-Oracle, AdaIVF, RaBitQ, LeanVec, ...
  workloads/      static / drift / growth / multi-class regime generators
  datasets/       BEIR loaders
  analysis/       main-table / ablation / sensitivity / pareto plotting
  config.py       knobs: recall floor, SLO sigma, warmup, seeds, bands
  run_compass.py  experiment driver (supports --smoke for a CPU dry run)
  sync_results.py aggregate per-run JSON into results/*.json
scripts/          runbook: full grid, growth grid, validation grid, tiered runs, judge launch,
                  figure/table generation (build_paper_assets.py), decision-attainment analyzer
results/          measured 3-seed grid + recall-floor ablation + decision-attainment (provenance-tagged)
figures/          paper figures, regenerable from results/
```

## Setup

Compass evaluates against real ANN hosts. You need:

- Python 3.10+, then `pip install -r experiments/requirements.txt`
- **pgvector**: PostgreSQL 16 with the `pgvector` extension; point the adapter at it with the
  standard `PGHOST` / `PGPORT` / `PGDATABASE` / `PGUSER` / `PGPASSWORD` environment variables.
- **FAISS**: `faiss-cpu` works for evaluation; `faiss-gpu` is optional for larger grids.
- A BEIR subset (downloaded by the dataset loader) and a sentence embedding model
  (BGE-large-en-v1.5 by default).

Scripts honor `COMPASS_ROOT` (repo root) and `COMPASS_DATA_ROOT` (cache / runtime tree); both
default to the working directory if unset.

## Reproducing

A quick CPU dry run that exercises every method end to end without a real DBMS:

```bash
cd experiments
python run_compass.py --regime static --dataset beir --smoke
```

A full host run for one regime (real pgvector / FAISS required):

```bash
cd experiments
python run_compass.py --regime drift --dataset beir
python sync_results.py          # aggregate runs/ into ../results/*.json
```

The end-to-end grids that produced the paper tables live under [`scripts/`](scripts/)
(`fullgrid.sh`, `growthgrid.sh`, `valgrid.sh`, tiered `run_tier*.sh`). They are written for a
GPU host but are path-agnostic; set `COMPASS_ROOT` and a Python environment first.

Regenerate every table and figure from the measured results:

```bash
python scripts/build_paper_assets.py
# writes figures/regime_pareto.pdf and results/tables/*.tex from results/main_results.json
```

## Data provenance

Every reported number is measured (`source: "measured"` in the JSON). The recall-floor
ablation compares the final floor-on grid against an earlier floor-off run of the same code;
both, with their provenance, are recorded in [`results/floor_ablation.json`](results/floor_ablation.json).
The contention-robust decision-attainment metric is computed from per-query arm logs by
[`scripts/decision_attainment.py`](scripts/decision_attainment.py) and stored in
[`results/decision_attainment.json`](results/decision_attainment.json).

## Citation

See [`CITATION.cff`](CITATION.cff). The paper is under review; this notice will be updated with
the full reference on acceptance.

## License

[MIT](LICENSE).
