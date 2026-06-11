# Compass Experiments

Experiment code for the ICDE 2027 R1 submission *Compass: Workload-Adaptive
Vector Index Tuning via Online Pareto-Frontier Tracking with Cross-Tenant
Transfer for RAG Systems*.

This tree is authored on local WSL and handed off to the the GPU host host, where it is
iterated and run. Nothing here fabricates outcomes. Every experimental number
that reaches the paper is produced by a real run on a real ANN host, written to
`runs/`, aggregated into `results/*.json` with `source="measured"`, and only
then swapped into the paper. See the Iron Laws in
`../design_reference/design_notes.md`.

## Code organization

```
experiments/
  config.py            single source of paths, datasets, hosts, design grids, GLOBAL_SEED
  requirements.txt     the GPU host dependency pins (heavy deps guarded at import in modules)
  run_compass.py       CLI entry point; writes per-run JSON under runs/<tag>/
  sync_results.py      aggregates runs/ -> ../results/*.json (source="measured")

  compass/             the method itself
    interfaces.py      abstract contracts (HostAdapter, Baseline, Workload, Clusterer, Bandit)
    cluster.py         OnlineClusterer: streaming k-means, new-cluster spawn (3.1)
    bandit.py          ParetoBandit: per-cluster GP Pareto-frontier tracking (3.2)
    slo.py             select_arm under the latency SLO projection (3.3)
    rebuild.py         GrowthMonitor + warm partial rebuild scheduling (3.4)
    transfer.py        TransferHub: cross-tenant bandit-prior transfer (3.5.2)
    wrapper.py         Compass: ties the stages into the online decision loop

  hosts/               one adapter per ANN library, all measuring REAL latency
    base.py            HostAdapter re-export
    pgvector_adapter.py    pgvector HNSW / IVFFlat over PostgreSQL 16
    faiss_hnsw_adapter.py  FAISS HNSW
    faiss_ivfpq_adapter.py FAISS IVFPQ
    diskann_adapter.py     DiskANN
    (spann_adapter.py / milvus_adapter.py for the overhead row and footnotes)

  baselines/           one module per comparison method
    base.py            Baseline re-export
    static_best.py     dev-set grid global optimum
    faiss_auto.py      FAISS auto-tune
    adaivf.py rabitq.py leanvec.py vexless.py   external-method baselines
    random_pareto.py   random arm from the Pareto set
    ottertune_gp.py    global GP knob tuning (OtterTune style)
    cluster_oracle.py  post-hoc per-cluster upper bound (proves cluster-discovery necessity)

  workloads/           one module per regime, yielding the query stream
    static.py drift.py growth.py multiclass.py

  datasets/            loaders for MS MARCO / BEIR / NQ / Wiki-RAG (BGE-large encoded)

  analysis/            turns ../results/*.json into paper artifacts
    main_table.py ablation.py sensitivity.py recovery_plot.py
```

## Interfaces contract (summary)

Authoritative signatures live in `compass/interfaces.py` and `config.py`. Read
them before writing any leaf module. All modules import shared constants from
`experiments.config` and seed every random source with `config.GLOBAL_SEED`.

- `HostAdapter` (`hosts/base.py`): `build(vectors, build_params)`,
  `search(q, theta, k) -> SearchResult(ids, dists, latency_ms)`,
  `param_space() -> dict`, optional `partial_rebuild(affected_ids)` and
  `add(vectors)`. Adapters MUST measure real latency from the real library;
  synthetic latency is forbidden.
- `Baseline` (`baselines/base.py`): `name`, `fit(host, dev)`,
  `choose(query, ctx) -> theta`.
- `Workload` (`workloads/base.py`): iterator yielding `QueryItem(qid, vec,
  gold_ids, meta)`; `growth_events()` yields ingest batches for the growth
  regime, empty otherwise.
- `compass.cluster.OnlineClusterer`: `assign(e) -> c`, `update(e)`,
  `maybe_spawn() -> new_id | None`, `stats()`.
- `compass.bandit.ParetoBandit`: `pareto_arms()`, `posterior(theta) ->
  (r_mean, r_sd, l_mean, l_sd)`, `update(theta, recall, latency_ms)`,
  `n_obs()`, plus `set_prior(mean_map)` and `export_posterior_mean()` for
  cross-tenant transfer.
- `compass.slo.select_arm(bandit, L_slo) -> theta`.
- `compass.rebuild.GrowthMonitor`: `observe(stats) -> bool`, `schedule(...)`.
- `compass.transfer.TransferHub`: `fingerprint(tenant)`,
  `pick_donors(fp, k=3)`, `transfer_prior(donor_bandit, receiver_bandit)`,
  `safeguard(...)`.
- `compass.wrapper.Compass`: `query(q_t) -> (topk, audit)`; `--mode {gold,
  llm_judge}`.

Heavy imports (faiss, psycopg, torch, GPy, gpytorch, matplotlib, datasets,
sentence-transformers) are guarded so every module imports even when those deps
are absent. That keeps the smoke path and CI lint runnable with only the light
stack.

## Run smoke locally

The smoke tier proves the pipeline end to end on a tiny synthetic in-memory set.
It needs only the light stack: `numpy`, `faiss-cpu`, `scikit-learn` (no
PostgreSQL, no torch, no GPU).

```bash
python -m pip install numpy faiss-cpu scikit-learn
cd experiments
python run_compass.py --regime static --dataset msmarco --host faiss_hnsw \
       --baseline static_best --tier 0 --smoke --seed 13 --out runs/smoke/
```

The `--smoke` flag uses a small synthetic vector set built in memory, seeded
with `config.GLOBAL_SEED`, and writes ONLY under `runs/smoke/`. It NEVER writes
to `results/`. Smoke output is for pipeline validation, not for the paper. Real
results come from the the GPU host tiers (Tier 1 headline MVP through Tier 3 extensions;
see `../DESIGN_BRIEF.md` section 10).

## Data flow: runs -> results -> analysis -> paper

```
host run            sync               analysis              paper
--------            ----               --------              -----
runs/<tag>/*.json  ->  sync_results.py  ->  results/*.json  ->  analysis/*.py  ->  paper/figures/*
                       (aggregate,            (source=                              + paper tables
                        provenance-           "measured"
                        check)                only)
                                                  |
                                                  v
                                          tools/fill_numbers.py
                                                  |
                                                  v
                                  paper/sections/*.tex: \np{label} -> \result{value}
```

1. A host run on the the GPU host writes per-run JSON into `runs/<tag>/`. Smoke runs
   write into `runs/smoke/` and stop there.
2. `sync_results.py` aggregates the per-run JSON into `../results/*.json`. Only
   entries that carry real measured values are written, each tagged
   `source="measured"`. Pending sections stay `_status: "pending"`.
3. `analysis/*.py` reads `../results/*.json` and renders the figures and tables
   under `paper/figures/` and into the paper tables.
4. `../tools/fill_numbers.py` reads `../results/*.json`, maps each measured
   value to its `\np{label}` in `paper/sections/*.tex` via a documented
   label-to-json-path table, and (with `--apply`) rewrites the placeholder
   `\np{label}` to `\result{value}`. Without measured results it only lists the
   pending placeholders and never invents a value.

The `\np{label}` macro renders as a loud red token, so any outcome that has not
cleared provenance is impossible to miss in a built PDF.
