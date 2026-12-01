# Structured truths: no death (D0), no switching (S0), mirror roles (M)

Report section 13 (`report_exact_gw/report.pdf`). How the weak directions and inference change
when the truth has structure, fitted with the standard 12-probability model and with the true
structure built in.

## Datasets (from the 9 XG2 truths, `scripts/death_free/dfcommon.py`)

| kind | truth | constrained model |
|---|---|---|
| D0 | A.death = B.death = 0, rows rescaled (no extinction: every clone detected) | `nodeath` (death fixed 0, 8 directions) |
| S0 | A.to_B = B.to_A = 0, rows rescaled (T1/T2/T4: B terminal) | `noswitch` (8 directions) |
| M | B row = mirror of A row (labels swapped); T1-T3 coincide -> 7 truths | `tied` (5 directions) |

Data: misspecification-study simulator, 512 detected clones per generation 4/6/8/10, A
founders, rng `[truth index, seed, 0]` (paired with the original truths' base datasets 0-9).

## Scripts

- `fisher.py` - prior-whitened Fisher information (weak-direction study code), settings
  original / standard model / constrained model; 1/lambda spectra, B->A sd and all-12 total
  variance at n = 512, n_half along the parent swaps, average-cell changes and B-row
  contrasts. Tables `tables/fisher_{summary,n_half}_<kind>.csv`, figures `figures/fisher_<kind>.png`.
- `run.py` - multistart MLE (datasets 0-9, both models) and NUTS (dataset 0; the tied model
  has no NUTS: the law cannot tie rows). Results `results/exact_gw/death_free/{mle,nuts}/`.
- `queue.sh` (D0), `queue_s0_m.sh` (S0, M) - local job queues.
- `analyse.py` - MLE / NUTS summaries against the original truths (misspecification base fits);
  tables `tables/{mle_runs,mle_summary,nuts_runs}_<kind>.csv`, figures `figures/sim_<kind>.png`.

## Main results (MLE, 10 datasets; Fisher at 512 clones per endpoint)

- D0: death found ~0 by the standard model (exactly 0 in 20-80% of fits); the "B switches back
  vs B dies" ridge disappears; T1-T4 B->A RMSE 0.07-0.27 -> 0.04-0.07 (0.03-0.05 death fixed);
  all-12 error halves; P truths gain less (faster growth weakens the parent swaps) but all
  improve in simulation.
- S0: where B never divides, B is terminal and everything is easy (weakest direction 20-54
  clones per endpoint); where B divides the parent swaps get harder (P1 1.8k -> 8.2k).
- M: hardest case for the standard model (P1 weakest direction 57k clones per endpoint, 70% of
  B->A fits on the far branch; all-12 error larger than for the original truths); tying B to A
  removes the mixed-division, death and division swaps and halves the all-12 error.
- NUTS: dataset 0 per setting. The first runs (`nuts/`; 4 x 500 draws: the stopping rule
  was not passed to `run()`) mixed poorly in 24 of 52 cases (rank R-hat > 1.05 or bulk ESS
  < 100): chains in a local mode (D0 T2, 14 nats below the main mode) or spread along a ridge.
  Rerun with `run.py nuts --strong` (`queue_rerun.sh`; `STRONG`: tempered-SMC start
  resampled by mass, brow+probit, target acceptance 0.9, sampler seed 1, stopping rule
  R-hat 1.01 / ESS 400 / 200, <= 2000 draws per chain) into `nuts_rerun/`: all 24 R-hat
  <= 1.05 and ESS >= 100, 22 meet the full targets (M T1 1.014, M T5 1.043 at the cap).
  `analyse.py` uses a rerun where one exists. `audit_reruns.py` compares the best
  log-likelihood reached by the first run's and the rerun's chains (table
  `tables/rerun_audit.json`): every death_free rerun reached the first run's best region
  (within 1.4 nats); in the misspecification study the SMC start missed a very peaked mode
  twice (HET10 T3 / P2, 55 / 267 nats), so those two were rerun with L-BFGS starts. For M the well-mixed posterior means are
  further from the truth over all 12 (T1 0.026 -> 0.062, T5 0.064 -> 0.120): the first runs'
  chains had stayed near their starts.
- Truths at 0 (deaths in D0, B->A in S0) can never be inside a central 90% interval, which
  lowers the reported coverage.
