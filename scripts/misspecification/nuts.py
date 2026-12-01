"""Flat-prior exact NUTS posteriors of the standard model on misspecified datasets.

One dataset (seed 0, the same dataset as the MLE job of that seed) per truth and scenario;
4 chains, adjoint kernel, adaptive stopping (R-hat / ESS targets). Writes per run
``nuts/<scen>/<gt>.json`` (posterior mean, sd, 5/95% quantiles, truth, z, 90% coverage for
the 12 probabilities and the summaries rho, stableA, m_BA, B.div) and ``.npz`` draws.

    uv run python scripts/misspecification/nuts.py --scen MTba2,F70,HET10 --workers 4
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import run as R  # noqa: E402

NUTS_DIR = C.OUT / "nuts"
RERUN_DIR = C.OUT / "nuts_rerun"
#: ``--strong`` settings (as ``death_free/run.py``): tempered-SMC start resampled by
#: posterior mass, brow+probit coordinates, target acceptance 0.9, sampler seed 1, and the
#: stopping rule (R-hat 1.01, bulk / tail ESS 400 / 200, <= 2000 draws per chain) actually
#: passed to ``run()`` (the first runs did not pass it: fixed 300 warmup + 500 draws).
STRONG = {"chains": 4, "max_tree_depth": 8, "target_accept": 0.9, "reparam": "brow+probit",
          "smc": {"enabled": True, "mode": "start", "select": "resample", "imh_components": 3,
                  "warmup": 400, "max_evals": 80000},
          "stop": {"enabled": True, "ess": 400.0, "tail_ess": 200.0, "rhat": 1.01,
                   "max_draws": 2000}}  # fmt: skip


def one(scen: str, gt: str, threads: int, strong: bool = False, no_smc: bool = False) -> tuple:
    from bio_sbi.inference.exact_gw import ExactGW

    t0 = time.perf_counter()
    out = (RERUN_DIR if strong else NUTS_DIR) / scen / f"{gt}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:  # lock: several nuts.py processes may share the job list
        os.close(os.open(out.with_suffix(".lock"), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return scen, gt, 0.0, "locked (running elsewhere)"
    try:
        Ks = R.density_Ks()
        data = R.dataset(scen, gt, 0, Ks)
        lik = C.make_lik(data)
        # reduced run length (budget): 300 warmup, stop at bulk ESS 200 / tail ESS 100 /
        # R-hat 1.01 or 500 draws per chain
        if strong and no_smc:
            # STRONG without the SMC start: chains start at L-BFGS optima of 16 prior draws,
            # only those within 3 nats of the best (the SMC population can miss a very
            # peaked mode, e.g. HET10 T3 / P2 by 55 / 267 nats)
            kw = {k: v for k, v in STRONG.items() if k != "smc"}
            m = ExactGW(kernel="adjoint", threads=threads, init_starts=16, init_tolerance=3.0,
                        warmup=400, draws=500, log_every=0, seed=1, **kw)  # fmt: skip
            theta, diag = m.run(lik, key=("missp", scen, gt, "strong-lbfgs"), stop=m.stop)
        elif strong:
            m = ExactGW(kernel="adjoint", threads=threads, init_starts=8, warmup=400,
                        draws=500, log_every=0, seed=1, **STRONG)  # fmt: skip
            theta, diag = m.run(lik, key=("missp", scen, gt, "strong"), stop=m.stop, smc=m.smc)
        else:
            m = ExactGW(kernel="adjoint", threads=threads, chains=4, init_starts=8, warmup=300,
                        draws=500, log_every=0, seed=0, max_tree_depth=7,
                        stop={"enabled": True, "ess": 200.0, "tail_ess": 100.0,
                              "max_draws": 500})  # fmt: skip
            theta, diag = m.run(lik, key=("missp", scen, gt))
        phys = C.sim().decode(np.asarray(theta))[:, :12]
        Ps = phys.reshape(-1, 2, 6)
        summ = [C.summaries(P) for P in Ps]
        cols = {n: phys[:, i] for i, n in enumerate(C.NAMES)}
        for k in summ[0]:
            cols[k] = np.array([s[k] for s in summ])
        truth = {**C.pdict(C.TRUTHS[gt]), **C.summaries(C.TRUTHS[gt])}
        res = {"scen": scen, "gt": gt, "stats": {},
               "sampler": ({**STRONG, "smc": "off: L-BFGS starts within 3 nats"} if no_smc
                           else STRONG) if strong else "default"}  # fmt: skip
        for k, v in cols.items():
            mu, sd = float(v.mean()), float(v.std())
            q05, q95 = (float(x) for x in np.quantile(v, [0.05, 0.95]))
            t = truth[k]
            res["stats"][k] = {"mean": mu, "sd": sd, "q05": q05, "q95": q95, "truth": t,
                               "z": (mu - t) / sd if sd > 0 else None,
                               "cover90": bool(q05 <= t <= q95)}  # fmt: skip
        res["draws"] = int(len(phys))
        res["convergence"] = {"max_rhat": diag.get("max_rank_rhat"),
                              "min_ess_bulk": diag.get("min_ess_bulk"),
                              "min_ess_tail": diag.get("min_ess_tail"),
                              "max_mean_spread": diag.get("max_mean_spread"),
                              "divergences": diag.get("divergences"),
                              "max_tree_depth_hits": diag.get("max_tree_depth_hits")}
        res["stop"] = diag.get("stop")
        res["seconds"] = time.perf_counter() - t0
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out.with_suffix(".npz"), phys=phys)
        out.write_text(json.dumps(res, default=str, indent=1))
        return scen, gt, res["seconds"], None
    except Exception as exc:  # noqa: BLE001
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".err").write_text(traceback.format_exc())
        return scen, gt, 0.0, repr(exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", default="MTba2,F70,HET10")
    ap.add_argument("--gts", default=",".join(C.GTS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--strong", action="store_true", help="rerun with STRONG into nuts_rerun/")
    ap.add_argument("--no-smc", action="store_true", help="--strong with L-BFGS starts, no SMC")
    args = ap.parse_args()
    base = RERUN_DIR if args.strong else NUTS_DIR
    jobs = [(s, g) for s in args.scen.split(",") for g in args.gts.split(",")
            if not (base / s / f"{g}.json").exists()
            and not (base / s / f"{g}.lock").exists()]  # fmt: skip
    print(f"{len(jobs)} NUTS runs", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(one, s, g, args.threads, args.strong, args.no_smc) for s, g in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            s, g, sec, err = f.result()
            print(f"[{k}/{len(jobs)}] {time.time() - t0:.0f}s {s}/{g} "
                  f"{'FAILED ' + err if err else f'{sec:.0f}s'}", flush=True)  # fmt: skip
    print("done", flush=True)


if __name__ == "__main__":
    main()
