"""Audit of the strong-sampler NUTS reruns: did each rerun find the mode of the first run?

For every rerun (``death_free/nuts_rerun``, ``misspecification/nuts_rerun``) and its first
run, the log-likelihood of 40 draws per chain (flat priors: posterior differences are
likelihood differences) on the same dataset; reports the best value per chain relative to
the rerun's best. A first run whose chains reach clearly higher values (> 2 nats) found a
region the rerun missed.

  uv run python scripts/death_free/audit_reruns.py --workers 12
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MISSP = Path("/home/matteo/BIO-SBI/results/exact_gw/misspecification")
DF = Path("/home/matteo/BIO-SBI/results/exact_gw/death_free")


def best_per_chain(lik, ll_at, npz: Path, per_chain: int = 40) -> list[float]:
    ph = np.load(npz)["phys"].astype(float)
    n = len(ph) // 4
    out = []
    for c in range(4):
        idx = np.linspace(c * n, (c + 1) * n - 1, per_chain).astype(int)
        vals = []
        for i in idx:
            P = np.clip(ph[i].reshape(2, 6), 0, None)
            vals.append(ll_at(lik, P / P.sum(1, keepdims=True)))
        out.append(max(vals))
    return out


def audit(job: tuple[str, str, str]) -> dict:
    study, folder, gt = job
    sys.path.insert(0, str(HERE))
    import dfcommon as D  # noqa: PLC0415

    C = D.C
    if study == "death_free":
        kind = folder.split("_")[0]
        lik = C.make_lik(D.dataset(gt, 0, kind))
        first, rerun = DF / "nuts" / folder / f"{gt}_s0.npz", DF / "nuts_rerun" / folder / f"{gt}_s0.npz"
    else:
        sys.path.insert(0, str(HERE.parent / "misspecification"))
        import run as R  # noqa: PLC0415

        lik = C.make_lik(R.dataset(folder, gt, 0, R.density_Ks()))
        first, rerun = MISSP / "nuts" / folder / f"{gt}.npz", MISSP / "nuts_rerun" / folder / f"{gt}.npz"
    a = best_per_chain(lik, D.loglik_at, first)
    b = best_per_chain(lik, D.loglik_at, rerun)
    ref = max(b)
    return {"study": study, "run": f"{folder}/{gt}", "first_minus_rerun": round(max(a) - ref, 1),
            "first_chains": [round(x - ref, 1) for x in a],
            "rerun_chains": [round(x - ref, 1) for x in b]}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    jobs = []
    for f in sorted((DF / "nuts_rerun").glob("*/*.json")):
        jobs.append(("death_free", f.parent.name, f.stem.removesuffix("_s0")))
    for f in sorted((MISSP / "nuts_rerun").glob("*/*.json")):
        jobs.append(("misspecification", f.parent.name, f.stem))
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(audit, jobs))
    out = HERE.parent.parent / "docs" / "death_free" / "tables" / "rerun_audit.json"
    out.write_text(json.dumps(res, indent=1))
    for r in sorted(res, key=lambda r: -r["first_minus_rerun"]):
        flag = "MISSED" if r["first_minus_rerun"] > 2 else ""
        print(f"{r['study']:16s} {r['run']:22s} first - rerun best ll {r['first_minus_rerun']:7.1f}  "
              f"first {r['first_chains']} rerun {r['rerun_chains']} {flag}")


if __name__ == "__main__":
    main()
