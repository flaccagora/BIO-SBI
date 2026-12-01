"""End-to-end check of ``inference.method.mode_check`` on the case that motivated it.

HET10 / P2, dataset 0: the strong-sampler rerun with a tempered-SMC start missed the main
mode by 267 nats (``nuts_rerun_smc_missed/``). The same settings with the default mode check
(on, on_fail = rerun) should flag the miss and rerun from L-BFGS starts by itself.

  uv run python scripts/misspecification/mode_check_demo.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import nuts as N  # noqa: E402
import run as R  # noqa: E402


def main() -> None:
    from bio_sbi.inference.exact_gw import ExactGW

    lik = C.make_lik(R.dataset("HET10", "P2", 0, R.density_Ks()))
    m = ExactGW(kernel="adjoint", threads=16, init_starts=8, warmup=400, draws=500,
                log_every=0, seed=1, **N.STRONG)  # fmt: skip
    theta, diag = m.run(lik, key=("missp", "HET10", "P2", "strong"), stop=m.stop, smc=m.smc)
    phys = C.sim().decode(np.asarray(theta))[:, :12]
    mc = diag["mode_check"]
    out = {"mode_check": mc, "B.to_A_mean": float(phys[:, C.NAMES.index("B.to_A")].mean()),
           "max_rank_rhat": diag["max_rank_rhat"], "min_ess_bulk": diag["min_ess_bulk"],
           "seconds": diag["seconds"]}  # fmt: skip
    dest = C.OUT / "mode_check_demo_HET10_P2.json"
    dest.write_text(json.dumps(out, indent=1, default=float))
    first = mc.get("rerun_of", {}).get("mode_check", {})
    print(f"first run: missed {first.get('missed_mode')} gap {first.get('gap', float('nan')):.1f}; "
          f"final: start {mc['start']} missed {mc['missed_mode']} gap {mc['gap']:.1f}; "
          f"B.to_A {out['B.to_A_mean']:.3f} (first-run NUTS 0.012, SMC miss 0.095); "
          f"R-hat {out['max_rank_rhat']:.3f}; {out['seconds'] / 60:.0f} min")


if __name__ == "__main__":
    main()
