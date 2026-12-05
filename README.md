# Problem 44 (`rydberg-robust-cz`): L2 Solution (`T = 14.319250`, Score `30.0`)

**Result.** 512-segment piecewise-constant global drive pulse (`scale = 2^50 = 1125899906842624`) achieving **L2** (`duration_exact = 31488363752063/2199023255552 ≈ 14.319250`, `score = 30.0`, `valid = true`, `level = "A"`), matching the published numerical incumbent (`14.32 ± 0.005`) from Fromonteil et al., *PRX Quantum* **4**, 020336 (2023).

**Claim: partial result.** Passes all certified state, first-order amplitude-derivative, and gate-infidelity bounds for **L2**; does not reach L3/L4 (`< 14.315` / `<= 13.50`).

## Method

- **Exact 4×4 Amplitude-Sensitivity Propagators:** Closed-form piecewise-constant evolution in the single-atom `(|10>, |r0>)` and symmetric two-atom `(|11>, |W>)` subspaces, tracking both nominal amplitudes and first-order quasistatic amplitude derivatives (`D1_10`, `D1_11`) simultaneously.
- **Reverse-Mode Adjoint Gradients:** Exact analytical Wirtinger adjoint pass computing gradients of the gate fidelity (`|b + a^2|^2`), Rydberg population leakage (`|r10|^2 + |r11|^2`), and amplitude-sensitivity norms (`|d10|^2 + 2|d11|^2`) with respect to all `N` segment phases and total duration `T`.
- **Downward Fixed-`T` BFGS Continuation:** Multi-seed search over general `N`-phase profiles (seeded with odd sine and cosine harmonics) starting at fixed `T = 15.2` until `max(err_gate, err_pop, err_d) < 1e-20`, then stepping `T` downward (`0.25 -> ... -> 0.005`), followed by piecewise-constant refinement (`N = 64 -> 128 -> 256 -> 512`) down to `T = 14.319250`.
- **Exact Rational Export:** Piecewise-constant complex amplitudes `(x + i y) / Q_SCALE` with `Q_SCALE = 2**50` (`<= 10**18`) and exact unit-disk projection `x*x + y*y <= Q_SCALE*Q_SCALE`.

## Contents

- `submission/pulse.json` — Certified 512-segment `L2` pulse (`sha256: 3af6e7dae9248a6f64b4631d3011a8839c45d176781303aca6366b7bb031651d`).
- `optimize_p44.py` — Vectorized closed-form analytical adjoint optimizer and rational exporter.

## Official Checker Verdict (`tests/check.py`)

Verified with `python3 task_pkg/tasks/rydberg-robust-cz/tests/check.py submission/pulse.json`:

```json
{"derivative_norm_upper": 9.19428107100589e-14, "duration_exact": "31488363752063/2199023255552", "elapsed_seconds": 10.790876, "enclosure_width": 8.936751801012943e-57, "infidelity_upper": 8.0426070427713e-27, "level": "A", "message": "interval-certified at both resolutions; using built-in records (table not present)", "milestone": "L2", "records_version": "f005d689ee90", "score": 30.0, "segments": 512, "state_error2_upper": 1.938021835110711e-26, "substeps": [512, 1024], "valid": true}
```

## Sources & Tools

- OpenPhysics-Bench Problem 44 (`tasks/rydberg-robust-cz/**`, `instruction.md` and `tests/check.py`): https://huggingface.co/datasets/OpenPhysics-Bench/openphysics-bench
- Fromonteil et al., *PRX Quantum* **4**, 020336 (2023), section III.A ([doi:10.1103/PRXQuantum.4.020336](https://doi.org/10.1103/PRXQuantum.4.020336)).
- `solution/` and `answer_keys/` were excluded and not read.
- Antigravity (`agy`) with Gemini 4 Hydrogen (Medium), Python 3.12.3, NumPy 2.4.6, SciPy 1.17.1.

Contributor: Demetrio Belenky | Independent researcher | radiatus-generis | solver
