# Problem 44 (`rydberg-robust-cz`): L2 Solution (`T = 14.319375`, Score `30.0`)

**Result.** 512-segment piecewise-constant global drive pulse (`scale = 2^50 = 1125899906842624`) achieving **L2** (`duration_exact = 15744319314985/1099511627776 = 14.319375`, `score = 30.0`, `valid = true`, `level = "A"`), matching the published numerical incumbent (`14.32 ± 0.005`) from Fromonteil et al., *PRX Quantum* **4**, 020336 (2023).

**Claim: partial result.** Passes all certified state, first-order amplitude-derivative, and gate-infidelity bounds for **L2**; does not reach L3/L4 (`< 14.315` / `<= 13.50`).

## Method

- **Exact 4×4 Amplitude-Sensitivity Propagators:** Closed-form piecewise-constant evolution in the single-atom `(|10>, |r0>)` and symmetric two-atom `(|11>, |W>)` subspaces, tracking both nominal amplitudes and first-order quasistatic amplitude derivatives (`D1_10`, `D1_11`) simultaneously.
- **Reverse-Mode Adjoint Gradients:** Exact analytical Wirtinger adjoint pass computing gradients of the gate fidelity (`|b + a^2|^2`), Rydberg population leakage (`|r10|^2 + |r11|^2`), and amplitude-sensitivity norms (`|d10|^2 + 2|d11|^2`) with respect to all `N` segment phases and total duration `T`.
- **Downward Fixed-`T` BFGS Continuation:** Multi-seed search over general `N`-phase profiles (seeded with odd sine and cosine harmonics) starting at fixed `T = 15.2` until `max(err_gate, err_pop, err_d) < 1e-20`, then stepping `T` downward (`0.25 -> ... -> 0.005`), followed by piecewise-constant refinement (`N = 64 -> 128 -> 256 -> 512`) with finer continuation steps (`--step 0.01 --step-min 0.0005` at 256 and `--step 0.01 --step-min 0.00025` at 512) to reach `T = 14.319375`.
- **Exact Rational Export:** Piecewise-constant complex amplitudes `(x + i y) / Q_SCALE` with `Q_SCALE = 2**50` (`<= 10**18`) and exact unit-disk projection `x*x + y*y <= Q_SCALE*Q_SCALE`.

## Provenance & Replay

- **Inputs / warm start.** `optimize_p44.py` loads no external pulse or literature waveform. Stage-1 warm starts are random harmonic phase profiles generated in-code: `rng = np.random.default_rng(44100 + seed)`, `phi(t) = c0 + sum_{m=1..5} a_m sin(2 pi m t) + b_m cos(2 pi m t)`, `c0 ~ N(0,1)`, `a ~ N(0,1.5)`, `b ~ N(0,0.7)`, seeds `0..15` (seed index 0 = RNG seed 44100 is the first to reach the best `T`). The only constants are the benchmark Hamiltonian (Rabi/blockade couplings in the propagators), `T_start = 15.2`, and `Q_SCALE = 2**50`. Refinement stages (`--warm-start`) only reload the previous stage's own output (nearest-neighbour upsampling of phases).
- **Seed-search + refinement command chain** (see `replay.sh`, log in `generation.log`):
  `python3 optimize_p44.py --n-seg 64 --seeds 16 --T-start 15.2 --out stages/pulse_n64.json`, then `--n-seg 128 --warm-start stages/pulse_n64.json`, `--n-seg 256 --warm-start stages/pulse_n128.json --step 0.01 --step-min 0.0005`, and `--n-seg 512 --warm-start stages/pulse_n256.json --step 0.01 --step-min 0.00025`.
- **Duration refinement.** `T` is reduced by `downward_continuation`: fixed-`T` BFGS (`gtol=1e-12`) must reach `max(err_gate, err_pop, err_d) < 1e-20`; `T` steps down from `--step` (default `0.25`, capped at `0.05` below `14.40`), halving the step on rejection until `< --step-min` (`0.005` at 64/128, `0.0005` at 256, `0.00025` at 512). The duration is then snapped by `export_pulse` to `T = 512*dt_num/2^50` with `dt_num = 31488638629970`, i.e. `T = 15744319314985/1099511627776 = 14.319375`.
- **Replay status.** A clean, end-to-end replay (`bash replay.sh`) on Python 3.12.3, NumPy 2.4.6, SciPy 1.17.1 deterministically reproduces the full chain from scratch: `N = 64` (`T = 14.350000`, L1) -> `N = 128` (`T = 14.3265625`, L1) -> `N = 256` (`T = 14.3209375`, L2) -> `N = 512` (`T = 14.319375`, L2, `score = 30.0`), matching `submission/pulse.json` byte-for-byte (`sha256: bbec01efc38dc5eb5dc1935573d1e0473d7baa79e4db80db97dda66fbbc1c59e`).

## Contents

- `submission/pulse.json` — Certified 512-segment `L2` pulse (`sha256: bbec01efc38dc5eb5dc1935573d1e0473d7baa79e4db80db97dda66fbbc1c59e`).
- `optimize_p44.py` — Vectorized closed-form analytical adjoint optimizer and rational exporter.

## Official Checker Verdict (`tests/check.py`)

Verified with `python3 task_pkg/tasks/rydberg-robust-cz/tests/check.py submission/pulse.json`:

```json
{"derivative_norm_upper": 9.12507005320479e-14, "duration_exact": "15744319314985/1099511627776", "elapsed_seconds": 7.688301, "enclosure_width": 8.939241139699287e-57, "infidelity_upper": 2.486096043620306e-26, "level": "A", "message": "interval-certified at both resolutions; using built-in records (table not present)", "milestone": "L2", "records_version": "f005d689ee90", "score": 30.0, "segments": 512, "state_error2_upper": 4.1280488881755466e-26, "substeps": [512, 1024], "valid": true}
```

## Sources & Tools

- OpenPhysics-Bench Problem 44 (`tasks/rydberg-robust-cz/**`, `instruction.md` and `tests/check.py`): https://huggingface.co/datasets/OpenPhysics-Bench/openphysics-bench
- Fromonteil et al., *PRX Quantum* **4**, 020336 (2023), section III.A ([doi:10.1103/PRXQuantum.4.020336](https://doi.org/10.1103/PRXQuantum.4.020336)).
- `solution/` and `answer_keys/` were excluded and not read.
- Antigravity (`agy`) with Gemini 4 Hydrogen (Medium), Python 3.12.3, NumPy 2.4.6, SciPy 1.17.1.

Contributor: Demetrio Belenky | Independent researcher | radiatus-generis | solver
