#!/usr/bin/env python3
"""Closed-form analytical-gradient optimizer for amplitude-robust Rydberg CZ gates."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import numpy as np
from scipy.optimize import minimize

Q_SCALE = 1 << 50  # 1125899906842624 <= 10**18

# ---- provenance logging (does not touch solver math) ----
LOG_PATH = None
CKPT_DIR = None
STAGE = "init"
_STEP = [0]


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [{STAGE}] {msg}"
    print(line, flush=True)
    if LOG_PATH:
        with open(LOG_PATH, "a") as f:
            f.write(line + "\n")


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sha_phis(phis):
    return hashlib.sha256(np.ascontiguousarray(phis, dtype=np.float64).tobytes()).hexdigest()


def log_step(tag, T, phis, metrics, tol_err, dt_step=None, checkpoint=False):
    eg, ep, ed = metrics
    mx = max(metrics)
    msg = (f"{tag} T={T:.12f} n={len(phis)} gate_infid={eg:.3e} pop_err={ep:.3e} "
           f"L2_deriv_err={ed:.3e} max_err={mx:.3e} L2_margin(tol/max_err)={tol_err / mx if mx > 0 else float('inf'):.3e} "
           f"phis_sha256={sha_phis(phis)}")
    if dt_step is not None:
        msg += f" dt_step={dt_step}"
    if checkpoint and CKPT_DIR:
        _STEP[0] += 1
        cp = os.path.join(CKPT_DIR, f"{STAGE}_{_STEP[0]:04d}.json")
        export_pulse(T, phis, cp)
        msg += f" ckpt={os.path.basename(cp)} pulse_sha256={sha_file(cp)}"
    log(msg)


def eval_loss_and_grad(T, phis, w_T=0.0, need_T_grad=True):
    """Vectorized forward + adjoint reverse-mode loss and gradient wrt (T, phis)."""
    n = len(phis)
    dt = T / n

    ep = np.cos(phis) + 1j * np.sin(phis)
    em = ep.conjugate()
    dep = 1j * ep
    dem = -1j * em

    # Single-atom |10>, |r0> propagators (N, 4, 4)
    c10 = math.cos(0.5 * dt)
    s10 = math.sin(0.5 * dt)
    U10 = np.zeros((n, 4, 4), dtype=np.complex128)
    U10[:, 0, 0] = c10
    U10[:, 0, 1] = -1j * ep * s10
    U10[:, 1, 0] = -1j * em * s10
    U10[:, 1, 1] = c10
    U10[:, 2, 0] = -0.5 * dt * s10
    U10[:, 2, 1] = -0.5j * dt * ep * c10
    U10[:, 3, 0] = -0.5j * dt * em * c10
    U10[:, 3, 1] = -0.5 * dt * s10
    U10[:, 2:4, 2:4] = U10[:, 0:2, 0:2]

    dU10_dp = np.zeros((n, 4, 4), dtype=np.complex128)
    dU10_dp[:, 0, 1] = -1j * dep * s10
    dU10_dp[:, 1, 0] = -1j * dem * s10
    dU10_dp[:, 2, 1] = -0.5j * dt * dep * c10
    dU10_dp[:, 3, 0] = -0.5j * dt * dem * c10
    dU10_dp[:, 2:4, 2:4] = dU10_dp[:, 0:2, 0:2]

    # Two-atom |11>, |W> propagators (N, 4, 4)
    rt2 = math.sqrt(2.0)
    ang = 0.5 * rt2 * dt
    c11 = math.cos(ang)
    s11 = math.sin(ang)
    U11 = np.zeros((n, 4, 4), dtype=np.complex128)
    U11[:, 0, 0] = c11
    U11[:, 0, 1] = -1j * ep * s11
    U11[:, 1, 0] = -1j * em * s11
    U11[:, 1, 1] = c11
    U11[:, 2, 0] = (-0.25 * rt2 * dt) * s11
    U11[:, 2, 1] = (-0.25j * rt2 * dt) * ep * c11
    U11[:, 3, 0] = (-0.25j * rt2 * dt) * em * c11
    U11[:, 3, 1] = (-0.25 * rt2 * dt) * s11
    U11[:, 2:4, 2:4] = U11[:, 0:2, 0:2]

    dU11_dp = np.zeros((n, 4, 4), dtype=np.complex128)
    dU11_dp[:, 0, 1] = -1j * dep * s11
    dU11_dp[:, 1, 0] = -1j * dem * s11
    dU11_dp[:, 2, 1] = (-0.25j * rt2 * dt) * dep * c11
    dU11_dp[:, 3, 0] = (-0.25j * rt2 * dt) * dem * c11
    dU11_dp[:, 2:4, 2:4] = dU11_dp[:, 0:2, 0:2]

    if need_T_grad:
        dU10_dt = np.zeros((n, 4, 4), dtype=np.complex128)
        dU10_dt[:, 0, 0] = -0.5 * s10
        dU10_dt[:, 0, 1] = -0.5j * ep * c10
        dU10_dt[:, 1, 0] = -0.5j * em * c10
        dU10_dt[:, 1, 1] = -0.5 * s10
        dU10_dt[:, 2:4, 0:2] = dU10_dt[:, 0:2, 0:2] - 0.25 * dt * U10[:, 0:2, 0:2]
        dU10_dt[:, 2:4, 2:4] = dU10_dt[:, 0:2, 0:2]

        dU11_dt = np.zeros((n, 4, 4), dtype=np.complex128)
        dU11_dt[:, 0, 0] = -0.5 * rt2 * s11
        dU11_dt[:, 0, 1] = -0.5j * rt2 * ep * c11
        dU11_dt[:, 1, 0] = -0.5j * rt2 * em * c11
        dU11_dt[:, 1, 1] = -0.5 * rt2 * s11
        dU11_dt[:, 2:4, 0:2] = 0.5 * (dU11_dt[:, 0:2, 0:2] - 0.5 * dt * U11[:, 0:2, 0:2])
        dU11_dt[:, 2:4, 2:4] = dU11_dt[:, 0:2, 0:2]

    s10_hist = np.empty((n + 1, 4), dtype=np.complex128)
    s11_hist = np.empty((n + 1, 4), dtype=np.complex128)
    s10_vec = np.array([1.0 + 0j, 0j, 0j, 0j])
    s11_vec = np.array([1.0 + 0j, 0j, 0j, 0j])
    s10_hist[0] = s10_vec
    s11_hist[0] = s11_vec

    for k in range(n):
        s10_vec = U10[k] @ s10_vec
        s11_vec = U11[k] @ s11_vec
        s10_hist[k + 1] = s10_vec
        s11_hist[k + 1] = s11_vec

    a, r10 = s10_vec[0], s10_vec[1]
    d10 = s10_vec[2:4]
    b, r11 = s11_vec[0], s11_vec[1]
    d11 = s11_vec[2:4]

    g_gate = b + a * a
    err_gate = g_gate.real ** 2 + g_gate.imag ** 2
    err_pop = (r10.real ** 2 + r10.imag ** 2) + (r11.real ** 2 + r11.imag ** 2)
    err_d10 = float(np.vdot(d10, d10).real)
    err_d11 = float(np.vdot(d11, d11).real)

    loss = w_T * T + 10.0 * err_gate + 20.0 * err_pop + 20.0 * (err_d10 + 2.0 * err_d11)

    lam10 = np.zeros(4, dtype=np.complex128)
    lam11 = np.zeros(4, dtype=np.complex128)
    lam10[0] = 10.0 * (2.0 * g_gate * np.conj(2.0 * a))
    lam10[1] = 20.0 * (2.0 * r10)
    lam10[2:4] = 20.0 * (2.0 * d10)

    lam11[0] = 10.0 * (2.0 * g_gate)
    lam11[1] = 20.0 * (2.0 * r11)
    lam11[2:4] = 40.0 * (2.0 * d11)

    lam10_hist = np.empty((n, 4), dtype=np.complex128)
    lam11_hist = np.empty((n, 4), dtype=np.complex128)
    U10H = U10.conj().transpose(0, 2, 1)
    U11H = U11.conj().transpose(0, 2, 1)

    for k in range(n - 1, -1, -1):
        lam10_hist[k] = lam10
        lam11_hist[k] = lam11
        lam10 = U10H[k] @ lam10
        lam11 = U11H[k] @ lam11

    # Vectorized gradient contraction over all k
    dx10_dp = np.einsum("nij,nj->ni", dU10_dp, s10_hist[:-1])
    dx11_dp = np.einsum("nij,nj->ni", dU11_dp, s11_hist[:-1])
    grad_phis = (
        np.einsum("ni,ni->n", lam10_hist.conj(), dx10_dp).real
        + np.einsum("ni,ni->n", lam11_hist.conj(), dx11_dp).real
    )

    grad_T = w_T
    if need_T_grad:
        dx10_dt = np.einsum("nij,nj->ni", dU10_dt, s10_hist[:-1])
        dx11_dt = np.einsum("nij,nj->ni", dU11_dt, s11_hist[:-1])
        grad_dt = (
            np.einsum("ni,ni->n", lam10_hist.conj(), dx10_dt).real
            + np.einsum("ni,ni->n", lam11_hist.conj(), dx11_dt).real
        )
        grad_T += float(np.sum(grad_dt)) / n

    metrics = (err_gate, err_pop, max(err_d10, err_d11))
    return float(loss), float(grad_T), grad_phis, metrics


def export_pulse(T, phis, out_path):
    n = len(phis)
    dt_num = int(round((T / n) * Q_SCALE))
    if dt_num < 1:
        dt_num = 1
    exact_T = (dt_num * n) / Q_SCALE
    segments = []
    q2 = Q_SCALE * Q_SCALE
    for phi in phis:
        x = int(round(math.cos(float(phi)) * Q_SCALE))
        y = int(round(math.sin(float(phi)) * Q_SCALE))
        while x * x + y * y > q2:
            if abs(x) >= abs(y):
                x -= 1 if x > 0 else -1
            else:
                y -= 1 if y > 0 else -1
        segments.append([dt_num, x, y])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"scale": Q_SCALE, "segments": segments}, f)
    return exact_T


def load_pulse(path):
    with open(path, "r") as f:
        d = json.load(f)
    scale = d["scale"]
    segs = d["segments"]
    T = sum(s[0] for s in segs) / scale
    phis = np.array([math.atan2(s[2], s[1]) for s in segs], dtype=np.float64)
    return T, phis


def run_check(pulse_path, check_script="task_pkg/tasks/rydberg-robust-cz/tests/check.py"):
    proc = subprocess.run(
        [sys.executable, check_script, pulse_path],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def solve_fixed_T(T, phis_init, maxiter=1000, gtol=1e-12, method="BFGS"):
    def obj(p):
        loss, _, g, _ = eval_loss_and_grad(T, p, w_T=0.0, need_T_grad=False)
        return loss, g

    opts = {"maxiter": maxiter, "gtol": gtol}
    if method.upper() == "L-BFGS-B":
        opts["ftol"] = 0.0
        opts["maxcor"] = 40

    res = minimize(
        obj,
        phis_init,
        jac=True,
        method=method,
        options=opts,
    )
    _, _, _, metrics = eval_loss_and_grad(T, res.x, w_T=0.0, need_T_grad=False)
    return res.x, metrics


def downward_continuation(T_start, phis_init, tol_err=1e-20, dt_start=0.25, step_min=0.005, method="BFGS", maxiter=800, gtol=1e-12):
    log(f"downward_continuation start T_start={T_start:.12f} init_phis_sha256={sha_phis(phis_init)} dt_start={dt_start} step_min={step_min} method={method} tol_err={tol_err:.1e}")
    phis_cur, metrics = solve_fixed_T(T_start, phis_init, maxiter=max(1500, maxiter), gtol=gtol, method=method)
    max_err = max(metrics)
    log_step("initial_solve", float(T_start), phis_cur, metrics, tol_err, checkpoint=max_err < tol_err)
    if max_err >= tol_err:
        return None, None, metrics

    T_cur = float(T_start)
    dt_step = float(dt_start)
    while dt_step >= step_min:
        T_try = T_cur - dt_step
        if T_try <= 7.6:
            dt_step *= 0.5
            continue
        phis_try, m_try = solve_fixed_T(T_try, phis_cur, maxiter=maxiter, gtol=gtol, method=method)
        log_step("try", float(T_try), phis_try, m_try, tol_err, dt_step=dt_step)
        if max(m_try) < tol_err:
            log_step("accept", float(T_try), phis_try, m_try, tol_err, dt_step=dt_step, checkpoint=True)
            T_cur = T_try
            phis_cur = phis_try
            metrics = m_try
            if T_cur <= 14.40 and dt_step > 0.05:
                dt_step = 0.05
        else:
            log(f"reject T_try={T_try:.12f}; dt_step {dt_step} -> {dt_step * 0.5}")
            dt_step *= 0.5

    log(f"downward_continuation done T={T_cur:.12f}")
    return T_cur, phis_cur, metrics


def grad_check():
    rng = np.random.default_rng(123)
    n = 16
    T = 15.3
    phis = rng.normal(0.0, 1.0, size=n)
    loss, g_T, g_phis, _ = eval_loss_and_grad(T, phis, w_T=1e-3, need_T_grad=True)
    eps = 1e-5
    l_p, _, _, _ = eval_loss_and_grad(T + eps, phis, w_T=1e-3, need_T_grad=False)
    l_m, _, _, _ = eval_loss_and_grad(T - eps, phis, w_T=1e-3, need_T_grad=False)
    fd_T = (l_p - l_m) / (2 * eps)
    err_T = abs(fd_T - g_T)

    fd_phis = np.zeros(n)
    for k in range(n):
        p_p = phis.copy()
        p_m = phis.copy()
        p_p[k] += eps
        p_m[k] -= eps
        lp, _, _, _ = eval_loss_and_grad(T, p_p, w_T=1e-3, need_T_grad=False)
        lm, _, _, _ = eval_loss_and_grad(T, p_m, w_T=1e-3, need_T_grad=False)
        fd_phis[k] = (lp - lm) / (2 * eps)
    err_phis = np.max(np.abs(fd_phis - g_phis))
    print(f"Grad check: |dL/dT err|={err_T:.3e}, max|dL/dphi err|={err_phis:.3e}")
    assert err_T < 1e-8 and err_phis < 1e-8


def run_search(n_seg=64, seeds=16, T_start=15.2, out_path="submission/pulse.json", dt_start=0.25, step_min=0.005):
    global STAGE
    STAGE = f"search_n{n_seg}"
    t_grid = (np.arange(n_seg) + 0.5) / n_seg - 0.5
    best_T = 1e9
    best_phis = None
    best_metrics = None

    t0 = time.monotonic()
    for seed in range(seeds):
        rng = np.random.default_rng(44100 + seed)
        log(f"seed_index={seed} numpy_default_rng_seed={44100 + seed}")
        c0 = rng.normal(0.0, 1.0)
        a = rng.normal(0.0, 1.5, size=5)
        b = rng.normal(0.0, 0.7, size=5)
        phis0 = np.full(n_seg, c0, dtype=np.float64)
        for m in range(1, 6):
            phis0 += a[m - 1] * np.sin(2.0 * np.pi * m * t_grid)
            phis0 += b[m - 1] * np.cos(2.0 * np.pi * m * t_grid)
        log(f"seed_index={seed} warm_start=random_harmonic c0={c0!r} a={a.tolist()} b={b.tolist()}")

        T_opt, phis_opt, metrics = downward_continuation(T_start, phis0, tol_err=1e-20, dt_start=dt_start, step_min=step_min)
        if T_opt is None:
            eg, ep, ed = metrics
            print(
                f"[seed {seed:02d}] FAILED at T_start={T_start:.2f} "
                f"(eg={eg:.2e} ep={ep:.2e} ed={ed:.2e})",
                flush=True,
            )
            continue

        eg, ep, ed = metrics
        print(
            f"[seed {seed:02d}] T={T_opt:.6f} eg={eg:.2e} ep={ep:.2e} ed={ed:.2e}",
            flush=True,
        )
        if T_opt < best_T:
            best_T = T_opt
            best_phis = phis_opt
            best_metrics = metrics

    print(f"Search finished in {time.monotonic() - t0:.1f}s. Best T={best_T:.6f}", flush=True)
    if best_phis is not None:
        export_pulse(best_T, best_phis, out_path)
        log(f"search_output {out_path} sha256={sha_file(out_path)} T={best_T:.12f}")
        chk = run_check(out_path)
        print("BEST_CHECK_JSON:", json.dumps(chk, sort_keys=True), flush=True)
        return best_T, chk
    return None, None


def run_refine(warm_start_path, n_seg=128, out_path="submission/pulse.json", dt_start=0.25, step_min=0.005, tol_err=1e-20, method="BFGS", maxiter=800, gtol=1e-12):
    global STAGE
    STAGE = f"refine_n{n_seg}"
    log(f"warm_start_file={warm_start_path} sha256={sha_file(warm_start_path)}")
    T0, phis0 = load_pulse(warm_start_path)
    n0 = len(phis0)
    print(f"Refining {warm_start_path}: T0={T0:.6f}, n0={n0} -> n_seg={n_seg}", flush=True)

    unwrapped = np.unwrap(phis0)
    if n_seg % n0 == 0:
        phis_init = np.repeat(unwrapped, n_seg // n0)
    else:
        x_old = (np.arange(n0) + 0.5) / n0
        x_new = (np.arange(n_seg) + 0.5) / n_seg
        phis_init = np.interp(x_new, x_old, unwrapped)

    T_opt, phis_opt, metrics = downward_continuation(T0, phis_init, tol_err=tol_err, dt_start=dt_start, step_min=step_min, method=method, maxiter=maxiter, gtol=gtol)
    if T_opt is not None and T_opt <= T0:
        tmp_path = out_path + ".cand.json"
        export_pulse(T_opt, phis_opt, tmp_path)
        chk = run_check(tmp_path)
        print("REFINE_CHECK_JSON:", json.dumps(chk, sort_keys=True), flush=True)
        if chk["valid"]:
            os.replace(tmp_path, out_path)
            log(f"refine_output {out_path} sha256={sha_file(out_path)} T={T_opt:.12f}")
            return T_opt, chk
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    else:
        print(f"Refinement did not improve T0={T0:.6f} (T_opt={T_opt})", flush=True)
    return T0, run_check(warm_start_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seg", type=int, default=64)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--T-start", type=float, default=15.2)
    parser.add_argument("--out", type=str, default="submission/pulse.json")
    parser.add_argument("--warm-start", type=str, default=None)
    parser.add_argument("--step", type=float, default=0.25, help="initial downward_continuation step")
    parser.add_argument("--step-min", type=float, default=0.005, help="minimum downward_continuation step")
    parser.add_argument("--log", type=str, default=None, help="append provenance log here")
    parser.add_argument("--ckpt-dir", type=str, default=None, help="dir for intermediate pulse checkpoints")
    parser.add_argument("--method", type=str, default="BFGS", help="optimizer method (BFGS or L-BFGS-B)")
    parser.add_argument("--tol-err", type=float, default=1e-20, help="acceptance error threshold")
    parser.add_argument("--maxiter", type=int, default=800, help="max iterations per T step")
    parser.add_argument("--gtol", type=float, default=1e-12, help="gradient norm tolerance")
    parser.add_argument("--grad-check", action="store_true")
    args = parser.parse_args()
    global LOG_PATH, CKPT_DIR
    LOG_PATH, CKPT_DIR = args.log, args.ckpt_dir
    if CKPT_DIR:
        os.makedirs(CKPT_DIR, exist_ok=True)
    log(f"argv={sys.argv} python={sys.version.split()[0]} numpy={np.__version__} scipy={__import__('scipy').__version__}")

    if args.grad_check:
        grad_check()
        return

    if args.warm_start:
        run_refine(args.warm_start, n_seg=args.n_seg, out_path=args.out, dt_start=args.step, step_min=args.step_min, tol_err=args.tol_err, method=args.method, maxiter=args.maxiter, gtol=args.gtol)
    else:
        run_search(n_seg=args.n_seg, seeds=args.seeds, T_start=args.T_start, out_path=args.out, dt_start=args.step, step_min=args.step_min)


if __name__ == "__main__":
    main()
