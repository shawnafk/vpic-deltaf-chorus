#!/usr/bin/env python3
"""Run the compiled examples and check physical invariants in a temporary directory.

python3 tests/regression.py --backend cpu --threads 4
python3 tests/regression.py --backend gpu --extended

All generated runs and logs are removed on exit, including on failure.
"""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.read_run import Run


def require(condition, message):
    if not condition:
        raise ValueError(message)


def spectrum(xy):
    """Bx+iBy ~ exp[i(omega*t-k*z)], so positive k uses negative FFT bins."""
    z = xy[..., 0].astype(float) + 1j * xy[..., 1].astype(float)
    return np.fft.fft(z, axis=1) / z.shape[1]


def smoke(r):
    require(list(r.hot_steps) == [0, 100, 200] and len(r.t) == 201, "missing smoke frames")
    require(not np.any(r.hot(0)[:, 5]), "initial perturbation weights must vanish")
    a = spectrum(r.fields)
    require(np.all(np.argmax(abs(a), axis=1) == r.config["nz"] - 7), "expected +k mode 7")
    # In a uniform periodic box the shape functions sum to one, even at
    # the seam. The snapshot and J both use the preceding half-step.
    for n in (100, 200):
        p = r.hot(n).astype(float)
        require(np.all(p[:, 4] > 0) and np.all(p[:, 5] <= 1), "invalid W or w")
        particle = -((p[:, 4] * p[:, 5])[:, None] * p[:, 1:3]).sum(axis=0)
        grid = r.config["dz"] * r.currents[n, :, :2].sum(axis=0, dtype=float)
        norm = np.linalg.norm(particle)
        require(norm > 0, "no hot particle response")
        error = np.linalg.norm(grid - particle) / norm
        print(f"  step {n}, relative integrated Jh error = {error:.3g}")
        require(error < 1e-4, "grid and particle hot currents disagree")


def open_smoke(r):
    require(r.boundary and r.endnode is not None, "missing open-boundary diagnostics")
    # Run.check verifies counts and the reported mass error. Independently
    # reconstruct the mass balance from the cumulative flux columns.
    m0 = float(r.boundary[0]["mass"])
    max_error = 0.
    for row in r.boundary:
        net = sum(float(row["Win_" + side]) - float(row["Wlost_" + side]) for side in "LR")
        max_error = max(max_error, abs(float(row["mass"]) - m0 - net))
    last = r.boundary[-1]
    print(f"  arrivals L/R = {last['in_L']}/{last['in_R']}, max mass error = {max_error:.3g}")
    require(int(last["in_L"]) == int(last["in_R"]) == 16000, "wrong inlet counts")
    require(min(int(last["lost_L"]), int(last["lost_R"])) > 0, "no absorption at one end")
    require(m0 > 0 and max_error <= 1e-8 * m0, "boundary mass imbalance")

    # The projected Jc includes the rightmost node. Jh in diagnostics is
    # pre-projection. Frame zero is the prescribed initial condition.
    cold_j = np.concatenate((r.currents[:, :, 2:], r.endnode[:, None, 2:]), axis=1)
    for name, xy in (("B", r.fields), ("Jc", cold_j)):
        a = spectrum(xy[1:])
        total = np.linalg.norm(a, axis=1)
        require(total.size > 0 and np.all(total > 0), f"empty {name} spectrum")
        rejected = np.linalg.norm(a[:, :a.shape[1] // 2 + 1], axis=1)
        leak = np.max(rejected / total)
        print(f"  {name} max rejected spectral norm fraction = {leak:.3g}")
        require(leak < 1e-5, f"unexpected {name} spectral direction or DC component")


def zero(r):
    require(not np.any(r.fields) and not np.any(r.currents), "nonzero fields or currents")
    require(all(float(row["w_rms"]) == 0 for row in r.weights), "w grew without a wave")
    require(not np.any(r.hot(r.config["steps"])[:, 5]), "nonzero final particle weights")
    print("  fields, currents and perturbation weights stayed zero")


def cold(r):
    # NH=0 makes W vanish. The tracer weights w may still evolve.
    require(not np.any(r.currents[:, :, :2]), "nonzero hot current for NH=0")
    c = r.config
    mode = spectrum(r.fields)[:, -c["mode"]]
    omega = np.polyfit(r.t, np.unwrap(np.angle(mode)), 1)[0]
    # Check the discrete cold dispersion relation used in cold_root_df.
    k = 2 * np.sin(np.pi * c["mode"] / c["nz"]) / c["dz"]
    w = 2 * np.sin(omega * c["dt"] / 2) / c["dt"]
    cos_half = np.cos(omega * c["dt"] / 2)
    drift = np.max(abs(abs(mode) / c["seed_b"] - 1))
    print(f"  cold omega = {omega:.7f}, max relative amplitude drift = {drift:.3g}")
    require(0 < w < cos_half and drift < 0.01, "unexpected cold mode or amplitude drift")
    require(np.isclose((k*k - w*w) * (cos_half - w), c["wpe"]**2 * w,
                       rtol=1e-3, atol=0), "cold dispersion mismatch")


def linear(r):
    # Match docs/EXAMPLES.md. The growth rate is fitted to amplitude, not power.
    use = (r.t >= 80) & (r.t <= 260)
    mode = spectrum(r.fields)[use, -r.config["mode"]]
    require(len(mode) >= 2 and np.all(abs(mode) > 0), "missing linear fit samples")
    omega = np.polyfit(r.t[use], np.unwrap(np.angle(mode)), 1)[0]
    gamma = np.polyfit(r.t[use], np.log(abs(mode)), 1)[0]
    print(f"  linear omega = {omega:.7f}, gamma = {gamma:.7f}")
    # Allow finite marker and grid effects around the continuum reference.
    require(abs(omega - 0.3153) < 0.01 and abs(gamma - 0.0154) < 0.004,
            "linear frequency or growth rate outside regression window")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads, 1 on GPU")
    parser.add_argument("--extended", action="store_true", help="add zero, cold and linear")
    args = parser.parse_args()
    if not 1 <= args.threads <= 64 or (args.backend == "gpu" and args.threads != 1):
        parser.error("--threads must be 1..64 on CPU and 1 on GPU")

    checks = [("smoke", smoke), ("open-smoke", open_smoke)]
    if args.extended:
        checks += [("zero", zero), ("cold", cold), ("linear", linear)]
    print("Temporary outputs and logs will be removed on exit.", flush=True)
    with TemporaryDirectory(prefix="vpic-df-test-") as tmp:
        for name, check in checks:
            out = Path(tmp) / name
            try:
                subprocess.run([sys.executable, str(ROOT / "examples/run.py"),
                                "--backend", args.backend, "--threads", str(args.threads),
                                "--case", name, "--out", str(out)], cwd=ROOT, check=True)
                run = Run(out)
                run.check()
                check(run)
                del run
            except (OSError, subprocess.CalledProcessError, KeyError, ValueError, IndexError) as e:
                print(f"FAIL {name}: {e}", file=sys.stderr)
                return 1
            print(f"PASS {name}", flush=True)
    print(f"PASS {len(checks)} cases on {args.backend}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
