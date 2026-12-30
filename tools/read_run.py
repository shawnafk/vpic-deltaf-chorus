#!/usr/bin/env python3
"""Read VPIC delta-f output, audit complete runs and compare field histories.

Usage: python3 tools/read_run.py RUN [--plot summary.png] [--compare RUN2]
Import: from tools.read_run import Run
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def binary(path, shape, dtype="<f4"):
    """Validate the exact record size before opening a read-only mapping."""
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    size = path.stat().st_size
    if size != expected:
        raise ValueError(f"{path}: expected {expected} bytes for {shape}, got {size}")
    if not size:  # a valid empty particle selection
        return np.empty(shape, dtype=dtype)
    return np.memmap(path, mode="r", dtype=dtype, shape=shape)


def blocks(array):
    """Iterate over rows without materializing a whole multi-GB run."""
    rows = array.reshape(-1, array.shape[-1])
    for i in range(0, len(rows), 131072):
        yield rows[i:i+131072]


def table(path, steps):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or int(rows[0]["step"]) != 0 or int(rows[-1]["step"]) != steps:
        raise ValueError(f"{path}: expected reports from step 0 through {steps}")
    for row in rows:
        if not np.isfinite([float(v) for v in row.values()]).all():
            raise ValueError(f"{path}: non-finite report at step {row['step']}")
    return rows


class Run:
    """Zero-copy access to a complete run. Optional files are None when disabled."""

    def __init__(self, folder):
        self.path = p = Path(folder)
        self.config = c = json.loads((p / "config.json").read_text())
        self.run = (json.loads((p / "run.json").read_text())
                    if (p / "run.json").is_file() else {})
        open_case = "DIR_K" in self.run.get("parameters", {})
        n, steps, fs = c["nz"], c["steps"], c["fstride"]
        if n <= 0 or steps < 1 or fs < 1 or c["dt"] <= 0 or c["dz"] <= 0:
            raise ValueError(f"{p}: invalid mesh or sampling interval")
        self.t = np.arange(0, steps+1, fs) * c["dt"]
        self.t_j = self.t - c["dt"] / 2
        self.z = (np.arange(n) - n/2) * c["dz"]
        self.z_b = self.z + c["dz"] / 2
        shape = (len(self.t), n, 4)
        self.fields = binary(p / "fields.f32", shape)
        self.currents = binary(p / "currents.f32", shape)
        self.weights = table(p / "weights.csv", steps)
        self.boundary = self.probes = self.endnode = self.tracks = None
        self.ids = self.orbits = None
        self.hot_steps = range(0, steps+1, c["pstride"]) if c["pstride"] else ()
        self.cut_steps = ()
        if c["tstride"]:
            count = 1 + (n*c["hot"]-1) // c["tracegap"]
            self.tracks = binary(p / "tracks.f32", (1+steps//c["tstride"], count, 6))
        if open_case or (p / "reservoir.json").is_file():
            self.boundary = table(p / "boundary.csv", steps)
            noise = json.loads((p / "noise.json").read_text())
            probe_shape = (1+steps//noise["probe_stride"], len(noise["probes"]), 4)
            self.probes = binary(p / "probes.f32", probe_shape)
            if noise["cut"]:
                first = ((20000 + noise["cut"] - 1) // noise["cut"]) * noise["cut"]
                self.cut_steps = range(first, steps+1, noise["cut"])
        if open_case or (p / "endnode.f32").is_file():
            self.endnode = binary(p / "endnode.f32", (len(self.t), 4))
        if ((open_case and steps >= 30000) or (p / "ids.i32").exists()
                or (p / "orbits.f32").exists()):
            count = (p / "ids.i32").stat().st_size // 8
            self.ids = binary(p / "ids.i32", (count, 2), "<i4")
            frames = len(range(30000, min(steps, 65000)+1, 50))
            self.orbits = binary(p / "orbits.f32", (frames, count, 6))

    def hot(self, step):
        """All particles in a fixed-slot run, shape (nz * hot, 6)."""
        return binary(self.path / f"hot_{step:08d}.f32",
                      (self.config["nz"] * self.config["hot"], 6))

    def cut(self, step):
        """One open-boundary particle selection, shape (variable count, 6)."""
        path = self.path / f"cut_{step:08d}.f32"
        return binary(path, (path.stat().st_size // 24, 6))

    def check(self):
        for name in ("fields", "currents", "probes", "endnode", "tracks", "orbits"):
            array = getattr(self, name)
            if array is not None:
                if any(not np.isfinite(part).all() for part in blocks(array)):
                    raise ValueError(f"{self.path}: non-finite values in {name}")
        for get, steps in ((self.hot, self.hot_steps), (self.cut, self.cut_steps)):
            for step in steps:
                if any(not np.isfinite(part).all() for part in blocks(get(step))):
                    raise ValueError(f"{self.path}: non-finite {get.__name__} at step {step}")
        if self.boundary:
            pool = json.loads((self.path / "reservoir.json").read_text())
            m0 = float(self.boundary[0]["mass"])
            for row in self.boundary:
                live = pool["n0"] + int(row["in_R"]) + int(row["in_L"])
                live -= int(row["lost_L"]) + int(row["lost_R"])
                arrivals = int(pool["lambda"] * int(row["step"]))
                if (int(row["in_R"]) != arrivals
                        or int(row["in_L"]) != (pool["ends"] - 1) * arrivals
                        or live != int(row["live"]) or live + int(row["free"]) != pool["capacity"]
                        or abs(float(row["err"])) > 1e-8 * m0):
                    raise ValueError(f"{self.path}: boundary imbalance at step {row['step']}")
        # This cross-check catches swapped axes and many endian mistakes.
        for row in self.weights:
            frame, rem = divmod(int(row["step"]), self.config["fstride"])
            if not rem:
                field = self.fields[frame, :, :2].astype(float)
                rms = np.sqrt(np.sum(field**2) / len(field))
                if not np.isclose(rms, float(row["b_rms"]), rtol=1e-5, atol=1e-20):
                    raise ValueError(f"{self.path}: B rms mismatch at step {row['step']}")

    def report(self):
        c = self.config
        last = self.weights[-1]
        if self.run:
            print(f"  {self.run.get('case', '?')} / {self.run.get('backend', '?')}")
        print(f"{self.path}: {c['nz']} cells, {c['hot']} initial markers/cell, "
              f"{c['steps']} steps, dt={c['dt']}")
        print(f"  fields/currents {self.fields.shape}, last saved field t={self.t[-1]:g}")
        print(f"  final t={last['time']}  B_rms={last['b_rms']}  B_peak={last['b_peak']}  "
              f"w_rms={last['w_rms']}  w=[{last['w_min']}, {last['w_max']}]")
        print(f"  hot snapshots={len(self.hot_steps)}  cut snapshots={len(self.cut_steps)}")
        for name in ("probes", "endnode", "tracks", "orbits"):
            array = getattr(self, name)
            if array is not None:
                print(f"  {name} {array.shape}")
        if self.boundary:
            row = self.boundary[-1]
            print(f"  live={row['live']}  arrivals R/L={row['in_R']}/{row['in_L']}  "
                  f"mass error={row['err']}")


def compare(a, b):
    """Symmetric relative L2 error of each history. Ignore step zero for J."""
    if not all(a.config[k] == b.config[k] for k in ("nz", "dz", "dt", "steps", "fstride")):
        raise ValueError("comparison requires identical mesh and sampling")
    errors = []
    for name, x, y in (("B", a.fields[:, :, :2], b.fields[:, :, :2]),
                       ("E", a.fields[:, :, 2:], b.fields[:, :, 2:]),
                       ("Jh", a.currents[1:, :, :2], b.currents[1:, :, :2]),
                       ("Jc", a.currents[1:, :, 2:], b.currents[1:, :, 2:])):
        if not len(x):
            raise ValueError("comparison needs at least one frame after initialization")
        xx = yy = diff = 0.0
        for u, v in zip(blocks(x), blocks(y)):
            u, v = u.astype(float), v.astype(float)
            xx += np.sum(u*u)
            yy += np.sum(v*v)
            diff += np.sum((u-v)**2)
        error = np.sqrt(diff / max(xx, yy)) if xx or yy else 0.0
        print(f"  relative L2 {name} = {error:.6g}")
        errors.append(error)
    return max(errors)


def plot(run, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Bound the display size. The lower plot uses the full report table.
    it = max(1, (len(run.t)+899)//900)
    iz = max(1, (len(run.z_b)+1399)//1400)
    b = run.fields[::it, ::iz, :2]
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    mesh = upper.pcolormesh(run.z_b[::iz], run.t[::it], np.hypot(b[:, :, 0], b[:, :, 1]),
                            shading="nearest", cmap="magma")
    fig.colorbar(mesh, ax=upper, label=r"$|B_w|/B_0$")
    upper.set(xlabel=r"$z\Omega_0/c$", ylabel=r"$t\Omega_0$", title="Transverse wave field")
    stats = np.array([[float(row[k]) for k in ("time", "b_rms", "b_peak")]
                      for row in run.weights])
    lower.plot(stats[:, 0], stats[:, 1], label="RMS", color="#006b66", marker=".")
    lower.plot(stats[:, 0], stats[:, 2], label="Peak", color="#b24522", marker=".")
    if np.all(stats[:, 1:] > 0):
        lower.set_yscale("log")
    lower.set(xlabel=r"$t\Omega_0$", ylabel=r"$|B_w|/B_0$", title="Domain diagnostics")
    lower.grid(alpha=.2)
    lower.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--plot", type=Path, help="save an overview of the first run (Matplotlib)")
    cli.add_argument("--compare", type=Path, help="also validate and compare a second run")
    cli.add_argument("--rtol", type=float, help="fail if any relative L2 error exceeds this value")
    args = cli.parse_args()
    if args.rtol is not None and (not args.compare or not np.isfinite(args.rtol) or args.rtol < 0):
        cli.error("--rtol requires --compare and a finite, non-negative value")
    try:
        a = Run(args.run)
        a.check()
        a.report()
        if args.plot:
            plot(a, args.plot)
        if args.compare:
            b = Run(args.compare)
            b.check()
            b.report()
            error = compare(a, b)
            if args.rtol is not None and error > args.rtol:
                cli.error(f"maximum relative L2 {error:.6g} exceeds {args.rtol:g}")
    except (OSError, KeyError, ValueError, TypeError, ImportError, IndexError) as e:
        cli.error(str(e))
    print("PASS")


if __name__ == "__main__":
    main()
