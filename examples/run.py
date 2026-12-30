#!/usr/bin/env python3
"""Launch one nonrelativistic delta-f VPIC example in a fresh directory."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from cases import BASE, CASES, OPEN, parameters

ROOT = Path(__file__).resolve().parents[1]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="show cases, sizes and run lengths")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--case", choices=tuple(CASES), default="smoke")
    parser.add_argument("--config", type=Path, help="override selected case parameters with a JSON object")
    parser.add_argument("--out", type=Path, help="new output directory, relative to current shell")
    parser.add_argument("--threads", type=int, default=1, help="OpenMP threads (CPU only)")
    parser.add_argument("--steps", type=int, help="shorten the preset to this many steps")
    parser.add_argument("--dry-run", action="store_true", help="print settings without writing files")
    args = parser.parse_args()
    if args.list:
        print(f"{'case':<15}{'executable':<16}{'NZ':>6}{'PPC':>7}{'steps':>9}")
        for name in CASES:
            p = parameters(name)
            print(f"{name:<15}{program(p):<16}{p['NZ']:>6}{p['HOT']:>7}{p['STEPS']:>9}")
        parser.exit()
    if not args.out and not args.dry_run:
        parser.error("--out must name a new directory")
    if not (1 <= args.threads <= 64) or (args.backend == "gpu" and args.threads != 1):
        parser.error("--threads must be 1..64 on CPU and 1 on GPU")
    try:
        return args, parameters(args.case, args.config, args.steps)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))


def program(params):
    return "vpic-chorus" if "DIR_K" in params else "vpic-df"


def environment(params, threads):
    # A stale shell value such as CURV or SEED_B must not change an experiment.
    env = os.environ.copy()
    for key in BASE | OPEN | {"RATIO", "PULSE_T", "OMP_THREAD_LIMIT"}:
        env.pop(key, None)
    env.update({key: str(value) for key, value in params.items()})
    env.update(OMP_NUM_THREADS=str(threads), KOKKOS_NUM_THREADS=str(threads),
               OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1")
    return env


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds") + "\n"


def main():
    args, params = arguments()
    binary = ROOT / "build" / args.backend / program(params)
    manifest = dict(case=args.case, backend=args.backend, threads=args.threads,
                    executable=str(binary.relative_to(ROOT)), parameters=params)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise SystemExit(f"Missing executable {binary}. Build the {args.backend} backend first.")
    if "DIR_K" in params:
        try:
            from whistler import write_profile
        except ImportError as error:
            raise SystemExit(f"Open runs need NumPy. Install requirements.txt. {error}")
    out = args.out.expanduser().absolute()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"Output path already exists: {out}. Choose a different --out.")

    manifest["sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "parameters.json").write_text(json.dumps(params, indent=2) + "\n")
    if "DIR_K" in params:
        write_profile(out, params)
    print(f"Running {args.case} on {args.backend}. Log: {out/'run.log'}", flush=True)
    (out / "start").write_text(timestamp())
    with (out / "run.log").open("xb") as log:
        status = subprocess.run([str(binary), "--tpp", str(args.threads)], cwd=out,
                                env=environment(params, args.threads),
                                stdout=log, stderr=subprocess.STDOUT)
    if status.returncode:
        tail = (out / "run.log").read_text(errors="replace").splitlines()[-20:]
        print("\n".join(tail), file=sys.stderr)
        raise SystemExit(f"VPIC returned {status.returncode}. See {out/'run.log'}")
    last = (out / "weights.csv").read_text().splitlines()[-1]
    if int(last.split(",")[0]) != params["STEPS"]:
        raise SystemExit(f"Incomplete run. Inspect {out/'weights.csv'}")
    (out / "finished").write_text(timestamp())
    print(f"Completed {params['STEPS']} steps. Output: {out}")


if __name__ == "__main__":
    main()
