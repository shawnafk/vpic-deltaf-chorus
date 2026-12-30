"""Read complete input decks and validate overrides before allocating particles."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
INT_MAX = 2**31 - 1
COMMON = set("NZ DZ DT HOT STEPS VPA VPE NH WPE BETA CURV PERIODIC LAYER SIGMA "
             "SEED FS PS TS GAP REPORT".split())
BASE = COMMON | {"MODE", "BAND", "WIDTH", "SEED_B"}
OPEN = COMMON | {"DIR_K", "ENDS", "INCOMING", "MASK_HOT", "RESERVE", "IN_SEED", "PROBE", "CUT"}
INTEGERS = set("NZ HOT STEPS PERIODIC SEED FS PS TS GAP REPORT MODE BAND DIR_K "
               "ENDS INCOMING MASK_HOT IN_SEED PROBE CUT".split())
# The incident profile, fixed probes and orbit/cut diagnostics use this geometry.
GEOMETRY = dict(NZ=6528, DZ=0.062438716278977194, DT=0.04, WPE=5,
                CURV=3.30034254e-6, LAYER=20)

CASES = {}
for group in ("fixed", "open"):
    for path in sorted((HERE / group).glob("*.json")):
        if path.stem in CASES:
            raise ValueError(f"Duplicate case name: {path.stem}")
        CASES[path.stem] = path


def unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate key: {key}")
        data[key] = value
    return data


def read_config(path, keys, *, complete=False):
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    unknown = data.keys() - keys
    if unknown:
        raise ValueError(f"{path}: unknown parameter(s): {', '.join(sorted(unknown))}")
    missing = keys - data.keys()
    if complete and missing:
        raise ValueError(f"{path}: missing parameter(s): {', '.join(sorted(missing))}")
    for key, value in data.items():
        if key in INTEGERS:
            if type(value) is not int or not 0 <= value <= INT_MAX:
                raise ValueError(f"{key} must be an integer in 0..{INT_MAX}")
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a non-negative finite number")
    return data


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parameters(name, config=None, steps=None):
    preset = CASES[name]
    is_open = preset.parent.name == "open"
    keys = OPEN if is_open else BASE
    p = read_config(preset, keys, complete=True)
    if config is not None:
        p.update(read_config(config, keys))
    if steps is not None:
        require(1 <= steps <= p["STEPS"], f"--steps must be between 1 and {p['STEPS']}")
        p["STEPS"] = steps

    nz, dz, dt = p["NZ"], p["DZ"], p["DT"]
    n0 = nz * p["HOT"]
    require(nz >= 8 and n0 <= (INT_MAX-64)//6, "Check NZ >= 8 and NZ * HOT <= 357913930")
    for key in ("HOT", "STEPS", "DZ", "DT", "VPA", "VPE", "WPE", "FS", "GAP", "REPORT"):
        require(p[key] > 0, f"{key} must be positive")
    require(p["BETA"] == 0, "Only BETA=0 is supported")
    require(dt * math.hypot(math.sqrt(2), 1/dz, p["WPE"]/2) < 1, "CFL limit: reduce DT")
    require(p["LAYER"] < 0.49*nz*dz, "LAYER must be less than 0.49 * NZ * DZ")
    require(p["PERIODIC"] in (0, 1), "PERIODIC must be 0 or 1")

    if not is_open:
        require(not p["PERIODIC"] or (p["CURV"] == 0 and p["LAYER"] == 0),
                "PERIODIC=1 requires CURV=LAYER=0")
        require(p["MODE"] > p["BAND"] and p["MODE"] + p["BAND"] < nz//2,
                "Require MODE > BAND and MODE + BAND < NZ // 2")
        return p

    for key, value in GEOMETRY.items():
        require(p[key] == value, f"Open-boundary diagnostics require {key}={value}")
    require(p["DIR_K"] == 1 and p["PERIODIC"] == p["PS"] == p["TS"] == 0,
            "Open runs require DIR_K=1, PERIODIC=PS=TS=0")
    require(p["NH"] > 0 and p["PROBE"] > 0, "Open runs require NH > 0 and PROBE > 0")
    require(p["ENDS"] in (1, 2), "ENDS must be 1 or 2")
    require(p["INCOMING"] in (0, 1) and p["MASK_HOT"] in (0, 1),
            "INCOMING and MASK_HOT must be 0 or 1")
    arrivals = 80 * p["ENDS"]
    require(n0 + arrivals * p["STEPS"] <= INT_MAX, "Too many arrivals for 32-bit counters")
    require(0 < p["RESERVE"] <= 1 and math.ceil(n0*p["RESERVE"]) >= arrivals,
            "RESERVE must be in (0, 1] and provide at least one step of inflow slots")
    return p
