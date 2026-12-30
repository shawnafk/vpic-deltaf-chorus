"""Generate staggered cold WKB data for the positive-k open-boundary deck."""
import json

import numpy as np


def write_profile(out, params):
    """Write B centers, E nodes and cold J at the preceding velocity half step."""
    n, dz, dt = params["NZ"], params["DZ"], params["DT"]
    half_length = 0.5 * n * dz
    z = np.linspace(-half_length, half_length, 2 * n + 1)
    omega, a0 = 0.30328825065, 1.43983570284e-8
    b = 1.0 + params["CURV"] * z**2
    wp2 = params["WPE"] ** 2

    # Yee spatial/temporal modified wavenumber and frequency, with the
    # Crank-Nicolson cold current response. exp(i omega t - i int k dz).
    h = 0.5 * omega * dt
    W, C = 2 * np.sin(h) / dt, np.cos(h)
    K = np.sqrt(W**2 + wp2 * W / (b * C - W))
    k = 2 * np.arcsin(K * dz / 2) / dz
    phase = np.r_[0.0, -np.cumsum((k[1:] + k[:-1]) * (0.25 * dz))]
    phase -= phase[n]
    taper = np.sin(0.5 * np.pi * np.clip((half_length - abs(z)) / params["LAYER"], 0, 1)) ** 2
    A = a0 * taper * np.exp(1j * phase)
    E = -1j * W / C * A
    J = 1j * wp2 * E / (b * C - W) * np.exp(-1j * h)
    B = np.r_[(K * A)[1::2], 0j]
    E, J = E[::2], J[::2]
    zeros = np.zeros(n + 1)
    raw = np.column_stack([B.real, B.imag, E.real, E.imag, J.real, J.imag, zeros, zeros])
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite initial whistler profile")
    raw.astype("<f4").tofile(out / "profile.f32")

    # The zero in the middle disables the volume driver. INCOMING controls
    # the separate left-hand wave boundary.
    (out / "drive.par").write_text(f"{omega} 0 {a0*K[n]}\n")
    source = dict(om=omega, A0=a0, k_eq=K[n], B0=a0*K[n], expected_ratio=0.04,
                  sites=[0, 20, 56], cut_action=0.025, cut_start=20000*dt,
                  admission="80 per enabled end per step; 10 parallel x 2 perpendicular x 4 gyrophases",
                  ambient_density=params["NH"] * wp2,
                  incoming_wave=bool(params["INCOMING"]), hot_current_taper=bool(params["MASK_HOT"]))
    (out / "source.json").write_text(json.dumps(source, indent=2, allow_nan=False) + "\n")
    (out / "controls.txt").write_text(" ".join(
        f"{k}={params[k]}" for k in ("INCOMING", "MASK_HOT", "ENDS")) + "\n")
