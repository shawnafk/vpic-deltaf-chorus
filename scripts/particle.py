"""Use the same Kokkos particle loop on CPU and CUDA. Disable the stock dispatch."""
from pathlib import Path
import sys

def once(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError(f"wrong VPIC revision: expected one {old!r}, got {s.count(old)}")
    return s.replace(old, new)

def patch(s):
    start = s.index("advance_p_kokkos_gpu(")
    end = s.index("void\nadvance_p(",start) if "void\nadvance_p(" in s[start:] else len(s)
    gpu = s[start:end]
    # The existing u slots now hold v/c, including in current deposition.
    gpu = once(gpu, "ext/sqrtf(1.f+ux*ux+uy*uy+uz*uz);", "ext;")
    gpu = once(gpu, "qdt_2mc/sqrtf(one + (ux*ux + (uy*uy + uz*uz)));", "qdt_2mc;")
    gpu = once(gpu, "one/sqrtf(one + (ux*ux+ (uy*uy + uz*uz)));", "one;")
    if "sqrt" in gpu:
        raise RuntimeError("unexpected velocity normalization in GPU path")
    gpu = once(gpu, "  // CHORUS_MIRROR:", """  auto *df = chorus_df::state;
  if (!df || np != (int)df->ell.extent(0) || qsp != -1.f)
    Kokkos::abort("delta-f requires one fixed electron species");
  auto ell_df = df->ell;
  const double invpar_df = df->invpar, aniso_df = df->aniso;
  // The markers were sampled at t=0, before VPIC uncentered their velocities.
  const double dell_dt = g->dt * (df->calls++ == 0 ? 0.5 : 1.0);
  // CHORUS_MIRROR:""")
    gpu = once(gpu, "    float q    = p_w;", """    float q    = p_w;
    const float df_x0=ux, df_y0=uy, df_z0=uz;
    const float wave_bx=cbx, wave_by=cby;""")
    gpu = once(gpu, "    p_ux = ux;", """    const double rate = chorus_df::source(
        0.5*(df_x0+ux), 0.5*(df_y0+uy), 0.5*(df_z0+uz),
        hax/qdt_2mc, hay/qdt_2mc, wave_bx, wave_by, ext, invpar_df, aniso_df);
    const double log_ratio = ell_df(p_index) + dell_dt*rate;
    ell_df(p_index) = log_ratio;
    const float delta_w = (float)chorus_df::signed_weight(log_ratio);
    if (!(delta_w <= 1.f && delta_w >= -3.4028234e38f))
      Kokkos::abort("non-finite delta-f weight");
    p_ux = ux;""")
    gpu = once(gpu, "      q *= qsp;", "      q *= qsp * delta_w;")
    # move_p_kokkos reads the original p_w itself on every streak.
    gpu = once(gpu, "rangel, rangeh, qsp, cx, cy, cz, nx, ny, nz ) )\n      {",
            """rangel, rangeh, qsp*delta_w, cx, cy, cz, nx, ny, nz ) )
      {
        Kokkos::abort("nonlocal mover would break delta-f marker identity");""")
    pre = once(s[:start], '#include "../../vpic/kokkos_tuning.hpp"', '''#include "../../vpic/kokkos_tuning.hpp"
#include "deltaf.hpp"
#if defined(VPIC_ENABLE_HIERARCHICAL) || defined(VPIC_ENABLE_TEAM_REDUCTION) || defined(VPIC_ENABLE_VECTORIZATION)
#error This 1D mover needs a flat Kokkos RangePolicy.
#endif
namespace chorus_df { State *state = nullptr; }''')
    # This upstream function is implemented using Kokkos::parallel_for. Its
    # original name is historical. Route both backends through the same
    # nonrelativistic implementation, including the initial half step.
    tail = s[end:]
    i = tail.index("  #ifdef USE_GPU")
    j = tail.index("  KOKKOS_TIC();", i)
    if "advance_p_kokkos_unified" not in tail[i:j]:
        raise ValueError("Unexpected VPIC dispatch")
    tail = tail[:i] + "  #define ADVANCE_P advance_p_deltaf\n" + tail[j:]
    return pre + gpu.replace("advance_p_kokkos_gpu(", "advance_p_deltaf(") + tail

if __name__ == "__main__":
    src, dst, ini, nr_ini = map(Path,sys.argv[1:])
    if {src.resolve(), ini.resolve()} & {dst.resolve(),nr_ini.resolve()}:
        raise ValueError("do not overwrite VPIC sources")
    dst.write_text(patch(src.read_text()))

    # Initial backward half-step must use the same nonrelativistic rotation.
    uncenter = once(ini.read_text(),
        "qdt_4mc/(float)sqrt(one + (p_ux*p_ux + (p_uy*p_uy + p_uz*p_uz)));", "qdt_4mc;")
    if "CHORUS_MIRROR" not in uncenter or "sqrt" in uncenter:
        raise RuntimeError("unrecognized uncenter_p")
    nr_ini.write_text(uncenter)
