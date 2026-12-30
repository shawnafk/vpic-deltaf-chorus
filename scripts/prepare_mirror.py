"""Adapt pinned VPIC-Kokkos to a single-rank equatorial mirror in Ωe0=c=|qe|=me=1 units.
Run: python3 prepare_mirror.py /path/to/vpic-kokkos (private working copy only)."""
import sys
from pathlib import Path
root=Path(sys.argv[1])
def replace_once(s,a,b):
    if s.count(a)!=1: raise ValueError(a)
    return s.replace(a,b)
for name in ['advance_p','uncenter_p']:
    src=root/'src/species_advance/standard'/(name+'.cc')
    s=src.read_text()
    if 'CHORUS_MIRROR' in s:continue
    s='#include <cstdlib>\n'+s
    param="""  // CHORUS_MIRROR: background B is external to Maxwell; transverse fields are evolved.
  const float mirror_a = std::getenv("CURV") ? std::atof(std::getenv("CURV")) : 0.f;
  const float zleft0 = g->z0, dzcell = g->dz;
  const int izstride = g->sz;
"""
    if name=='advance_p':
        p=s.index('void advance_p_kokkos_gpu(') if 'void advance_p_kokkos_gpu(' in s else s.index('advance_p_kokkos_gpu(')
        split=s.index('  constexpr float one ',p)
        s=s[:split]+param+s[split:]
        a='    float cbz  = f_cbz + dz*f_dcbzdz;'
        idx=s.index('    v0   = qdt_2mc/sqrtf',s.index(a,split))
        # Approximate centered momentum for gradient force with a predictor half rotation.
        hook="""    const float zax = zleft0+(ii/izstride-0.5f+0.5f*dz)*dzcell;
    const float ext = 1.f+mirror_a*zax*zax;
    const float grad = mirror_a*zax/ext;
    const float half_angle = -qdt_2mc * ext/sqrtf(1.f+ux*ux+uy*uy+uz*uz);
    cbx -= (uy + half_angle*ux)*grad;
    cby += (ux - half_angle*uy)*grad;
    cbz += ext;
"""
        s=s[:idx]+hook+s[idx:]
    else:
        s=replace_once(s,'float qdt_2mc_c\n)','float qdt_2mc_c, const grid_t* g\n)')
        s=replace_once(s,'k_interp, np, qdt_2mc);','k_interp, np, qdt_2mc, sp->g);')
        s=replace_once(s,'  // Particle defines',param+'  // Particle defines')
        a='    l_cbz  = f_cbz + p_dz*f_dcbzdz;'
        s=replace_once(s,a,a+"""
    const float zax = zleft0+(ii/izstride-0.5f+0.5f*p_dz)*dzcell;
    const float ext = 1.f+mirror_a*zax*zax;
    l_cbx -= p_uy*mirror_a*zax/ext;
    l_cby += p_ux*mirror_a*zax/ext;
    l_cbz += ext;""")
    src.write_text(s)
cuda=root/'kokkos/core/src/Cuda/Kokkos_CudaSpace.cpp'
s=cuda.read_text()
a='ptr, bytes, space.cuda_device(), space.cuda_stream()));'
if a in s:
    s=replace_once(s,a,'''ptr, bytes,
#if CUDART_VERSION >= 13000
        cudaMemLocation{cudaMemLocationTypeDevice, space.cuda_device()}, 0,
#else
        space.cuda_device(),
#endif
        space.cuda_stream()));''')
    cuda.write_text(s)
