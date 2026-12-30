#pragma once
#include <Kokkos_Core.hpp>
#include <cmath>

// Only one species of collisionless, non-sorting hot markers on one Kokkos execution space.
// Each slot keeps its identity, including through local, specular bounces.
namespace chorus_df {
struct State {
    Kokkos::View<double*> ell;        // log(f0/f), at the velocity half-step
    Kokkos::View<float*[4], Kokkos::LayoutRight> jf; // hot x,y and cold x,y
    const double invpar, aniso;
    int calls = 0;
    State(int count, int nz, double pa, double pe)
        : ell("log f0/f",count), jf("currents",nz+1),
          invpar(1/(pa*pa)), aniso(invpar-1/(pe*pe)) {}
};
extern State *state;

// q = -1, E_parallel = 0, u = v (Newtonian). Only perturbations source ell.
// This avoids differencing two large, nearly equal background invariants.
KOKKOS_INLINE_FUNCTION
double source(double x,double y,double z,double ex,double ey,double bx,double by,
              double ext_b,double invpar,double aniso) {
    const double c = aniso/ext_b;
    return (invpar-c)*(x*ex+y*ey) - c*z*(y*bx-x*by);
}

KOKKOS_INLINE_FUNCTION
double signed_weight(double ell) { return -expm1(ell); }
}
