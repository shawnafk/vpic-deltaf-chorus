#pragma once
#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdint>

// W==0 denotes an empty slot. The physical hot density must be positive.
// No VPIC sorting, host movers, collisions or persistent slot-based tracks.
namespace openbc {
struct Pool {
    Kokkos::View<int*> free_id, count, born;
    Kokkos::View<double*> totals;
    int n0,cap,ends;
    double lambda,va,sig,W;
    uint64_t seed;
    Pool(int n,int slots,int mode,double rate,double pa,double pe,double mass,uint64_t rs):
       free_id("empty marker slots",slots),count("open boundary counters",9),
       born("birth step by side",slots),totals("open boundary integrals",14),
       n0(n),cap(slots),ends(mode),lambda(rate),va(pa),sig(pe),W(mass),seed(rs) { initialize(slots,n); }
    void initialize(int slots,int n) {
         auto stack=free_id;auto ct=count;
         Kokkos::parallel_for("reserve empty slots",slots-n,KOKKOS_LAMBDA(int i){
             if(i==0)ct(0)=slots-n;
             stack(i)=n+i;
         });
    }
};
extern Pool* pool;

// Stateless sampling, indexed by the injected serial number, not the recycled
// slot or the order of GPU thread arrivals. Top 32 bits converted to (0,1).
KOKKOS_INLINE_FUNCTION
double draw(uint64_t n,uint64_t seed){
    uint64_t z=seed+(n+1)*0x9e3779b97f4a7c15ULL;
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return (double((z^(z>>31))>>32)+.5)/4294967296.;
}
}
