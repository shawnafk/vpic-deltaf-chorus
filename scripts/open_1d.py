"""Add non-reflecting particle reservoirs and one-way field projection."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parents[1]/'src'
obj=Path(sys.argv[1])
src=(obj/'local_push.cc').read_text()
idx=src.index('advance_p_deltaf(')
tail=src[idx:]
def once(s,a,b):
    if s.count(a)!=1: raise ValueError(a)
    return s.replace(a,b)
def splice(s,a,b,new):
    i=s.index(a)
    j=s.index(b,i+len(a))
    return s[:i]+new+s[j:]
tail=once(tail,'  auto *df = chorus_df::state;', '''  if(nx!=1 || ny!=1 || g->bc[BOUNDARY(0,0,-1)]!=absorb_fields ||
     g->bc[BOUNDARY(0,0,1)]!=absorb_fields)
      Kokkos::abort("Local z-push requires local reflective particles at physical ends");
  const float inv_dz=g->rdz;
  auto *df = chorus_df::state;''')
tail=once(tail,'  Kokkos::deep_copy(k_nm, 0);','  // Local drift has no outgoing movers.')
tail=splice(tail,'    auto  k_field_scatter_access','    float ux   = p_ux;', '''    float dz=p_dz;
    int ii=pii;
    float hax=qdt_2mc*(f_ex+dz*f_dexdz);
    float hay=qdt_2mc*(f_ey+dz*f_deydz);
    float haz=0.f;
    float cbx=f_cbx, cby=f_cby, cbz=0.f;
''')
tail=splice(tail,'    /**/                                      // Get norm displacement','#ifdef VPIC_ENABLE_HIERARCHICAL\n  }\n  });',(here/'zstreak.inc').read_text())
tail=once(tail,'  Kokkos::Experimental::contribute(k_field, k_f_sv);','')
tail=once(tail,'  k_field_sa_t k_f_sv = Kokkos::Experimental::create_scatter_view<>(k_field);','')
tail=once(tail,'  KOKKOS_TOC( advance_p, 1);','  KOKKOS_TOCN( advance_p, 1);')
tail=splice(tail,'  float cx = 0.25','  #define p_dx','')
s=src[:idx]+tail
step=(obj/'local_step.cc').read_text()
step=step.replace('  ParticleCompressor<> compressor;','').replace('KOKKOS_TOC(', 'KOKKOS_TOCN(')


def sub(s,a,b):
    if s.count(a)!=1:raise ValueError((a,s.count(a)))
    return s.replace(a,b)
s=sub(s,'#include "deltaf.hpp"','#include "deltaf.hpp"\n#include "pool.hpp"\nnamespace openbc {Pool *pool=nullptr;}')
s=s.replace('Local z-push requires local reflective particles','Open z-push requires local absorbing particles')
s=sub(s,'  auto ell_df = df->ell;', '''  auto ell_df = df->ell;
  auto* reservoir=openbc::pool;
  if(!reservoir || reservoir->cap!=np)Kokkos::abort("boundary pool mismatch");
  auto ob_free=reservoir->free_id; auto ob_count=reservoir->count;
  auto ob_born=reservoir->born;auto ob_sums=reservoir->totals;
  const int ob_it=df->calls;''')
s=sub(s,'    float dz=p_dz;', '''    if (p_w==0.f)return;
    if(ob_it>0 && (ob_born(p_index)==ob_it || ob_born(p_index)==-ob_it) && ell_df(p_index)!=0.)
        Kokkos::abort("incoming particle not at equilibrium");
    float dz=p_dz;''')
s=sub(s,'''          pos=end;
          p_uz=-p_uz;
          distance=-distance;''',(here/'sink.inc').read_text())
s=s.replace('including any specular wall hits','truncating at the first end wall')
if 'p_uz=-p_uz' in s:raise ValueError('remaining z reflection')
(obj/'open_push.cc').write_text(s)
s=step
s=sub(s,'#define FAK field_array->kernel','#include "projector.hpp"\n#define FAK field_array->kernel')
s=sub(s,'  species_t *sp;', '  static ow::Projector *P=nullptr;\n  species_t *sp;')
s=sub(s,'  FAK->advance_b( field_array, 0.5 );','''
  if (step()==0) {
    // chorus.cxx accepts only the positive-k deck, including its default.
    P=new ow::Projector(grid->nz,1);
  }
  if(P) P->currents(field_array);
  FAK->advance_b( field_array, 0.5 );''')
s=sub(s,'  if( species_list ) TIC load_interpolator_array(','''  if(P){
    P->fields(field_array);
    if(step()+1==num_step){
        Kokkos::fence();
        delete P;
        P=nullptr;
    }
  }
  if( species_list ) TIC load_interpolator_array(''')
(obj/'step_ow.cc').write_text(s)
