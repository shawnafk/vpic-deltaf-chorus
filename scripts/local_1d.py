"""Specialize VPIC halo exchange only for the 1x1xNz, one-rank transverse deck.

Use the stock field operators and local absorbing boundary. The usual separate
build remains available as a reference. No other deck may use these objects.
"""
from pathlib import Path
import sys

def replace_body(src,signature,body):
    if src.count(signature)!=1:
        raise ValueError("Incompatible VPIC function "+signature)
    first=src.index('{',src.index(signature))
    end=src.index('\n}',first)
    return src[:first+1]+'\n'+body+src[end:]

def main(root,out):
    remote=(root/'field_advance/standard/remote.cc').read_text()
    remote=replace_body(remote,"\nkokkos_begin_remote_ghost_tang_b(",r"""
    // Nonzero curls only have z derivatives. Transverse ghost values multiply
    // zero. The original k_local_ghost_tang_b handles the two absorbing faces.
    if (g->nx!=1 || g->ny!=1)
        Kokkos::abort("local halo requires a single 1D rank");
    if (g->bc[BOUNDARY(0,0,-1)]>=0) {
        auto f=fa->k_f_d;
        const int nz=g->nz;
        Kokkos::parallel_for("periodic tangential B",9,KOKKOS_LAMBDA(int i) {
            f(i,field_var::cbx)=f(9*nz+i,field_var::cbx);
            f(i,field_var::cby)=f(9*nz+i,field_var::cby);
            f(9*(nz+1)+i,field_var::cbx)=f(9+i,field_var::cbx);
            f(9*(nz+1)+i,field_var::cby)=f(9+i,field_var::cby);
        });
    }""")
    remote=replace_body(remote,"\nkokkos_end_remote_ghost_tang_b(","    // Local copy was submitted on the same stream.")
    remote=replace_body(remote,"\nvoid k_synchronize_jf(",r"""
    auto g=fa->g;
    k_local_adjust_jf(fa,g); // includes factor two at half-volume end nodes
    const int nz=g->nz;
    const bool ring=g->bc[BOUNDARY(0,0,-1)]>=0;
    auto f=fa->k_f_d;
    // Only the central pair is consumed by the transverse current hook.
    // jfx lives on y edges and jfy on x edges. Merge both z seam copies
    // from one thread, then the hook writes all Yee replicas.
    Kokkos::parallel_for("1D J halo",nz+1,KOKKOS_LAMBDA(int j) {
        if(ring && j==nz) return;
        int i=9*(j+1)+4;
        float x=f(i,field_var::jfx)+f(i+3,field_var::jfx);
        float y=f(i,field_var::jfy)+f(i+1,field_var::jfy);
        if(ring && j==0) {
            int last=i+9*nz;
            x+=f(last,field_var::jfx)+f(last+3,field_var::jfx);
            y+=f(last,field_var::jfy)+f(last+1,field_var::jfy);
            f(last,field_var::jfx)=x;
            f(last,field_var::jfy)=y;
        }
        f(i,field_var::jfx)=x;
        f(i,field_var::jfy)=y;
    });""")
    (out/'local_halo.cc').write_text(remote)
    # The pusher aborts on any outbound mover. No host boundary work, particle
    # compression or host current buffer is needed on this special path.
    step=(root/'vpic/advance.cc').read_text()
    first=step.index('  // Copy particle movers back to host')
    last=step.index('  TIC FAK->k_synchronize_jf(',first)
    step=step[:first]+"  // No nonlocal movers or host deposition in this deck.\n"+step[last:]
    (out/'local_step.cc').write_text(step)
    push=(out/'advance_df.cc').read_text()
    first=push.index('  KOKKOS_TIC();\n  // I need to know the number of movers')
    if 'nonlocal mover would break' not in push[:first] or not push.strip().endswith('}'):
        raise ValueError('Missing guard in local pusher')
    (out/'local_push.cc').write_text(push[:first]+"}\n")

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
