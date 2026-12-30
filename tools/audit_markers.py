#!/usr/bin/env python3
"""Independent 1D VPIC delta-f marker and transverse current checks (NumPy).

python3 -B tools/audit_markers.py RUN [RUN ...]
python3 -B tools/audit_markers.py --self-test

Each RUN receives markers.json. No pusher, deposition or analysis routines are
imported from VPIC. This check assumes one cell in x,y, unit transverse area,
electrons with q=-1 and constant positive macro-weight W, and no sorting.
The snapshot columns are z, vx, vy, vz, W, delta_w in Newtonian units.
Velocity and delta_w in a dump at step n are from n-1/2. The charge used
throughout the straight drift is -W*delta_w. The method verifies deposition,
not the equation that generated delta_w or a three-dimensional charge law.
"""
import argparse
import json
from pathlib import Path
import re
import numpy as np

CHUNK = 131072


def frames(path, shape):
    count, leftover = divmod(path.stat().st_size, int(np.prod(shape))*4)
    if not count or leftover:
        raise ValueError(f'{path}: empty or incomplete float32 frame')
    return np.memmap(path, mode='r', dtype='<f4', shape=(count, *shape))


def norm(x):
    return float(np.sqrt(np.sum(np.square(x, dtype=np.float64), dtype=np.float64)))


def ratio(n, d):
    return float(n/d) if d > 0 else None


def compare(calc, saved):
    """RMS of two-component vector per site. Relative L2 uses saved as denominator."""
    calc = np.asarray(calc, dtype=float).reshape(-1, 2)
    saved = np.asarray(saved, dtype=float).reshape(-1, 2)
    r = calc-saved
    n = np.sqrt(len(r))
    a, b, err = norm(calc), norm(saved), norm(r)
    dot = np.sum(calc*saved)
    return dict(reference_rms=float(b/n), reconstructed_rms=float(a/n),
                error_rms=float(err/n), relative_l2=ratio(err,b),
                peak_abs_component=float(abs(r).max()), cosine=ratio(dot,a*b),
                gain=ratio(dot,b*b))


def cic(end, drift, current, nz):
    """Integrate nodal hats along one drift in grid coordinates.

    With |drift|<1 a track touches at most two adjacent cells. A crossing
    track deposits triangular integrals on its two outer nodes, and the
    remaining fraction on the shared node. The start can be outside [0,nz)
    for a periodic wrap. Fold indices only after computing the integrals.
    Transverse quadrant corrections cancel for a single periodic x,y cell.
    """
    # Newtonian velocities are unrestricted. Split the exceptional long
    # trajectories into exact equal-time pieces before integrating each piece.
    wide = abs(drift)>=1.
    if np.any(wide):
        normal = ~wide
        same,crossed,ncross,nwrap = cic(end[normal],drift[normal],current[normal],nz)
        for e,d,amp in zip(end[wide],drift[wide],current[wide]):
            count = int(abs(d))+1
            if count>1000000:
                raise ValueError('Unphysical trajectory length; check units')
            ends = e-d*np.arange(count)/count
            a,b,_,_ = cic(ends,np.full(count,d/count),
                           np.broadcast_to(amp/count,(count,2)),nz)
            crossed += a+b
            ncross += 1
            nwrap += int((e-d<0) or (e-d>=nz))
        return same,crossed,ncross,nwrap
    start = end-drift
    lo = np.minimum(start,end)
    hi = np.maximum(start,end)
    i = np.floor(lo).astype(np.int64)
    cross = hi > i+1
    left = 1-((lo-i)+(hi-i))*.5
    right = np.zeros_like(left)
    j = i[cross]+1
    d = abs(drift[cross])
    left[cross] = .5*(j-lo[cross])**2/d
    right[cross] = .5*(hi[cross]-j)**2/d
    middle = 1-left-right

    def bin_nodes(index, vals):
        return np.column_stack([np.bincount(index % nz, weights=v, minlength=nz)
                                for v in vals.T])

    inner = ~cross
    a = bin_nodes(i[inner],current[inner]*left[inner,None])
    a += bin_nodes(i[inner]+1,current[inner]*middle[inner,None])
    b = bin_nodes(j-1,current[cross]*left[cross,None])
    b += bin_nodes(j,current[cross]*middle[cross,None])
    b += bin_nodes(j+1,current[cross]*right[cross,None])
    return a,b,int(cross.sum()),int(np.count_nonzero((start<0)|(start>=nz)))


def invariants(p,c):
    z,x,y,vz = p[:,:4].astype(float).T
    perp2 = x*x+y*y
    return perp2/(2*(1+c['curv']*z*z)), perp2+vz*vz


def drift_stats(ref, final):
    diff = np.abs(final-ref)
    nonzero = ref > 0
    delta = diff[nonzero]/ref[nonzero]
    result = dict(initial_mean=float(ref.mean()), final_mean=float(final.mean()),
                  max_absolute_change=float(diff.max()), n_zero_initial=int((~nonzero).sum()))
    if delta.size:
        for q,v in zip(('p50','p95','p99','p99.9','max'),
                       np.percentile(delta,[50,95,99,99.9,100])):
            result[q] = float(v)
    return result


def audit_snapshot(p,step,c,ref):
    nz,dt,dz = c['nz'],c['dt'],c['dz']
    same = np.zeros((nz,2))
    crossed = np.zeros_like(same)
    particle_sum = np.zeros(2)
    crossings = wraps = 0
    max_weight = power = sum_w = 0.
    Wmin, Wmax = np.inf, 0.
    for start in range(0,len(p),CHUNK):
        part = p[start:start+CHUNK].astype(float)
        if not np.isfinite(part).all():
            raise ValueError(f'Nonfinite particle at step {step}')
        z,vx,vy,vz,W,w = part.T
        if np.min(W)<0 or (np.min(W)==0 and c['wpe']*c['nh']>0):
            raise ValueError(f'Invalid physical marker weight W at step {step}')
        if np.max(abs(z)) > .5*dz*nz*(1+2.e-6):
            raise ValueError(f'z outside the centered periodic domain at step {step}')
        Wmin, Wmax = min(Wmin,float(W.min())), max(Wmax,float(W.max()))
        max_weight = max(max_weight,float(abs(w).max()))
        power += float((w*w).sum())
        sum_w += float(w.sum())
        if ref is None:
            continue
        # VPIC deposits before multiplying transverse J by the flux-tube b(z).
        jp = (-W*w)[:,None]*part[:,1:3]
        end = (z+.5*nz*dz)/dz
        drift = dt/dz*vz
        a,b,n,nwrap = cic(end,drift,jp,nz)
        same += a
        crossed += b
        particle_sum += jp.sum(axis=0)
        crossings += n
        wraps += nwrap
    info = dict(step=step,t=step*dt,markers=len(p),W_min=Wmin,W_max=Wmax,
                signed_weight_mean=sum_w/len(p),signed_weight_rms=float(np.sqrt(power/len(p))),
                signed_weight_peak_abs=max_weight)
    if ref is None:
        return info
    nodes = (np.arange(nz)-nz/2)*dz
    tube = 1+c['curv']*nodes**2
    same *= tube[:,None]/dz
    crossed *= tube[:,None]/dz
    calc = same+crossed
    saved = ref[:,:2].astype(float)
    cold = ref[:,2:].astype(float)
    saved_sum = dz*np.sum(saved/tube[:,None],axis=0)
    calc_sum = dz*np.sum(calc/tube[:,None],axis=0)
    denom = dz*np.sum(np.hypot(saved[:,0],saved[:,1])/tube)
    # At near-zero net current use sum of local vector magnitudes as the scale.
    info.update(current_step=step-.5,crossing_z=crossings,periodic_wrap_z=wraps,
                crossing_fraction=crossings/len(p),hot=compare(calc,saved),
                hot_without_z_crossers=compare(same,saved),
                error_over_crossing_signal=ratio(norm(calc-saved),norm(crossed)),
                total_using_saved_cold=compare(calc+cold,saved+cold),
                integrated_hot=dict(particle=particle_sum.tolist(),grid=saved_sum.tolist(),
                    absolute_error=norm(saved_sum-particle_sum),
                    error_over_integrated_magnitude=ratio(norm(saved_sum-particle_sum),denom),
                    reconstruction_sum_error=norm(calc_sum-particle_sum)))
    return info


def ampere(f0,f1,c):
    """Current at n-1/2 inferred from consecutive fields via the Yee half-step."""
    dz,dt = c['dz'],c['dt']
    e0 = f0[:,:,2:]
    grad = (np.roll(e0,-1,axis=1)-e0)/dz
    bhalf = f0[:,:,:2]+.5*dt*np.stack((grad[:,:,1],-grad[:,:,0]),axis=2)
    db = (bhalf-np.roll(bhalf,1,axis=1))/dz
    return np.stack((-db[:,:,1],db[:,:,0]),axis=2)-(f1[:,:,2:]-e0)/dt


def cold_residual(old,new,field,c):
    """Residual of the implicit midpoint equation, retaining half-step currents."""
    z = (np.arange(c['nz'])-.5*c['nz'])*c['dz']
    half_Bdt = .5*c['dt']*(1+c['curv']*z*z)
    summed = new+old
    rot = np.stack((-summed[:,:,1],summed[:,:,0]),axis=2)
    return (new-old) - half_Bdt[None,:,None]*rot - c['wpe']**2*c['dt']*field[:,:,2:]


def audit(run):
    c = json.loads((run/'config.json').read_text())
    if c.get('relativistic') is not False:
        raise ValueError('Expected a nonrelativistic run with "relativistic": false')
    n,nz = int(c['nz'])*int(c['hot']),int(c['nz'])
    fs = int(c['fstride'])
    if min(n,nz,c['dz'],c['dt'],fs)<=0:
        raise ValueError('Invalid dimensions or time step')
    periodic = bool(c['periodic'])
    F = frames(run/'fields.f32',(nz,4))
    J = frames(run/'currents.f32',(nz,4))
    if len(F)!=len(J):
        raise ValueError(f'Current and field frame counts differ: {len(J)} vs {len(F)}')
    peak = jpeak = 0.
    per = []
    cold = []
    for i in range(0,len(F),128):
        f = F[i:i+128]
        a = max(i,1)
        j = J[a:i+128]
        if not np.isfinite(f).all() or not np.isfinite(j).all():
            raise ValueError('Field or non-initial current is not finite')
        peak = max(peak,float(abs(f).max()))
        if len(j):
            jpeak = max(jpeak,float(abs(j).max()))
        if periodic and fs==1 and len(j):
            # Blockwise sums avoid materializing four full space-time arrays.
            calc = ampere(F[a-1:a-1+len(j)].astype(float),F[a:a+len(j)].astype(float),c)
            total = j[:,:,:2].astype(float)+j[:,:,2:].astype(float)
            per.append((norm(calc-total)**2,norm(total)**2,float(abs(calc-total).max())))
            lo = max(a,2)  # Frame 0 has no usable drift current.
            hi = a+len(j)
            if hi>lo:
                old = J[lo-1:hi-1,:,2:].astype(float)
                new = J[lo:hi,:,2:].astype(float)
                residual = cold_residual(old,new,F[lo-1:hi-1].astype(float),c)
                cold.append((norm(residual)**2,norm(new-old)**2,float(abs(residual).max())))
    out = dict(nz=nz,nframes=len(F),last_field_step=(len(F)-1)*fs,relativistic=False,
               periodic=periodic,max_abs_field=peak,max_abs_current=jpeak,
               method='Reconstruct Jhot via per-streak integrated CIC at z nodes from end z and half-step v,w. Fold periodic wraps and multiply once by b(z).',
               notes=['Frame 0 has no drift current. Nonperiodic marker checks omit wall reflections.',
                      'The integrated hot-current comparison divides the saved nodal current by b(z).',
                      'total_using_saved_cold reuses the saved cold current. Only ampere_total checks both species against fields.',
                      'Null relative errors indicate a zero reference. Particle positions are rounded to float32.'])
    if per:
        err,signal,mx = np.array(per).T
        out['ampere_total'] = dict(relative_l2=ratio(np.sqrt(err.sum()),np.sqrt(signal.sum())),
                                    max_abs_component=float(mx.max()),nsteps=len(F)-1)
    else:
        out['ampere_total'] = None
        out['notes'].append('Ampere closure requires periodic, undamped data saved every timestep.')
    out['cold_midpoint'] = None
    if cold:
        err,signal,mx = np.array(cold).T
        out['cold_midpoint'] = dict(relative_to_increment_l2=ratio(np.sqrt(err.sum()),np.sqrt(signal.sum())),
                                    max_abs_component=float(mx.max()),nsteps=len(F)-2)
    paths = {int(m.group(1)):f for f in sorted(run.glob('hot_*.f32'))
             if (m:=re.fullmatch(r'hot_(\d{8})\.f32',f.name))}
    if not paths and c.get('pstride',0)>0:
        raise ValueError(f'No hot marker snapshots in {run}')
    def load(step):
        p = frames(paths[step],(6,))
        if len(p)!=n:
            raise ValueError(f'Expected {n} markers at step {step}, found {len(p)}')
        return p
    results = []
    initial = load(0) if 0 in paths else None
    for step in sorted(paths):
        ref = J[step//fs] if periodic and step and not step%fs and step//fs<len(J) else None
        p = load(step)
        info = audit_snapshot(p,step,c,ref)
        if initial is not None:
            info['W_changed'] = int(np.count_nonzero(p[:,4]!=initial[:,4]))
        results.append(info)
    out['snapshots'] = results
    checked = [r for r in results if 'hot' in r]
    hoterr = sum(r['hot']['error_rms']**2 for r in checked)
    normref = sum(r['hot']['reference_rms']**2 for r in checked)
    dropped = sum(r['hot_without_z_crossers']['error_rms']**2 for r in checked)
    out['pooled'] = dict(checked=len(checked),
          first_step=checked[0]['step'] if checked else None,
          last_step=checked[-1]['step'] if checked else None,
          hot_relative_l2=ratio(np.sqrt(hoterr),np.sqrt(normref)),
          dropping_crossers_relative_l2=ratio(np.sqrt(dropped),np.sqrt(normref)),
          total_crossing_z=sum(r['crossing_z'] for r in checked),
          total_wrap_z=sum(r['periodic_wrap_z'] for r in checked),
          max_abs_component=max((r['hot']['peak_abs_component'] for r in checked),default=None),
          max_integrated_hot_abs_error=max((r['integrated_hot']['absolute_error'] for r in checked),default=None))
    if initial is not None and max(paths)>0:
        last = max(paths)
        final = load(last)
        mu0,v20 = invariants(initial,c)
        mu1,v21 = invariants(final,c)
        out['invariants'] = dict(first_step=0,last_step=last,
                zero_field_at_saved_frames=peak==0,mu=drift_stats(mu0,mu1),v2=drift_stats(v20,v21),
                note='Same slot comparison assumes fixed ordering. Only a no-wave run tests invariance. z and v are half a timestep apart.')
    else:
        out['invariants'] = None
    (run/'markers.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(run, json.dumps(out['pooled'],allow_nan=False))
    if out['ampere_total'] is not None:
        print('Ampere',out['ampere_total'])
    if out['invariants'] is not None and peak==0:
        print('No-wave invariants',out['invariants'])
    return out


def self_test():
    # Independent oracle integrates each straight piece by trapezoidal hats.
    rng = np.random.default_rng(117)
    nz = 8
    end = np.r_[.1,7.9,3.,0.,4.25,4.6,2.7,rng.uniform(0,nz,500)]
    step = np.r_[.3,-.3,.3,0.,.71,2.4,-1.7,rng.uniform(-.9,.9,500)]
    charge = rng.normal(size=(len(end),2))
    x,y,n,m = cic(end,step,charge,nz)
    oracle = np.zeros_like(x)
    for last,d,j in zip(end,step,charge):
        first = last-d
        cuts = [0.,1.]
        if d:
            for k in range(-1,nz+2):
                part = (k-first)/d
                if 0<part<1:
                    cuts.append(part)
        cuts.sort()
        for l,r in zip(cuts,cuts[1:]):
            for theta in (l,r):
                z=first+d*theta
                k=int(np.floor(z))
                oracle[k%nz] += j*(1-z+k)*(r-l)*.5
                oracle[(k+1)%nz] += j*(z-k)*(r-l)*.5
    np.testing.assert_allclose(x+y,oracle,rtol=1.e-12,atol=1.e-12)
    np.testing.assert_allclose((x+y).sum(0),charge.sum(0),atol=1.e-12)
    assert n>0 and m>0
    # A single Newtonian marker crosses the origin of a periodic grid.
    cfg=dict(nz=nz,dz=.25,dt=.125,wpe=5.,nh=.02,curv=0.)
    p=np.array([[-.975,1.1,.2,.6,2.,.1]])
    j=np.zeros((nz,4))
    j[[7,0,1],:2]=np.outer([.2**2/.6,1.-.05/.6,.1**2/.6],[-.88,-.16])
    result=audit_snapshot(p,1,cfg,j)
    assert result['hot']['relative_l2']<1.e-12 and result['periodic_wrap_z']==1
    field0=np.zeros((1,nz,4))
    field1=field0.copy()
    field1[0,:,2:]=-cfg['dt']*j[:,:2]
    np.testing.assert_allclose(ampere(field0,field1,cfg)[0],j[:,:2])
    print('Newtonian CIC self-test passed: signed drift, face hits, multi-cell, wrap, normalized current and Ampere.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',nargs='*',type=Path)
    cli.add_argument('--self-test',action='store_true')
    args = cli.parse_args()
    if args.self_test:
        self_test()
    if not args.run and not args.self_test:
        cli.error('provide at least one run directory')
    for folder in args.run:
        audit(folder)
