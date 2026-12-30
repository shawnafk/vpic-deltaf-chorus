"""Direct signed-weight diagnostics for the uniform nonlinear regression."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from linear_check import linear

def load(p):
    return np.fromfile(p,'<f4').reshape(-1,6).astype(float)

def logf(v,c):
    return -.5*((v[:,0]**2+v[:,1]**2)/c['vpe']**2+v[:,2]**2/c['vpa']**2)

def centered(p,f,c):
    # Undo VPIC's homogeneous backward half rotation and electric half kick.
    j=(p[:,0]/c['dz']+c['nz']/2)%c['nz']
    l=np.floor(j).astype(int)%c['nz']
    frac=(j-np.floor(j))[:,None]
    e=(1-frac)*f[l,2:]+frac*f[(l+1)%len(f),2:]
    u=p[:,1:4].copy()
    u[:,:2]-=.5*c['dt']*e
    b=np.column_stack([f[l,:2],np.ones(len(l))])
    d=np.linalg.norm(b,axis=1,keepdims=True)
    a=b/d
    phi=.5*d*c['dt']
    return u*np.cos(phi)+np.cross(a,u)*np.sin(phi)+a*(a*u).sum(1,keepdims=True)*(1-np.cos(phi))

def analyze(path):
    c=json.loads((path/'config.json').read_text())
    if not c['periodic'] or c['curv'] or c['relativistic'] or c['beta']:
        raise ValueError('Use the uniform, periodic, nonrelativistic nonlinear test')
    nz=c['nz']
    files=sorted(path.glob('hot_*.f32'))
    if len(files)<3 or files[0].name!='hot_00000000.f32':
        raise ValueError('Require initial and at least two subsequent full snapshots')
    f=np.fromfile(path/'fields.f32','<f4').reshape(-1,nz,4).astype(float)
    t=np.arange(len(f))*c['dt']*c['fstride']
    z=(np.arange(nz)+.5-nz/2)*c['dz']
    th=linear(c)
    k=th['k']
    b=f[:,:,0]+1j*f[:,:,1]
    mode=b@np.exp(1j*k*z)/nz
    purity=abs(mode)**2/np.mean(abs(b)**2,axis=1)
    phase=np.unwrap(np.angle(mode))
    ref=load(files[0])
    l0=logf(centered(ref,f[0],c),c)
    rows=[]
    panels=[]
    for fn in files[1:]:
        n=int(fn.stem.split('_')[-1])
        idx=n//c['fstride']
        if idx*c['fstride']!=n:
            raise ValueError("Align particle snapshots with fields")
        p=load(fn)
        if np.any(p[:,4]!=ref[:,4]):
            raise ValueError('Macro-weight changed')
        ell=logf(p[:,1:4],c)-l0
        w=p[:,5]
        direct=-np.expm1(ell)
        scale=np.linalg.norm(direct)
        rel=lambda a: float(np.linalg.norm(a-direct)/scale)
        row=dict(step=n,time=float(t[idx]),power_fraction=float(purity[idx]),
                 wmin=float(w.min()),wmax=float(w.max()),relative_l2=rel(w),
                 linearized_weight_relative_l2=rel(-ell),r=float(np.corrcoef(w,direct)[0,1]))
        rows.append(row)
        if row['power_fraction']<.95 or len(panels)>=2:
            continue
        # v,w are half a step behind z. In a periodic domain exp(ikL)=1.
        zhalf=p[:,0]-.5*c['dt']*p[:,3]
        phasehalf=np.interp(t[idx]-.5*c['dt'],t,phase)
        angle=np.angle(-(p[:,1]+1j*p[:,2])*np.exp(1j*(k*zhalf-phasehalf)))
        vr=(th['omega_L']-1)/k
        spec=dict(bins=(48,56),range=((-1,1),(vr-.07,vr+.07)))
        def hist(weights=None):
            return np.histogram2d(angle/np.pi,p[:,3],weights=weights,**spec)[0]
        signal=hist(p[:,4]*w)
        density=hist(p[:,4])
        h=np.divide(signal,density,out=np.full_like(signal,np.nan),where=(hist()>=6)&(density>0))
        panels.append((row,h.T,vr))
    report=dict(description='Delta-f weight versus independent f0 ratio using fixed slot identity. Uniform field only.',
                convention='Angle = arg(vx+i vy) - arg(B_m) - pi, evaluated at n-1/2. Binned value is sum(W w)/sum(W).',
                snapshots=rows)
    (path/'weight_check.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if len(panels)!=2:
        raise ValueError('Need two predominantly single-mode frames for the phase-space comparison')
    fig=plt.figure(figsize=(12,6.4),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[.86,1.32])
    a=fig.add_subplot(grid[0,0])
    a.semilogy(t,abs(mode),label='Seeded mode',color='#12527d',lw=2)
    a.semilogy(t,np.sqrt(np.mean(abs(b)**2,axis=1)),ls='--',label='All modes (rms)',color='#bc6424')
    a.set(xlabel=r'$\Omega_0 t$',ylabel=r'$B/B_0$',title='A    Nonlinear wave evolution')
    a.legend(frameon=False,fontsize=9)
    a.grid(alpha=.14)
    d=fig.add_subplot(grid[0,1])
    x=[r['time'] for r in rows]
    for key,lab,col in [('linearized_weight_relative_l2',r'Linearized $-\ell$','#bc6424'),
                         ('relative_l2',r'VPIC $-\mathrm{expm1}(\ell)$','#12527d')]:
        d.semilogy(x,[r[key] for r in rows],'-o',color=col,label=lab)
    d.set(xlabel=r'$\Omega_0 t$',ylabel='Relative error vs. direct ratio',title='B    Independent check using particle velocities')
    d.grid(alpha=.14); d.legend(frameon=False,fontsize=9,loc='center right')
    lim=max(np.nanpercentile(abs(h),99.5) for _,h,_ in panels)
    axes=[]
    for j,(row,h,vr) in enumerate(panels):
        ax=fig.add_subplot(grid[1,j]); axes.append(ax)
        im=ax.imshow(h,origin='lower',aspect='auto',extent=(-1,1,vr-.07,vr+.07),
                     cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
        ax.axhline(vr,ls=':',lw=1,c='black')
        ax.set(xlabel=r'$(\phi_v-\phi_{B,m}-\pi)/\pi$',ylabel=r'$v_\parallel/c$',
               title=f"{'CD'[j]}    t = {row['time']:g}    |    mode power {100*row['power_fraction']:.2f}%")
    fig.colorbar(im,ax=axes,label=r'$\sum W w\,/\,\sum W$',shrink=.86)
    fig.suptitle('Signed hot-electron weights   /   uniform guide field, single-mode initialization',
                 fontsize=14,color='#14354c')
    fig.savefig(path/'phase_space.png',dpi=165)
    plt.close(fig)
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    for row in analyze(parser.parse_args().run):
        print(row)
