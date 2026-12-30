"""Nonrelativistic VPIC delta-f whistler test. Units c = |Omega_e| = B0 = 1.

python3 tools/linear_check.py --theory --mode 7 --nh .02
python3 tools/linear_check.py --self-test
python3 tools/linear_check.py RUN [--fit 80 260] [--smooth 12]

The R-mode root uses exp[i(kz-wt)], Im(w)>0 for growth. The observed
Bx+iBy varies as exp[Im(w)t + i(Re(w)t-kz)] for this same mode.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq, root
from scipy.special import wofz

DEFAULT = dict(nz=256, dz=.05, dt=.02, fstride=10, nh=.02, wpe=5.,
               vpa=.15, vpe=.30, mode=7, curv=0., seed_b=1.e-7, relativistic=False)


def Z(x):
    return 1j * np.sqrt(np.pi) * wofz(x)


def direct_response(w, k, sa, sb):
    """Independent parallel velocity quadratures for Im(w)>0.

    Integrate the Gaussian pole separately from the hot current response.
    Supplying the resonance location avoids missing narrow unstable poles.
    """
    if w.imag<=0:
        raise ValueError('Real-axis check requires an unstable root')
    d = np.sqrt(2)*k*sa
    xi = (w-1)/d
    anis = (sb/sa)**2-1
    def integrand(x):
        v = np.sqrt(2)*sa*x
        weight = np.exp(-x*x)/np.sqrt(np.pi)
        return weight*np.array([1/(x-xi), (w+anis*k*v)/(1+k*v-w)])
    points = [xi.real+s*xi.imag for s in (-5,-1,0,1,5)]
    return quad_vec(integrand,-10.,10.,points=points,epsabs=1e-12,epsrel=1e-11)[0]


def linear(cfg):
    """Cold fluid and nonrelativistic bi-Maxwellian electrons, immobile ions.

    vpa and vpe are the standard deviations of one parallel and one
    perpendicular velocity component, in c. nh is the hot/cold density ratio.
    The reference assumes no cut in the Gaussian tails and no grid effects.
    """
    nz, mode = cfg['nz'], cfg['mode']
    if not 0 < mode < nz/2 or int(mode) != mode:
        raise ValueError('Select a positive integer mode below the spatial Nyquist limit')
    if cfg.get('relativistic',False):
        raise ValueError('This test is for nonrelativistic electrons only')
    if cfg.get('curv',0)!=0 or cfg.get('beta',0)!=0:
        raise ValueError('Requires a uniform guide field and no loss cone')
    if cfg['nh']<0 or min(cfg[s] for s in ('vpa','vpe','wpe','dz'))<=0:
        raise ValueError('Invalid plasma or grid parameters')
    k = 2*np.pi*mode/(nz*cfg['dz'])
    wp2 = cfg['wpe']**2
    wh2 = cfg['nh']*wp2
    d = k*np.sqrt(2)*cfg['vpa']
    anis = (cfg['vpe']/cfg['vpa'])**2-1

    def cold(w):
        return w*w-k*k-wp2*w/(w-1)

    def D(w):
        xi = (w-1)/d
        z = Z(xi)
        return cold(w)+wh2*(w/d*z+anis*(1+xi*z))

    def residual(parts):
        val = D(complex(*parts))
        return [val.real,val.imag]

    wc = brentq(cold,0.,1.-1e-12)
    sol = root(residual,(wc,.01),tol=1e-11)
    w = complex(*sol.x)
    if not np.isfinite(w) or abs(D(w))>1e-8 or not 0<w.real<1:
        raise ValueError('Could not resolve the whistler root for these parameters')
    direct = z_error = None
    if w.imag>1e-7:
        z_int,h_int = direct_response(w,k,cfg['vpa'],cfg['vpe'])
        z_error = float(abs(Z((w-1)/d)-z_int))
        direct = float(abs(cold(w)+wh2*h_int))
        if max(z_error,direct)>1e-7:
            raise ArithmeticError('Dispersion root failed the independent velocity quadrature check')
    return dict(k=float(k),omega_cold=float(wc),omega_L=w.real,gamma_L=w.imag,
                relativistic=False,abs_residual=float(abs(D(w))),
                Z_abs_error=z_error,direct_abs_residual=direct)


def amplitudes(t, field, mode, w, smooth):
    """Exact signed Fourier projection, followed by optional demodulation and smoothing."""
    nz = field.shape[1]
    basis = np.exp((2j*np.pi*mode/nz)*np.arange(nz))/nz
    b = field[:,:,0].astype(float) + 1j*field[:,:,1]
    raw = np.column_stack((b@basis,b@basis.conj()))
    half = int(round(.5*smooth/(t[1]-t[0])))
    if smooth < 0 or 2*half+1 > len(t):
        raise ValueError('Invalid smoothing width or insufficient samples')
    if half == 0:
        return raw, raw.copy(), half
    carrier = np.exp(1j*w*t)
    win = np.hanning(2*half+1)
    win /= win.sum()
    env = np.column_stack([carrier*np.convolve(a*carrier.conj(),win,'same') for a in raw.T])
    env[:half] = env[-half:] = np.nan
    return raw,env,half


def fit(t, a, lo, hi, model):
    mask = (t>=lo-1e-9) & (t<=hi+1e-9)
    z,x = a[mask],t[mask]
    if len(x)<5 or not np.isfinite(z).all():
        raise ValueError(f'Insufficient valid output for [{lo:g}, {hi:g}]')
    amp = abs(z)
    if amp.min()==0:
        return None
    y, phase = np.log(amp),np.unwrap(np.angle(z))
    g,b = np.polyfit(x,y,1)
    w,phi = np.polyfit(x,phase,1)
    err = y-(g*x+b)
    residual = phase-(w*x+phi)
    g0,w0 = model['gamma_L'],model['omega_L']
    return dict(start=float(x[0]),stop=float(x[-1]),samples=int(len(x)),
                omega_fit=float(w),gamma_fit=float(g),
                omega_rel_error=float((w-w0)/w0),
                gamma_rel_error=float((g-g0)/g0) if abs(g0)>1e-12 else None,
                log_amplitude_intercept=float(b),median_B=float(np.median(amp)),
                log_amplitude_R2=float(1-err.var()/y.var()) if y.var()>1e-24 else None,
                log_amplitude_rmse=float(np.sqrt((err**2).mean())),
                phase_rmse_rad=float(np.sqrt((residual**2).mean())))


def analyze(cfg, fields, bounds=(80.,260.), smooth=12.):
    if fields.shape[1:]!=(cfg['nz'],4) or len(fields)<5 or not np.isfinite(fields).all():
        raise ValueError('Expected finite fields [nt, nz, 4]')
    step=cfg['dt']*cfg['fstride']
    model=linear(cfg)
    if not 0<step<np.pi/model['omega_L']:
        raise ValueError('Saved cadence cannot resolve the predicted frequency')
    t=np.arange(len(fields))*step
    raw,env,h=amplitudes(t,fields,int(cfg['mode']),model['omega_L'],smooth)
    lo,hi=map(float,bounds)
    if lo<t[h]-1e-9 or hi>t[-h-1]+1e-9 or (hi-lo)<12*step:
        raise ValueError(f'Choose a fit of >=12 output steps within [{t[h]:g}, {t[-h-1]:g}]')
    mid=.5*(lo+hi)
    # Five overlapping windows of half the main length, advancing by one eighth.
    windows=[(x,x+mid-lo) for x in np.linspace(lo,mid,5)]
    result=dict(config=cfg,theory=model,last_time=float(t[-1]),fit_window=[lo,hi],
                hann_width=float(2*h*step),convention='Bx+iBy ~ exp(gamma*t+i*(omega*t-k*z))',
                units='Omega_e=1, c=1, B0=1. Signed relative error = fit/theory - 1.',
                note='Window spread measures stability. Windows overlap. Weak branches can be noise dominated.')
    for j,key in enumerate(('forward','backward')):
        a=env[:,j]
        subset=[fit(t,a,x,y,model) for x,y in windows]
        g=[s['gamma_fit'] for s in subset if s]
        result[key]=dict(k_sign=1-2*j,fft_index=(-1+2*j)*int(cfg['mode']),
                         initial_B=float(abs(raw[0,j])),fit=fit(t,a,lo,hi,model),
                         raw_fit=fit(t,raw[:,j],lo,hi,model),subwindows=subset,
                         gamma_range=[min(g),max(g)] if g else None,
                         gamma_span=float(np.ptp(g)) if g else None)
    if result['forward']['fit'] is None:
        raise ValueError('Zero forward amplitude in the requested window')
    return result,t,raw,env


def plot(path, result, t, raw, env):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.titlelocation':'left','axes.titleweight':'bold',
                         'axes.titlesize':11,'axes.titlecolor':'#14354C',
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.grid':True,'grid.color':'#E4EBEE','axes.axisbelow':True})
    fig,(a,b,c)=plt.subplots(1,3,figsize=(13.6,4.7),gridspec_kw={'width_ratios':[1.28,1,1]})
    fig.subplots_adjust(left=.065,right=.98,bottom=.22,top=.75,wspace=.32)
    cfg,th=result['config'],result['theory']
    lo,hi=result['fit_window']
    ref=result['forward']['fit']
    navy,orange,green='#185D89','#C25226','#01796E'
    fig.text(.065,.91,'Parallel whistler    /    Nonrelativistic linear growth',
             fontsize=17,color='#14354C',weight='bold')
    fig.text(.065,.824,rf'$m={cfg["mode"]}$    $|k|c/\Omega_e={th["k"]:.4f}$    '
             rf'$\omega_L={th["omega_L"]:.6f}$    $\gamma_L={th["gamma_L"]:.6f}$'
             rf'       Forward fit    $\omega={ref["omega_fit"]:.6f}$    $\gamma={ref["gamma_fit"]:.6f}$',
             fontsize=11,color='#365468')
    use=(t>=lo-1e-9)&(t<=hi+1e-9)
    x=t[use]
    a.axvspan(lo,hi,color='#ECF3F5')
    for j,(color,label) in enumerate(((navy,'Forward'),(orange,'Backward'))):
        a.semilogy(t,np.where(abs(raw[:,j])>0,abs(raw[:,j]),np.nan),color=color,lw=.55,alpha=.3)
        a.semilogy(t,abs(env[:,j]),color=color,lw=1.75,label=label)
    pred=np.exp(np.mean(np.log(abs(env[use,0])))+th['gamma_L']*(x-x.mean()))
    a.semilogy(x,pred,color=green,ls='--',lw=1.6,label='Theory slope')
    a.set(title='A    Spatial Fourier amplitudes',xlabel=r'$\Omega_e t$',ylabel=r'$|B_m|/B_0$',xlim=(0,t[-1]))
    # Skip the roundoff-sized backward projection of a pure initial mode
    # when choosing the visual range. Keep every sample in the actual fit.
    ymax=np.max(abs(raw))
    a.set_ylim(max(ymax*1e-7,np.percentile(abs(raw[1:]),2)*.4),ymax*2.5)
    a.legend(frameon=False,fontsize=9,loc='best')
    phase=np.unwrap(np.angle(env[use,0]))-th['omega_L']*x
    phase-=phase.mean()
    b.plot(x,phase,color=navy,lw=1.6)
    b.plot(x,(ref['omega_fit']-th['omega_L'])*(x-x.mean()),'--',color=green,lw=1.4)
    b.set(title='B    Forward phase drift',xlabel=r'$\Omega_e t$',
          ylabel=r'$\Delta(\phi-\omega_L t)$  [rad]',xlim=(x[0],x[-1]))
    for row in result['forward']['subwindows']:
        if row:
            c.plot([row['start'],row['stop']],[row['gamma_fit']]*2,color=navy,lw=1.3)
            c.scatter(.5*(row['start']+row['stop']),row['gamma_fit'],color=navy,s=27,zorder=3)
    c.axhline(th['gamma_L'],ls='--',lw=1.3,color=green,label='Theory')
    c.axhline(ref['gamma_fit'],ls=':',lw=1.4,color=navy,label='Full fit')
    c.set(title='C    Forward growth by window',xlabel=r'$\Omega_e t$',ylabel=r'$\gamma/\Omega_e$')
    c.margins(y=.3)
    c.legend(frameon=False,fontsize=9,loc='best')
    fig.text(.065,.049,rf'The shaded interval spans $\Omega_e t={lo:g}$ to {hi:g}.  '
             rf'Hann width = {result["hann_width"]:g}.  Horizontal bars show the duration of each subwindow.',
             fontsize=9.6,color='#365468')
    fig.savefig(path,dpi=160,facecolor='white')
    plt.close(fig)


def self_test():
    """Synthetic fields in memory check signs, amplitude, cadence and growth."""
    cfg=dict(DEFAULT)
    th=linear(cfg)
    np.testing.assert_allclose([th['omega_L'],th['gamma_L']],
                               [.315318490346,.015404745031],rtol=1e-8)
    assert th['Z_abs_error']<1e-10 and th['direct_abs_residual']<1e-10
    np.testing.assert_allclose(Z(0),1j*np.sqrt(np.pi))
    for m in (5,6,8,9):
        test=linear(dict(cfg,mode=m))
        assert test['Z_abs_error']<1e-10 and test['direct_abs_residual']<1e-10
    cold=linear(dict(cfg,nh=0.))
    np.testing.assert_allclose([cold['omega_L'],cold['gamma_L']],[cold['omega_cold'],0],atol=1e-10)
    try:
        linear(dict(cfg,relativistic=True))
    except ValueError:
        pass
    else:
        raise AssertionError('Relativistic run incorrectly accepted')
    t=np.arange(1501)*.2
    z=(np.arange(256)+.5)*.05
    # Offset both frequencies from theory to catch a filter that forces its input.
    wave=np.zeros((len(t),len(z)),complex)
    cases=[(1,.309,.010,1.e-7),(-1,.337,.004,2.e-8)]
    for sign,w,g,b in cases:
        wave+=b*np.exp((g+1j*w)*t[:,None]-sign*1j*th['k']*z[None,:])
    data=np.zeros(wave.shape+(4,),dtype='<f4')
    data[:,:,0],data[:,:,1]=wave.real,wave.imag
    result,*_=analyze(cfg,data)
    for k,(_,w,g,b) in zip(('forward','backward'),cases):
        entry=result[k]
        for label in ('fit','raw_fit'):
            np.testing.assert_allclose([entry[label]['omega_fit'],entry[label]['gamma_fit']],
                                       [w,g],atol=1e-9,rtol=0)
        np.testing.assert_allclose(entry['initial_B'],b,rtol=1e-6)
        assert entry['gamma_span']<1e-8
    json.dumps(result,allow_nan=False)
    print('PASS: nonrelativistic Z, velocity quadratures, cold limit, signed waves, amplitude, phase and growth')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run',nargs='?',type=Path)
    parser.add_argument('--fit',type=float,nargs=2,metavar=('START','STOP'),default=(80.,260.))
    parser.add_argument('--smooth',type=float,default=12.,help='Full Hann duration, 0 disables')
    parser.add_argument('--theory',action='store_true',help='Solve dispersion only')
    parser.add_argument('--self-test',action='store_true',help='In-memory test, writes nothing')
    for key in ('mode','nz','dz','nh','wpe','vpa','vpe'):
        parser.add_argument('--'+key,type=type(DEFAULT[key]))
    args=parser.parse_args()
    if args.self_test:
        return self_test()
    if args.run is None and not args.theory:
        parser.error('Provide a run directory, --theory or --self-test')
    cfg=json.loads((args.run/'config.json').read_text()) if args.run else DEFAULT.copy()
    for key in ('mode','nz','dz','nh','wpe','vpa','vpe'):
        if getattr(args,key) is not None:
            if args.run and not args.theory and key!='mode':
                parser.error('Only --mode may override the run configuration in fitting mode')
            cfg[key]=getattr(args,key)
    if args.theory:
        print(json.dumps(linear(cfg),indent=2,allow_nan=False))
        return
    data=np.fromfile(args.run/'fields.f32',dtype='<f4').reshape(-1,cfg['nz'],4)
    result,t,raw,env=analyze(cfg,data,args.fit,args.smooth)
    plot(args.run/'linear_check.png',result,t,raw,env)
    (args.run/'fit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Theory:',result['theory'])
    for key in ('forward','backward'):
        print(key,result[key]['fit'],'gamma range',result[key]['gamma_range'])


if __name__=='__main__':
    main()
