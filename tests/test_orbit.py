#!/usr/bin/env python3
"""Independent NumPy math check of deltaf.hpp, not a VPIC/GPU simulation.

Run python3 -B tests/test_orbit.py. Units are c = m = |q| = Omega_eq = 1.
A prescribed circular wave and a parabolic guide field act on nonrelativistic
electrons. RK4 integrates (z, vx, vy, vz) independently of the VPIC pusher.
The test reads the scalar formulas in src/deltaf.hpp. It exercises
neither compiled floating-point behavior nor deposition or field evolution.
"""
import ast
import operator
from pathlib import Path
import re

import numpy as np

PA, PE, A = .15, .30, .002
W, K = .31, 3.4
REF_DT = 1/512
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv}


def formula(name):
    """Read arithmetic expressions from the small C++ helper, without executing code."""
    header = (Path(__file__).resolve().parents[1] / 'src' / 'deltaf.hpp').read_text()
    match = re.search(r'double\s+'+name+r'\s*\(([^)]*)\)\s*\{([^}]*)\}', header)
    if not match:
        raise ValueError(f'Cannot locate {name} in deltaf.hpp')
    names = [s.split()[-1] for s in match[1].split(',')]
    lines = []
    for s in match[2].strip().rstrip(';').split(';'):
        key, expr = ('result', s.strip()[7:]) if s.strip().startswith('return ') else s.split('=',1)
        lines.append((key.split()[-1],ast.parse(' '.join(expr.split()),mode='eval').body))

    def run(*values):
        env = dict(zip(names,values))
        def calc(n):
            if isinstance(n,ast.Name): return env[n.id]
            if isinstance(n,ast.Constant): return n.value
            if isinstance(n,ast.BinOp): return OPS[type(n.op)](calc(n.left),calc(n.right))
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub): return -calc(n.operand)
            if isinstance(n,ast.Call) and len(n.args)==1:
                return {'expm1':np.expm1}[n.func.id](calc(n.args[0]))
            raise ValueError(f'Unsupported header arithmetic in {name}')
        for key,n in lines:
            env[key] = calc(n)
        return env['result']
    return run


source, weight = formula('source'), formula('signed_weight')


def fields(t,z,amplitude):
    phase = W*t-K*z
    bx,by = amplitude*np.cos(phase), amplitude*np.sin(phase)
    return (W/K)*by, -(W/K)*bx, bx, by, 1+A*z*z


def rhs(t,state,amplitude):
    z,vx,vy,vz = state
    ex,ey,bx,by,b = fields(t,z,amplitude)
    grad = A*z/b
    return np.stack((vz, -ex-vy*b+vz*by+grad*vz*vx,
                     -ey+vx*b-vz*bx+grad*vz*vy,
                     vy*bx-vx*by-grad*(vx*vx+vy*vy)))


def log_f0(state):
    # Map the local orbit back to equatorial squared velocities by conserving
    # energy and mu. No derivative or source formula is used here.
    z,vx,vy,vz = state
    vperp2 = (vx*vx+vy*vy)/(1+A*z*z)
    vpar2 = vz*vz+vx*vx+vy*vy-vperp2
    return -.5*(vperp2/PE**2+vpar2/PA**2)


def integrate(amplitude):
    h = REF_DT
    phase = np.arange(12)*np.pi/6
    initial = np.stack((np.linspace(-3,3,12),.43*np.cos(phase),.43*np.sin(phase),
                        np.linspace(-.28,.18,12)))
    origin = 64
    path = np.empty((origin+int(8/h)+1,*initial.shape))
    path[origin] = initial
    for direction,steps in [(-1,origin),(1,int(8/h))]:
        dt = h*direction
        for j in range(steps):
            t = j*dt
            i = origin+direction*j
            a = path[i]
            k1 = rhs(t,a,amplitude)
            k2 = rhs(t+dt/2,a+dt*k1/2,amplitude)
            k3 = rhs(t+dt/2,a+dt*k2/2,amplitude)
            k4 = rhs(t+dt,a+dt*k3,amplitude)
            path[i+direction] = a+dt*(k1+2*k2+2*k3+k4)/6
    return path,origin


def run(amplitude):
    path,origin = integrate(amplitude)
    now = path[origin:].transpose(1,0,2)
    t = np.arange(now.shape[1])[:,None]*REF_DT
    args = (PA**-2,PA**-2-PE**-2)
    s = source(*now[1:],*fields(t,now[0],amplitude),*args)
    # Complex-step directional derivative of log f0 on the full orbit.
    derivative = np.imag(log_f0(now+1e-25j*rhs(t,now,amplitude)))/1e-25
    np.testing.assert_allclose(s,derivative,rtol=0,atol=2e-14)
    exact = log_f0(now)-log_f0(path[origin])
    w = weight(exact)
    print(f'Bwave={amplitude:g}  max source error={np.max(abs(s-derivative)):.2e}  '
          f'weight range=[{w.min():.4g}, {w.max():.4g}]')
    if amplitude==0:
        np.testing.assert_array_equal(s,0.)
        np.testing.assert_allclose(w,0.,rtol=0,atol=2e-11)
        return
    assert w.min() < -.1 and w.max() > .1 and w.max()<1
    errors=[]
    for stride in [128,64,32,16,8]:
        dt = stride*REF_DT
        centers = np.arange(0,len(t)-1,stride)
        lo,hi = centers-stride//2,centers+stride//2
        v = .5*(path[origin+lo,1:]+path[origin+hi,1:])
        data = fields(t[centers],now[0,centers],amplitude)
        dell = dt*source(*v.transpose(1,0,2),*data,*args)
        dell[0] *= .5  # initial f=f0 at t=0, first update ends at dt/2
        ell = np.cumsum(dell,axis=0)
        errors.append([np.max(abs(ell-exact[hi])),np.max(abs(weight(ell)-w[hi]))])
        print(f'  dt={dt:<8g} max errors in ell, w = {errors[-1][0]:.4g}, {errors[-1][1]:.4g}')
    orders = -np.diff(np.log2(errors),axis=0)
    print('  Last observed orders:',np.round(orders[-1],4))
    np.testing.assert_allclose(orders[-2:],2.,rtol=0,atol=.08)


def test_orbit():
    np.testing.assert_allclose(weight(np.array([-1e-17,1e-17])),[1e-17,-1e-17],rtol=1e-14,atol=0)
    run(0.)
    run(.055)
    print('PASS: independent nonrelativistic orbit mathematics only. No VPIC kernels executed.')


if __name__=='__main__':
    test_orbit()
