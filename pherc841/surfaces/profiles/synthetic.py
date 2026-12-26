"""Deterministic scanner-like phantoms, plus exact signal counterexamples only."""
import numpy as np

from . import profile_check as check

RATIO = check.D_UM/check.F2_UM
D_CENTER = np.array([30.8, 31.3, 32.1])
F_CENTER = np.array([32.2, 30.1, 31.7])
N = np.array([.2, -.3, 1.])
N /= np.linalg.norm(N)
U = np.array([1.,0.,-.2])
U /= np.linalg.norm(U)
V = np.cross(N, U)
theta = .23
ROT = np.array([[np.cos(theta), 0., np.sin(theta)], [0.,1.,0.],
                [-np.sin(theta),0.,np.cos(theta)]])


def map_full(xyz):
    return 4*(F_CENTER + RATIO * ((xyz-D_CENTER) @ ROT.T)) + 1.5


def signal(z, u, v):
    q = z - .08*u + .04*v - .01*u*v
    a = (66+4*np.sin(.6*u)) * np.exp(-.5*(q/.87)**2)
    b = 24*np.exp(-.5*((q+4.3-.14*v)/1.1)**2)
    c = 12*np.exp(-.5*((q-5.4+.13*u)/.55)**2)
    return a+b+c+3*np.cos(.55*z+.09*u)


def volume_pair(shift, gain=1.13, noise=1., seed=1184):
    grid = np.moveaxis(np.indices((64,)*3, dtype=float)[::-1],0,-1)
    rng = np.random.default_rng(seed)
    a = grid-D_CENTER
    b = (grid-F_CENTER-shift*(ROT@N))@ROT/RATIO
    d = 77+signal(a@N,a@U,a@V)
    f = 105+gain*signal(b@N,b@U,b@V)
    def native(q):
        return np.rint(q+rng.normal(scale=noise,size=q.shape)).clip(0,255).astype(np.uint8)
    return native(d), native(f)


def synth_case(shift, **kwargs):
    d, f = volume_pair(shift, **kwargs)
    source, target, axis = check.grids(D_CENTER, U, V, N, map_full)
    return check.sample(d,source), check.sample(f,target), axis


def exact(shift, period=None):
    # A target displaced positively is evaluated at t+lag-shift.
    t = check.DEPTHS[:,None]*RATIO
    u, v = check.RAYS.T
    def shape(x):
        if period is not None:
            x = ((x+period/2)%period) - period/2
        return 80 + signal(x/RATIO,u,v)
    return shape(t), shape(t[None] + check.LAGS[:,None,None]-shift)


def run():
    trials=[]
    def add(label,d,f,shift=None):
        r=check.score(d,f)
        abs_error=abs(r["lag_f2"]-shift) if shift is not None and r["lag_f2"] is not None else None
        trials.append(dict(case=label,true_shift_f2=shift,abs_error=abs_error,**r))
    for delta in [-1.75,-1.25,-.75,-.3,0.,.3,.75,1.25,1.75]:
        for gain,noise in ((1.13,1.),(.55,4.)):
            d,f,_=synth_case(delta,gain=gain,noise=noise)
            add(f"native_gain{gain}_noise{noise}",d,f,delta)
    for delta in (-12.,-7.,-3.5,3.5,7.,12.):
        add("far_or_edge",*exact(delta),delta)
    d,f=exact(0.)
    add("positive_gain_and_per_ray_offset",d,f*1.3+np.arange(9),0.)
    add("negative_polarity",d,230.-f)
    add("low_contrast",d,75.+.01*f)
    a=f.copy()
    a[0,-1,-1]=np.nan
    add("missing_exterior",d,a)
    a=f.copy()
    a[24,0,0]=np.nan
    add("missing_center",d,a)
    a=f.copy()
    a[:,:,6:]=exact(2.5)[1][:,:,6:]
    add("three_inconsistent_rays",d,a)
    for period in (6.,8.,10.,12.,20.):
        add("periodic_hop",*exact(period,period),period)
    for x in trials:
        print(*(x[k] for k in ("case","true_shift_f2","status","lag_f2","center_r","peak_grid_f2","gap","agreeing_rays")))
    for gain in ("native_gain1.13_noise1.0","native_gain0.55_noise4.0"):
        selected=[t for t in trials if t["case"]==gain]
        e=[t["abs_error"] for t in selected if t["abs_error"] is not None]
        print(gain,"count",len(e),"/",len(selected),"median, max",np.median(e),max(e))


if __name__=="__main__":
    run()
