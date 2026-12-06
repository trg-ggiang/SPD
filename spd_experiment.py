"""Reproduce the SPD report. Python 3, NumPy, SciPy, Numba, matplotlib, threadpoolctl."""
import csv, json, platform, time
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import lu_factor, lu_solve, cho_factor, cho_solve, cholesky_banded, cho_solve_banded, eigvalsh_tridiagonal
from numba import njit
import numba
from threadpoolctl import threadpool_limits, threadpool_info
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = Path('outputs')

def cholesky_upper(A):
    if np.iscomplexobj(A):
        raise ValueError('Real matrix required')
    A=np.asarray(A,dtype=np.float64)
    if A.ndim!=2 or A.shape[0]!=A.shape[1] or A.shape[0]==0:
        raise ValueError('Nonempty square matrix required')
    if not np.isfinite(A).all() or not np.array_equal(A,A.T):
        raise ValueError('Finite symmetric matrix required')
    n=A.shape[0]
    U=np.zeros_like(A)
    for i in range(n):
        s=A[i,i]-U[:i,i]@U[:i,i]
        if not np.isfinite(s) or s<=0:
            raise ValueError('Nonpositive or nonfinite pivot')
        U[i,i]=np.sqrt(s)
        for j in range(i+1,n):
            U[i,j]=(A[i,j]-U[:i,i]@U[:i,j])/U[i,i]
    if not np.isfinite(U).all():
        raise ValueError('Nonfinite factor')
    return U

def solve_spd(A,b):
    U=cholesky_upper(A)
    n=U.shape[0]
    if np.iscomplexobj(b):
        raise ValueError('Real RHS required')
    b=np.asarray(b,dtype=np.float64)
    if b.shape!=(n,) or not np.isfinite(b).all():
        raise ValueError('Invalid RHS')
    y,x=np.zeros(n),np.zeros(n)
    for i in range(n):
        y[i]=(b[i]-U[:i,i]@y[:i])/U[i,i]
    for i in range(n-1,-1,-1):
        x[i]=(y[i]-U[i,i+1:]@x[i+1:])/U[i,i]
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite solution')
    return x,U

@njit
def thomas(d,e,b):
    # Symmetric tridiagonal input, no pivoting. Only called on verified SPD chain.
    p=d.copy(); y=b.copy(); n=len(d)
    for i in range(1,n):
        if p[i-1]<=0 or not np.isfinite(p[i-1]):
            raise ValueError('Invalid pivot')
        m=e[i-1]/p[i-1]
        p[i]-=m*e[i-1]; y[i]-=m*y[i-1]
    if p[-1]<=0 or not np.isfinite(p[-1]):
        raise ValueError('Invalid pivot')
    x=np.empty(n); x[-1]=y[-1]/p[-1]
    for i in range(n-2,-1,-1):
        x[i]=(y[i]-e[i]*x[i+1])/p[i]
    return x

def chain(n):
    k=np.where(np.arange(n)%2==0,22210.,23010.)
    d=k.copy(); d[1:]+=k[:-1]; e=-k[:-1]
    return d,e

def mv(d,e,x):
    y=d*x; y[1:]+=e*x[:-1]; y[:-1]+=e*x[1:]; return y

def write_csv(name, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def tests():
    rng=np.random.default_rng(42); B=rng.normal(size=(100,100)); K=np.array([[22210.,-22210.],[-22210.,45220.]])
    good=[('identity',np.eye(3)),('physical',K),('random_spd',B.T@B+np.eye(100)),('not_dd',np.array([[1.,2.],[2.,5.]])),('ill_conditioned',np.diag([1.,1e-12]))]
    rows=[]
    for name,A in good:
        ref=np.ones(len(A)); b=A@ref; x,U=solve_spd(A,b)
        err=np.linalg.norm(x-ref)/np.linalg.norm(ref); fac=np.linalg.norm(A-U.T@U)/np.linalg.norm(A)
        assert err<1e-9 and fac<1e-12
        rows.append(dict(case=name,result='PASS',forward_error=err,factor_error=fac))
    bad=[('indefinite',np.array([[5.,4.,4.],[4.,1.,4.],[4.,4.,1.]]),np.ones(3)),('singular_psd',np.ones((2,2)),np.ones(2)),('asymmetric',np.array([[2.,1.],[0.,2.]]),np.ones(2)),('empty',np.empty((0,0)),np.empty(0)),('short_rhs',K,np.ones(1)),('long_rhs',K,np.ones(3)),('nan_rhs',K,np.array([np.nan,1.])),('nan_matrix',np.array([[np.nan,0.],[0.,1.]]),np.ones(2)),('complex_matrix',np.eye(2,dtype=complex),np.ones(2))]
    for name,A,b in bad:
        try: solve_spd(A,b)
        except ValueError: rows.append(dict(case=name,result='PASS (rejected)',forward_error='',factor_error=''))
        else: raise AssertionError(name)
    write_csv('tests.csv',rows)

def baseline():
    """Reproduce the two-stage static solution, modal frequencies and stiffness sweep."""
    k1, k2 = 22210., 23010.
    F = np.array([10., 0.])
    M = np.diag([47.49, 52.19])
    K = np.array([[k1, -k1], [-k1, k1 + k2]])
    x, U = solve_spd(K, F)
    expected = np.array([10 / k1 + 10 / k2, 10 / k2])
    np.testing.assert_allclose(x, expected, rtol=1e-13, atol=0)
    np.testing.assert_allclose(K, U.T @ U, rtol=1e-13)
    eig = np.linalg.eigvalsh(K)
    mass_scale = 1 / np.sqrt(M.diagonal())
    modes_hz = np.sqrt(np.linalg.eigvalsh(mass_scale[:, None] * K * mass_scale)) / (2 * np.pi)
    baseline_data = dict(
        K=K.tolist(), M=M.tolist(), F_N=F.tolist(), U=U.tolist(),
        eigenvalues_N_per_m=eig.tolist(), condition_2=float(eig[-1] / eig[0]),
        displacement_mm=(1000 * x).tolist(),
        potential_energy_J=float(0.5 * x @ K @ x - F @ x),
        natural_frequencies_Hz=modes_hz.tolist(),
    )
    (OUT / 'two_stage.json').write_text(json.dumps(baseline_data, indent=2))
    print(f"Chuyển vị (mm): {x[0]*1000:.8f}, {x[1]*1000:.8f}")
    sweep = []
    for a in [1., .1, .01, .001, 0.]:
        Ka = np.array([[k1, -k1], [-k1, k1 + k2*a]])
        if a > 0:
            v = np.linalg.eigvalsh(Ka)
            xa = np.linalg.solve(Ka, F) * 1000
            row = dict(alpha=a, lambda_min=v[0], condition=v[1]/v[0],
                       x1_mm=xa[0], x2_mm=xa[1], spd=True)
        else:
            row = dict(alpha=a, lambda_min=0., condition=float('inf'),
                       x1_mm='', x2_mm='', spd=False)
        sweep.append(row)
    write_csv('stiffness_sweep.csv', sweep)

    # Energy surface of the reduced static model, not a vibration response.
    x1, x2 = np.meshgrid(np.linspace(-1.5, 3.2, 160), np.linspace(-1.5, 2.5, 160))
    y1, y2 = x1 / 1000, x2 / 1000
    energy = 0.5 * (k1 * (y1 - y2)**2 + k2*y2**2) - F[0]*y1
    fig, ax = plt.subplots(figsize=(7, 3.2))
    contour = ax.contour(x1, x2, energy, levels=15)
    fig.colorbar(contour, ax=ax, label='Thế năng (J)')
    ax.scatter(*(x * 1000), color='red', label='Nghiệm cân bằng')
    ax.set(xlabel='x1 (mm)', ylabel='x2 (mm)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'energy.pdf')
    plt.close(fig)


def run(output_dir="outputs"):
    global OUT
    OUT = Path(output_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    baseline()
    rows=[]; summary=[]; names=['LU','Cholesky','Thomas','Cholesky band']
    with threadpool_limits(limits=1):
        env=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__,platform=platform.platform(),blas=threadpool_info())
        try: env['cpu']=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
        except Exception: env['cpu']=platform.processor()
        (OUT/'environment.json').write_text(json.dumps(env,indent=2))
        tests()
        for n in [200,500,1000,2000]:
            d,e=chain(n); A=np.diag(d)+np.diag(e,1)+np.diag(e,-1); ab=np.zeros((2,n)); ab[1]=d; ab[0,1:]=e
            ref=np.cos(np.arange(n)/n); b=mv(d,e,ref)
            eig=eigvalsh_tridiagonal(d,e,select='i',select_range=(0,0))[0]; emax=eigvalsh_tridiagonal(d,e,select='i',select_range=(n-1,n-1))[0]
            fs=[lambda:lu_solve(lu_factor(A,check_finite=False),b,check_finite=False),lambda:cho_solve(cho_factor(A,lower=False,check_finite=False),b,check_finite=False),lambda:thomas(d,e,b),lambda:cho_solve_banded((cholesky_banded(ab,lower=False,check_finite=False),False),b,check_finite=False)]
            for f in fs: f()
            # Rotate order; factorization and one solve only; include internal copies.
            for r in range(9):
                for j in [(r+i)%4 for i in range(4)]:
                    t=time.perf_counter_ns(); x=fs[j](); ms=(time.perf_counter_ns()-t)/1e6
                    res=np.linalg.norm(mv(d,e,x)-b); err=np.linalg.norm(x-ref)/np.linalg.norm(ref)
                    rows.append(dict(n=n,method=names[j],repeat=r+1,ms=ms,forward=err,residual=res/np.linalg.norm(b),backward=res/(emax*np.linalg.norm(x)+np.linalg.norm(b)),condition=emax/eig))
            for name in names:
                z=[r for r in rows if r['n']==n and r['method']==name]; ts=[r['ms'] for r in z]
                summary.append(dict(n=n,method=name,median=np.median(ts),q1=np.quantile(ts,.25),q3=np.quantile(ts,.75),forward=max(r['forward'] for r in z),residual=max(r['residual'] for r in z),backward=max(r['backward'] for r in z),condition=emax/eig))
    write_csv('benchmark_raw.csv',rows); write_csv('benchmark_summary.csv',summary)
    plt.figure(figsize=(7.2,3.0));
    for name in names:
        z=[r for r in summary if r['method']==name]; plt.loglog([r['n'] for r in z],[r['median'] for r in z],marker='o',label=name)
    plt.xlabel('n'); plt.ylabel('Median time (ms)'); plt.grid(True,which='both',alpha=.25); plt.legend(ncol=2,fontsize=8); plt.tight_layout(); plt.savefig(OUT/'benchmark.pdf'); plt.close()
    noise=[]
    for alpha in [1.,.1,.01,.001]:
        K=np.array([[22210.,-22210.],[-22210.,22210.+23010*alpha]]); vals,Q=np.linalg.eigh(K); F=np.array([10.,0.]); x=np.linalg.solve(K,F)
        for name,v in [('soft',Q[:,0]),('stiff',Q[:,1]),('coordinate',np.array([1.,0.]))]:
            xp=np.linalg.solve(K,F+.1*v); noise.append(dict(alpha=alpha,direction=name,condition=vals[1]/vals[0],relative_error=np.linalg.norm(xp-x)/np.linalg.norm(x),bound=.01*vals[1]/vals[0],x1_mm=x[0]*1000,x2_mm=x[1]*1000,lambda_min=vals[0]))
    write_csv('noise.csv',noise)
    print(f"Hoàn tất: {len(rows)} lượt đo, {len(summary)} nhóm, 14 kiểm thử. Đầu ra: {OUT.resolve()}")
    a=np.logspace(-4,0,200); lmax=(44420+23010*a+np.hypot(23010*a,44420))/2; lmin=511052100*a/lmax
    plt.figure(figsize=(7.2,3.0)); plt.loglog(a,lmax/lmin,label='Condition number'); plt.loglog(a,44420/(11505*a),'--',label='Asymptote 3.861 / alpha'); plt.xlabel('alpha'); plt.ylabel('Condition number'); plt.grid(True,which='both',alpha=.25); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'condition.pdf'); plt.close()
if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='outputs')
    run(parser.parse_args().output_dir)
