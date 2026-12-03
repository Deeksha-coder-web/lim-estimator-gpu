import os
import subprocess
import sys

import numpy as np

from ferro.gpu_lim import estimate
from ferro.lim_reference import fibonacci_sphere, ray_lims
from ferro.model import Params, convective_point

FAST = dict(dt=0.01, t_min=3.0, horizon_factor=0.0, dr=0.5, r_max=6.0, n_bisect=4, conv_tol=0.5)


def test_cpu_estimator_matches_reference_code():
    """Same algorithm as ferro/lim_reference.py on a short-horizon case."""
    p = Params(r=8.4)
    D = fibonacci_sphere(6)
    out = estimate([p], D, "cpu", np.float64, **FAST)
    esc, close, und = ray_lims(D, p.vector(), convective_point(p), np.ones(3), 6.0, 0.5, 4, 0.01, 3.0, 0.5, 2, 0.0)
    assert np.allclose(out["esc"][0], esc, rtol=1e-10)
    assert np.allclose(np.minimum(out["esc"][0], out["close"][0]).min(), min(esc.min(), close.min()))


def test_gpu_kernel_matches_cpu_in_simulator():
    code = (
        "import numpy as np\n"
        "from ferro.model import Params\n"
        "from ferro.gpu_lim import estimate\n"
        "from ferro.lim_reference import fibonacci_sphere\n"
        f"kw={FAST!r}\n"
        "ps=[Params(r=7.8),Params(r=8.4)]; D=fibonacci_sphere(4)\n"
        "for ft in (np.float64, np.float32):\n"
        "    g=estimate(ps,D,'gpu',ft,**kw); c=estimate(ps,D,'cpu',ft,**kw)\n"
        "    assert np.array_equal(g['esc'],c['esc']) and np.array_equal(g['close'],c['close'])\n"
        "    from ferro.gpu_lim import estimate_refined\n"
        "    g=estimate_refined(ps,D,'gpu',ft,n_rounds=1,n_best=1,n_local=3,**kw)\n"
        "    c=estimate_refined(ps,D,'cpu',ft,n_rounds=1,n_best=1,n_local=3,**kw)\n"
        "    assert np.array_equal(g['LIM_rounds'],c['LIM_rounds'])\n"
        "    assert np.all(np.diff(c['LIM_rounds'],axis=0)<=0)\n"
        "    kw2=dict(kw); kw2.update(dr=np.array([0.5,0.4]), r_max=np.array([6.0,5.0]), r_far=np.array([40.0,30.0]), t_min=np.array([3.0,4.0]))\n"
        "    g=estimate(ps,D,'gpu',ft,**kw2); c=estimate(ps,D,'cpu',ft,**kw2)\n"
        "    assert np.array_equal(g['esc'],c['esc']) and np.array_equal(g['close'],c['close'])\n"
        "    for i in range(2):\n"
        "        k1={k:(v[i] if isinstance(v,np.ndarray) else v) for k,v in kw2.items()}\n"
        "        assert np.array_equal(estimate([ps[i]],D,'cpu',ft,**k1)['esc'][0], c['esc'][i])\n"
        "print('ok')\n"
    )
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(__file__)))
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr
