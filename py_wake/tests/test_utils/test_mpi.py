import numpy as np
from py_wake.examples.data.hornsrev1 import Hornsrev1Site, V80
from py_wake.literature.gaussian_models import Bastankhah_PorteAgel_2014
import time

try:
    from mpi4py import MPI
except ImportError:
    MPI = None


if MPI:

    def test_mpi_wind_farm_model():
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()

        site = Hornsrev1Site()
        x, y = site.initial_position.T
        windTurbines = V80()
        wf_model = Bastankhah_PorteAgel_2014(site, windTurbines, k=0.0324555)
        wf_model

        np.random.seed(0)
        n = 2000
        use_time = False
        wss = np.random.uniform(0, 15, n) if use_time else None
        wds = np.random.uniform(0, 360, n) if use_time else None
        if rank == 0:
            start = time.time()
        # TODO: should have better way of enabling MPI
        # now need to set n_cpu > 1 or None to enable MPI parallelization
        aep = wf_model(x=x, y=y, ws=wss, wd=wds, time=use_time, n_cpu=4).aep()
        jac_full = (
            wf_model.aep_gradients(x=x, y=y, ws=wss, wd=wds, time=use_time, n_cpu=4) * 1e6
        )  # fmt: skip
        if rank == 0:
            elapsed = time.time() - start
            print(f"Runtime: {elapsed:.4f} seconds")

        # serial run
        aep_reff = wf_model(x=x, y=y, ws=wss, wd=wds, time=use_time, n_cpu=1).aep()
        jac_reff = (
            wf_model.aep_gradients(x=x, y=y, ws=wss, wd=wds, time=use_time, n_cpu=1) * 1e6
        )  # fmt: skip
        if rank == 0:
            np.testing.assert_allclose(
                aep.sum().values, aep_reff.sum().values, rtol=1e-4, atol=1e-4
            )
            np.testing.assert_allclose(jac_full, jac_reff, rtol=1e-4, atol=1e-4)

    if __name__ == "__main__":
        test_mpi_wind_farm_model()
