import multiprocessing
import atexit
import platform
import gc
from itertools import starmap

try:
    from mpi4py import MPI
except ImportError:
    MPI = None

pool_dict = {}


def get_pool(processes=multiprocessing.cpu_count()):
    if processes not in pool_dict:
        # close pools
        for pool in pool_dict.values():
            pool.close()
        pool_dict.clear()

        if platform.system() == 'Darwin':  # pragma: no cover
            pool_dict[processes] = multiprocessing.get_context('fork').Pool(processes)
        else:
            pool_dict[processes] = multiprocessing.Pool(processes)
    return pool_dict[processes]


class gc_func():
    def __init__(self, func):
        self.func = func

    def __call__(self, *args, **kwargs):
        r = self.func(*args, **kwargs)
        gc.collect()
        return r


def get_pool_map(processes=multiprocessing.cpu_count()):
    pool = get_pool(processes)

    def gc_map(func, iterable, chunksize=None):
        return pool.map(gc_func(func), iterable, chunksize)
    return gc_map


def get_pool_starmap(processes=multiprocessing.cpu_count()):
    pool = get_pool(processes)

    def gc_map(func, iterable, chunksize=None):
        return pool.starmap(gc_func(func), iterable, chunksize)
    return gc_map


def close_pools():  # pragma: no cover
    for k, pool in pool_dict.items():
        pool.close()


# def get_map_func(n_cpu, verbose, desc='', unit='it'):
#     n_cpu = n_cpu or multiprocessing.cpu_count()
#     if n_cpu > 1:
#         map_func = get_pool_map(n_cpu)
#     else:
#         from tqdm import tqdm
#
#         def map_func(f, iter):
#             return tqdm(map(f, iter), desc=desc, unit=unit, total=len(iter), disable=not verbose)
#     return map_func


def get_starmap_func(n_cpu, verbose, desc='', unit='it', leave=True):
    n_cpu = n_cpu or multiprocessing.cpu_count()
    if n_cpu > 1:
        map_func = get_pool_starmap(n_cpu)
    else:
        from tqdm import tqdm

        def map_func(f, iter):
            return starmap(f, tqdm(iter, desc=desc, unit=unit, total=len(iter), disable=not verbose, leave=leave))
    return map_func


atexit.register(close_pools)


def get_mpi_or_mp_and_ncpu(n_cpu):  # pragma: no cover
    is_mpi_run = False
    if MPI is not None:
        comm = MPI.COMM_WORLD
        size = comm.Get_size()
        is_mpi_run = size > 1 and n_cpu != 1
    n_cpu = size if is_mpi_run else (n_cpu or multiprocessing.cpu_count())
    return is_mpi_run, n_cpu


def get_mpi_map_func(n_cpu, starmap=False):  # pragma: no cover
    assert MPI is not None, "mpi4py is not installed"
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    def mpi_map_func(f, iter_args):
        iter_args = list(iter_args)
        # Distribute work across MPI ranks
        local_args = [iter_args[i] for i in range(rank, len(iter_args), n_cpu)]
        local_results = (
            [f(arg) for arg in local_args]
            if not starmap
            else [f(*arg) for arg in local_args]
        )
        # Gather results from all ranks
        all_results = comm.allgather(local_results)
        # Reconstruct results in original order
        results = [None] * len(iter_args)
        for r, res_list in enumerate(all_results):
            for idx, res in enumerate(res_list):
                results[r + idx * n_cpu] = res
        return results

    return mpi_map_func
