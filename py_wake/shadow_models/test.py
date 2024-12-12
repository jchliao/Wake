import time

import numpy as np
from numba import jit, prange

def process_batch(lines_3d, batch_wind_dir, batch_sun_vectors, src_D): # i:src, j:rec, k:time, l:dim
    denom = np.einsum('kl,ikl->ik', batch_wind_dir, batch_sun_vectors)
    si = -np.einsum('ijl,kl->ijk', lines_3d, batch_wind_dir) / denom[:,np.newaxis,:]
    Psi_minus_center = lines_3d[:,:,np.newaxis] + si[...,np.newaxis] * batch_sun_vectors[:,np.newaxis] # 
    squared_distances = np.einsum('ijkl,ijkl->ijk', Psi_minus_center, Psi_minus_center)
    return np.any(squared_distances <= (src_D[:, np.newaxis, np.newaxis] / 2)**2, axis=0)


@jit(nopython = True, parallel=False)
def calculate_rotor_shadow_batch(lines_3d, wind_dir_batch, sun_vectors_batch, src_D):
    n_sources, n_receivers, _ = lines_3d.shape
    n_times = sun_vectors_batch.shape[0]
    result = np.zeros((n_receivers, n_times), dtype=np.float32)
    radii_squared = (src_D / 2.0) ** 2

    for t in prange(n_times):
        wind_dir = wind_dir_batch[t]
        for i in range(n_receivers):
            for k in range(n_sources):
                sun_vector = sun_vectors_batch[t, k]
                if sun_vector[2] <= 0:
                    continue

                denom = (wind_dir[0] * sun_vector[0] +
                        wind_dir[1] * sun_vector[1] +
                        wind_dir[2] * sun_vector[2])

                if abs(denom) < 1e-10:
                    continue

                line = lines_3d[k, i]
                numerator = (line[0] * wind_dir[0] +
                            line[1] * wind_dir[1] +
                            line[2] * wind_dir[2])
                si = -numerator / denom

                if si >= 0:
                    continue

                x = line[0] + si * sun_vector[0]
                y = line[1] + si * sun_vector[1]
                z = line[2] + si * sun_vector[2]
                dist_squared = x * x + y * y + z * z

                if dist_squared <= radii_squared[k]:
                    result[i, t] = 1.0
                    break

    return result

def run_speed_test():
    # Create test data
    n_sources = 100
    n_receivers = 500
    n_times = 250
    
    lines_3d = np.random.randn(n_sources, n_receivers, 3).astype(np.float32)
    wind_dir_batch = np.random.randn(n_times, 3).astype(np.float32)
    sun_vectors_batch = np.random.uniform(-1, 1, [n_sources, n_times, 3]).astype(np.float32)
    # sun_vectors_batch = np.random.randn(n_sources, n_times, 3).astype(np.float32)

    src_D = np.random.rand(n_sources).astype(np.float32)
    
    # Warm up JIT
    _ = calculate_rotor_shadow_batch(lines_3d, wind_dir_batch, sun_vectors_batch, src_D)
    # _ = calculate_rotor_shadow_batch2(lines_3d, wind_dir_batch, sun_vectors_batch, src_D)
    
    # Test original version
    start_time = time.time()
    for _ in range(10):
        result1 = calculate_rotor_shadow_batch(lines_3d, wind_dir_batch, sun_vectors_batch, src_D)
    original_time = (time.time() - start_time) / 10
    
    # wind_dir_batch = wind_dir_batch[::2] # filter night time (50%)
    # sun_vectors_batch = sun_vectors_batch[:,::2]
    # Test vectorized version
    start_time = time.time()
    for _ in range(10):
        result2 = process_batch(lines_3d, wind_dir_batch, sun_vectors_batch, src_D)
    vectorized_time = (time.time() - start_time) / 10
    
    # Verify results match
    # np.testing.assert_allclose(result1, result2, rtol=1e-5, atol=1e-5)
    
    print(f"#### Performance Results:")
    print(f"**Original version**: {original_time:.4f} seconds per iteration")
    print(f"**Vectorized version**: {vectorized_time:.4f} seconds per iteration")
    print(f"**Speedup**: {original_time/vectorized_time:.2f}x")

if __name__ == "__main__":
    run_speed_test()
