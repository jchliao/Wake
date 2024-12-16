import time

import numpy as np
from numba import jit, prange


@jit(nopython=True, parallel=False)
def calculate_tower_shadow_batch(lines_3d, sun_vectors_batch, tower_diameter):
    tower_radius = tower_diameter / 2
    n_sources, n_receivers, _ = lines_3d.shape
    n_times = sun_vectors_batch.shape[1]
    result = np.zeros((n_receivers, n_times), dtype=np.bool_)

    for j in prange(n_receivers):
        for k in range(n_times):
            for i in range(n_sources):
                sun_vector = sun_vectors_batch[i, k]
                sun_x, sun_y, sun_z = sun_vector

                sun_perp_x = -sun_y
                sun_perp_y = sun_x
                norm = np.hypot(sun_perp_x, sun_perp_y)
                if norm > 0:
                    sun_perp_x /= norm
                    sun_perp_y /= norm

                sun_xy_norm = np.hypot(sun_x, sun_y)
                sun_elev = sun_z / sun_xy_norm if sun_xy_norm > 0 else 0.0

                if sun_elev <= 0:
                    break

                line = lines_3d[i, j]
                line_x, line_y, line_z = line

                perp_dist = sun_x * line_x + sun_y * line_y
                if perp_dist < 0:
                    continue

                parallel_dist = abs(sun_perp_x * line_x + sun_perp_y * line_y)
                if parallel_dist > tower_radius[i]:
                    continue

                line_xy_norm = np.hypot(line_x, line_y)
                if line_xy_norm > 0:
                    line_elev = line_z / line_xy_norm
                    if sun_elev <= line_elev:
                        result[j, k] = True
                        break
                elif line_z > 0:
                    result[j, k] = True
                    break

    return result


def calculate_tower_shadow_batch_vectorized(lines_3d, sun_vectors_batch, tower_diameter):     # i:src, j:rec, k:time, l:dim
    sun_perp = np.stack([
        -sun_vectors_batch[..., 1],
        sun_vectors_batch[..., 0],
        np.zeros_like(sun_vectors_batch[..., 0])
    ], axis=-1)
    sun_perp_norm = np.linalg.norm(sun_perp[..., :2], axis=-1, keepdims=True)
    sun_perp = np.divide(
        sun_perp,
        sun_perp_norm,
        out=np.zeros_like(sun_perp),
        where=sun_perp_norm != 0
    )

    sun_xy_norm = np.linalg.norm(sun_vectors_batch[..., :2], axis=-1)
    sun_elevation = np.divide(
        sun_vectors_batch[..., 2],
        sun_xy_norm,
        out=np.zeros_like(sun_vectors_batch[..., 2]),
        where=sun_xy_norm != 0
    )

    perp_dist = np.einsum('ikl, ijl -> ijk', sun_vectors_batch[..., :2], lines_3d[..., :2])
    parallel_dist = np.abs(np.einsum('ikl, ijl -> ijk', sun_perp[..., :2], lines_3d[..., :2]))

    lines_xy_norm = np.linalg.norm(lines_3d[..., :2], axis=-1)
    receiver_elevation = np.where(
        lines_xy_norm > 0,
        lines_3d[..., 2] / lines_xy_norm,
        np.inf
    )

    perp_mask = perp_dist < 0
    parallel_mask = parallel_dist > (tower_diameter / 2)[:, np.newaxis, np.newaxis]
    elevation_mask = (
        (sun_elevation[:, np.newaxis, :] > 0) &
        (sun_elevation[:, np.newaxis, :] <= receiver_elevation[:, :, np.newaxis])
    )

    shadow_mask = (~perp_mask) & (~parallel_mask) & elevation_mask
    return np.any(shadow_mask, axis=0)


def run_speed_test():
    # Create test data
    n_sources = 100
    n_receivers = 500
    n_times = 250
    
    lines_3d = np.random.randn(n_sources, n_receivers, 3).astype(np.float32)
    sun_vectors_batch = np.random.uniform(-1, 1, [n_sources, n_times, 3]).astype(np.float32)

    src_D = np.random.rand(n_sources).astype(np.float32)
    
    # Warm up JIT
    _ = calculate_tower_shadow_batch(lines_3d, sun_vectors_batch, src_D)
    
    # Test original version
    start_time = time.time()
    for _ in range(10):
        result1 = calculate_tower_shadow_batch(lines_3d,sun_vectors_batch, src_D)
    original_time = (time.time() - start_time) / 10
    

    start_time = time.time()
    for _ in range(10):
        result2 = calculate_tower_shadow_batch_vectorized(lines_3d, sun_vectors_batch, src_D)
    vectorized_time = (time.time() - start_time) / 10
    
    # np.testing.assert_array_equal(result1, result2)
    
    print(f"#### Performance Results:")
    print(f"**Original version**: {original_time:.4f} seconds per iteration")
    print(f"**Vectorized version**: {vectorized_time:.4f} seconds per iteration")
    print(f"**Speedup**: {original_time/vectorized_time:.2f}x")

if __name__ == "__main__":
    run_speed_test()
