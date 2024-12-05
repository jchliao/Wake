import numpy as np
import time
from numba import jit, prange
import matplotlib.pyplot as plt

# Define both methods (original and optimized)
@jit(nopython=True, parallel=True)
def calculate_rotor_shadow_original(lines_3d, wind_dir_batch, sun_vectors_batch, src_D):
    n_sources, n_receivers, _ = lines_3d.shape
    n_times = len(sun_vectors_batch)
    result = np.zeros((n_receivers, n_times), dtype=np.float32)
    
    for i in prange(n_receivers):
        for j in range(n_times):
            for k in range(n_sources):
                if sun_vectors_batch[j,k,-1] <= 0:
                    break
                
                # Calculate denominator
                denom = 0.0
                for l in range(3):
                    denom += wind_dir_batch[j,l] * sun_vectors_batch[j,k,l]

                # Calculate si
                si = 0.0
                for l in range(3):
                    si -= lines_3d[k,i,l] * wind_dir_batch[j,l]
                si /= denom
                
                dist_squared = 0.0
                for l in range(3):
                    val = lines_3d[k,i,l] + si * sun_vectors_batch[j,k,l]
                    dist_squared += val * val
                
                if dist_squared <= (src_D[k] / 2)**2:
                    result[i,j] = 1.0 # add interpolation here! 
                    break
                
    return result

@jit(nopython=True, parallel=True)
def calculate_rotor_shadow_optimized(lines_3d, wind_dir_batch, sun_vectors_batch, src_D):
    n_sources, n_receivers, _ = lines_3d.shape
    n_times = len(sun_vectors_batch)
    result = np.zeros((n_receivers, n_times), dtype=np.float32)
    
    # Pre-calculate squared radii once
    radii_squared = (src_D / 2.0) ** 2
    
    for i in prange(n_receivers):
        for j in range(n_times):
            for k in range(n_sources):
                # Early exit for night time
                if sun_vectors_batch[j,k,2] <= 0:
                    break
                
                # Calculate denominator
                denom = (wind_dir_batch[j,0] * sun_vectors_batch[j,k,0] + 
                        wind_dir_batch[j,1] * sun_vectors_batch[j,k,1] + 
                        wind_dir_batch[j,2] * sun_vectors_batch[j,k,2])
                
                if abs(denom) < 1e-10:
                    continue
                
                # Calculate si
                si = -(lines_3d[k,i,0] * wind_dir_batch[j,0] + 
                      lines_3d[k,i,1] * wind_dir_batch[j,1] + 
                      lines_3d[k,i,2] * wind_dir_batch[j,2]) / denom
                
                # Calculate distance squared directly
                x = lines_3d[k,i,0] + si * sun_vectors_batch[j,k,0]
                y = lines_3d[k,i,1] + si * sun_vectors_batch[j,k,1]
                z = lines_3d[k,i,2] + si * sun_vectors_batch[j,k,2]
                dist_squared = x*x + y*y + z*z
                
                if dist_squared <= radii_squared[k]:
                    result[i,j] = 1.0
                    break
                    
    return result



def run_rotor_shadow_speed_test(test_sizes):
    """
    Run speed tests for different problem sizes
    """
    results = {
        'original': [],
        'optimized': [],
        'sizes': [],
        'speedup': []
    }
    
    for n_sources, n_receivers, n_times in test_sizes:
        # Generate test data
        lines_3d = np.random.rand(n_sources, n_receivers, 3).astype(np.float32)
        wind_dir_batch = np.random.rand(n_times, 3).astype(np.float32)
        sun_vectors_batch = np.random.rand(n_times, n_sources, 3).astype(np.float32)
        src_D = np.random.rand(n_sources).astype(np.float32)
        
        # Normalize vectors
        for i in range(n_times):
            norm = np.sqrt(np.sum(wind_dir_batch[i]**2))
            wind_dir_batch[i] /= norm
            for j in range(n_sources):
                norm = np.sqrt(np.sum(sun_vectors_batch[i,j]**2))
                sun_vectors_batch[i,j] /= norm
        
        # Warm up JIT
        _ = calculate_rotor_shadow_original(lines_3d, wind_dir_batch, sun_vectors_batch, src_D)
        _ = calculate_rotor_shadow_optimized(lines_3d, wind_dir_batch, sun_vectors_batch, src_D)
        
        # Test original method
        start = time.time()
        result_orig = calculate_rotor_shadow_original(lines_3d, wind_dir_batch, sun_vectors_batch, src_D)
        time_orig = time.time() - start
        
        # Test optimized method
        start = time.time()
        result_opt = calculate_rotor_shadow_optimized(lines_3d, wind_dir_batch, sun_vectors_batch, src_D)
        time_opt = time.time() - start
        
        # Verify results match
        if not np.allclose(result_orig, result_opt):
            print(f"Warning: Results don't match for size {n_sources}x{n_receivers}x{n_times}")
        
        speedup = time_orig/time_opt
        results['original'].append(time_orig)
        results['optimized'].append(time_opt)
        results['sizes'].append(f"{n_sources}x{n_receivers}x{n_times}")
        results['speedup'].append(speedup)
        
        print(f"\nTest size: {n_sources}x{n_receivers}x{n_times}")
        print(f"Original: {time_orig:.4f}s")
        print(f"Optimized: {time_opt:.4f}s")
        print(f"Speedup: {speedup:.2f}x")
        
    return results

# Define test sizes
test_sizes = [
    (10, 100, 24),   # Small
    (20, 500, 48),   # Medium
    (50, 1000, 96),  # Large
    (100, 2000, 500) # Very large
]

# Run tests
results = run_rotor_shadow_speed_test(test_sizes)

# Plot results
plt.figure(figsize=(12, 8))

# Execution time comparison
plt.subplot(2, 1, 1)
x = range(len(results['sizes']))
plt.bar([i-0.2 for i in x], results['original'], width=0.4, label='Original', color='blue', alpha=0.6)
plt.bar([i+0.2 for i in x], results['optimized'], width=0.4, label='Optimized', color='green', alpha=0.6)
plt.xticks(x, results['sizes'], rotation=45)
plt.ylabel('Time (seconds)')
plt.title('Execution Time Comparison')
plt.legend()
plt.grid(True)

# Speedup factor
plt.subplot(2, 1, 2)
plt.plot(x, results['speedup'], 'ro-', linewidth=2)
plt.xticks(x, results['sizes'], rotation=45)
plt.ylabel('Speedup Factor')
plt.title('Performance Improvement (Original/Optimized)')
plt.grid(True)

plt.tight_layout()
plt.show()
