import numpy as np
'''
implement DFT -  O(n squared)
x: array of voice signal
'''
def naive_dft(x):
    # v̂(m) = Σ v(n) e^{-2πimn/N}
    v = []
    N = len(x)
    for m in range(0, N):
        v_m = 0 # mth term
        for n in range(0, N):
            v_m += (x[n]*(np.e**(-2*np.pi*1j*m*n / N)))
        v.append(v_m)
    v = np.array(v)
    return v / (N**(1/2)) # Normalization


'''
implement recursive fft
x: array with length of power 2
normalize later
'''
def fft(x):
    N = len(x)
    # base case N = 1
    if N == 1:
        return x
    else:
        even_x = x[::2] # even
        odd_x = x[1::2] # odd
        E = fft(even_x)
        O = fft(odd_x)
    # combine
    v = np.zeros(N, dtype=complex)
    for m in range(0, N // 2):
        twiddle_factor = np.e**(-2*np.pi*1j*m / N)
        v[m] = E[m] + twiddle_factor*O[m]
        v[m + N//2] = E[m] - twiddle_factor*O[m]
    
    return v


x = []
N = 64
sample_rate = 64
amplitude1, frequency1 = 3, 1
amplitude2, frequency2 = 0.5, 16

for n in range(0, N):
    t_n = n / sample_rate
    x.append(amplitude1*np.sin(2*np.pi*frequency1*t_n) + amplitude2*np.sin(2*np.pi*frequency2*t_n))

# compare to ensure correctness
naive_dft_result = naive_dft(x)
numpy_result = np.fft.fft(x) / np.sqrt(N)

diff = []
for i in range(0, N):
    diff.append(numpy_result[i] - naive_dft_result[i])

print(np.max(np.abs(diff)))


fft_result = fft(x) / np.sqrt(N)

diff2 = []
for i in range(0, N):
    diff2.append(numpy_result[i] - fft_result[i])

print(np.max(np.abs(diff2)))



import time
import matplotlib.pyplot as plt


def make_signal(N, sample_rate=None):
    if sample_rate is None:
        sample_rate = N
    t = np.arange(N) / sample_rate
    x = 3 * np.sin(2*np.pi*1*t) + 0.5 * np.sin(2*np.pi*16*t)
    return x

def time_it(func, x, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        func(x)
        end = time.perf_counter()
        times.append(end - start)
    return min(times)

# powers of 2 to test
Ns = [2**k for k in range(4, 13)]  # 16 to 4096
NAIVE_CUTOFF = 2048  # skip naive DFT above this, too slow

results = {"N": [], "naive": [], "fft": [], "numpy": []}

for N in Ns:
    x = make_signal(N)
    results["N"].append(N)

    if N <= NAIVE_CUTOFF:
        results["naive"].append(time_it(naive_dft, x))
    else:
        results["naive"].append(np.nan)

    results["fft"].append(time_it(fft, x))
    results["numpy"].append(time_it(np.fft.fft, x))

    print(f"N={N:5d} | naive={results['naive'][-1]} | fft={results['fft'][-1]} | numpy={results['numpy'][-1]}")

# --- plot ---
N_arr = np.array(results["N"])

plt.figure(figsize=(8, 6))
plt.plot(N_arr, results["naive"], 'o-', label="Naive DFT (O(N^2))")
plt.plot(N_arr, results["fft"], 's-', label="Recursive FFT (O(N log N))")
plt.plot(N_arr, results["numpy"], '^-', label="numpy.fft")

# reference curves, scaled to roughly match data at largest common N
ref_N = N_arr[N_arr <= NAIVE_CUTOFF]
ref_idx = -1
c1 = results["naive"][len(ref_N)-1] / (ref_N[-1]**2)
c2 = results["fft"][len(ref_N)-1] / (ref_N[-1] * np.log2(ref_N[-1]))

plt.plot(N_arr, c1 * N_arr**2, '--', color='gray', alpha=0.6, label="c1 * N^2 (reference)")
plt.plot(N_arr, c2 * N_arr * np.log2(N_arr), ':', color='black', alpha=0.6, label="c2 * N log N (reference)")

plt.xscale('log')
plt.yscale('log')
plt.xlabel("N (signal length)")
plt.ylabel("Time (seconds)")
plt.title("Runtime Comparison: Naive DFT vs Recursive FFT vs numpy.fft")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("fft_benchmark.png", dpi=150)
plt.show()