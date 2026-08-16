# Fast Fourier Transform

**Directed Reading Program | Fall 2025**

### Project Overview
* **Engaged** in a semester-long directed reading program to analyze the mathematical principles and applications of the Fast Fourier Transform (FFT) under one-on-one mentorship.
* **Investigated** foundational concepts of harmonic analysis to build a rigorous understanding of the FFT algorithm and its computational advantages.
* **Delivered** a technical presentation on the recursive matrix factorization of the FFT, detailing the mathematical derivation of its O(N log N) computational complexity.
* **Implemented** a naive O(N²) DFT and a recursive Cooley-Tukey FFT from scratch in Python, directly translating the matrix factorization derivation into working code.
* **Validated** correctness of both implementations against `numpy.fft.fft`, achieving max absolute error on the order of 1e-14 to 1e-15 (floating-point noise).
* **Benchmarked** runtime of the naive DFT, custom FFT, and `numpy.fft` across signal lengths from N=16 to N=4096, empirically confirming O(N²) vs. O(N log N) scaling by fitting reference growth curves against measured data on a log-log plot.

### Contents
* `fft.pdf`: The final presentation slides.
* `fft.py`: Naive DFT and recursive FFT implementations, correctness checks, and runtime benchmarking.
* `fft_benchmark.png`: Log-log plot comparing empirical runtime growth of naive DFT, custom FFT, and `numpy.fft`.