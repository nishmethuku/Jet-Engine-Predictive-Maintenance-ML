# C++ inference for the LSTM RUL model

C++17 port of the deployed 2-layer PyTorch LSTM (inference only). Run `make bench` inside `cpp/` (needs the Python requirements, g++ and, for the speedups, AVX2 + FMA).

Measured on a 2-thread Intel Xeon 2.30GHz cloud VM, 20,631 FD001 windows, median of 5 runs, range over three benchmark invocations:

| Version | Windows/s |
|---|---|
| Naive C++, 1 thread | 1.2k to 1.4k |
| AVX2 matrix-vector, 1 thread | 2.5k to 2.7k |
| + vectorized sigmoid/tanh | 5.3k to 6.1k |
| + register blocking | 10.6k to 11.2k |
| + 2 threads | 18.7k to 22.3k |
| Batched x8 (one window per SIMD lane), 1 thread | 13.5k to 16.5k |
| Batched x8, 2 threads | 23.6k to 29.9k |
| Reference: PyTorch, 1 thread, batch 1024 | 20.5k to 26.9k |

Max absolute difference from PyTorch outputs is about 1.2e-4 cycles. Batched C++ is about 12x the naive version on 1 thread, but PyTorch is still faster thread for thread.
