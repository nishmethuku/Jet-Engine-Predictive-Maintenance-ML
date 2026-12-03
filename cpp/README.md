# C++ inference for the LSTM RUL model

C++17 port of the deployed 2-layer PyTorch LSTM (inference only). Run `make bench` inside `cpp/` (needs the Python requirements, g++ and, for the speedups, AVX2 + FMA).

Measured on a 2-thread Intel Xeon 2.30GHz cloud VM, 20,631 FD001 windows, median of 5 runs, two benchmark invocations:

| Version | Windows/s |
|---|---|
| Naive C++, 1 thread | 1.3k to 1.4k |
| AVX2 matrix-vector, 1 thread | 2.9k to 3.0k |
| + vectorized sigmoid/tanh | 6.0k to 6.9k |
| + register blocking | 10.3k to 11.1k |
| + 2 threads | 17.0k to 18.1k |
| Reference: PyTorch, 1 thread, batch 1024 | 24.7k to 28.1k |

Max absolute difference from PyTorch outputs is about 1.2e-4 cycles. PyTorch is still faster because it batches windows; batched matrix multiplication is the next step.
