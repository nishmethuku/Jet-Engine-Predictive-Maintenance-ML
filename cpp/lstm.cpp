// C++17 inference for the 2-layer LSTM RUL model, checked against PyTorch.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

constexpr int F = 16, H = 64, T = 30, G = 4 * H;

struct Layer {
    int in;
    std::vector<float> wih, whh, bih, bhh;  // row-major, as PyTorch stores them
    std::vector<float> cih, chh, bias;      // column-major copies for SIMD
};
struct Model { Layer l[2]; std::vector<float> head; float head_bias; };

static void read(std::ifstream& f, std::vector<float>& v, size_t n) {
    v.resize(n);
    if (!f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float))) { std::fprintf(stderr, "short read\n"); std::exit(1); }
}

static std::vector<float> transpose(const std::vector<float>& w, int cols) {
    std::vector<float> out(w.size());
    for (int r = 0; r < G; ++r)
        for (int c = 0; c < cols; ++c) out[c * G + r] = w[r * cols + c];
    return out;
}

static Model load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    Model m;
    for (int i = 0; i < 2; ++i) {
        Layer& l = m.l[i];
        l.in = i == 0 ? F : H;
        read(f, l.wih, G * l.in); read(f, l.whh, G * H); read(f, l.bih, G); read(f, l.bhh, G);
        l.cih = transpose(l.wih, l.in); l.chh = transpose(l.whh, H);
        l.bias.resize(G);
        for (int r = 0; r < G; ++r) l.bias[r] = l.bih[r] + l.bhh[r];
    }
    std::vector<float> b;
    read(f, m.head, H); read(f, b, 1); m.head_bias = b[0];
    return m;
}

// Baseline: textbook row-by-row dot products.
static void gates_naive(const Layer& l, const float* x, const float* h, float* g) {
    for (int r = 0; r < G; ++r) {
        float s = l.bih[r] + l.bhh[r];
        for (int c = 0; c < l.in; ++c) s += l.wih[r * l.in + c] * x[c];
        for (int c = 0; c < H; ++c) s += l.whh[r * H + c] * h[c];
        g[r] = s;
    }
}

#ifdef __AVX2__
// Column-major AXPY: contiguous memory, 8 floats per FMA.
static inline void axpy_cols(const float* w, const float* v, int cols, float* g) {
    for (int c = 0; c < cols; ++c) {
        const __m256 s = _mm256_set1_ps(v[c]);
        const float* col = w + c * G;
        for (int r = 0; r < G; r += 8)
            _mm256_storeu_ps(g + r, _mm256_fmadd_ps(_mm256_loadu_ps(col + r), s, _mm256_loadu_ps(g + r)));
    }
}
static void gates_simd(const Layer& l, const float* x, const float* h, float* g) {
    std::copy(l.bias.begin(), l.bias.end(), g);
    axpy_cols(l.cih.data(), x, l.in, g);
    axpy_cols(l.chh.data(), h, H, g);
}
#else
#define gates_simd gates_naive
#endif

static inline float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// PyTorch gate order: input, forget, cell, output.
static void cell_scalar(const float* g, float* h, float* c) {
    for (int k = 0; k < H; ++k) {
        c[k] = sigmoid(g[H + k]) * c[k] + sigmoid(g[k]) * std::tanh(g[2 * H + k]);
        h[k] = sigmoid(g[3 * H + k]) * std::tanh(c[k]);
    }
}

#ifdef __AVX2__
// exp(x) = 2^n * exp(r), with a degree-6 polynomial for exp(r), |r| <= ln2/2.
static inline __m256 exp8(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(x, _mm256_set1_ps(87.0f)));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720);
    for (float k : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(k));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}
static inline __m256 sigmoid8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}
static inline __m256 tanh8(__m256 x) {
    const __m256 two = _mm256_set1_ps(2.0f);
    return _mm256_fmsub_ps(two, sigmoid8(_mm256_mul_ps(two, x)), _mm256_set1_ps(1.0f));
}
static void cell_simd(const float* g, float* h, float* c) {
    for (int k = 0; k < H; k += 8) {
        const __m256 in = sigmoid8(_mm256_loadu_ps(g + k)), forget = sigmoid8(_mm256_loadu_ps(g + H + k));
        const __m256 cand = tanh8(_mm256_loadu_ps(g + 2 * H + k)), outg = sigmoid8(_mm256_loadu_ps(g + 3 * H + k));
        const __m256 next = _mm256_fmadd_ps(forget, _mm256_loadu_ps(c + k), _mm256_mul_ps(in, cand));
        _mm256_storeu_ps(c + k, next);
        _mm256_storeu_ps(h + k, _mm256_mul_ps(outg, tanh8(next)));
    }
}
// Keep four 8-float accumulators in registers instead of reloading g for every column.
static void gates_blocked(const Layer& l, const float* x, const float* h, float* g) {
    for (int r = 0; r < G; r += 32) {
        __m256 a[4];
        for (int j = 0; j < 4; ++j) a[j] = _mm256_loadu_ps(l.bias.data() + r + 8 * j);
        auto add = [&](const float* w, const float* v, int cols) {
            for (int c = 0; c < cols; ++c) {
                const __m256 s = _mm256_set1_ps(v[c]);
                for (int j = 0; j < 4; ++j) a[j] = _mm256_fmadd_ps(_mm256_loadu_ps(w + c * G + r + 8 * j), s, a[j]);
            }
        };
        add(l.cih.data(), x, l.in);
        add(l.chh.data(), h, H);
        for (int j = 0; j < 4; ++j) _mm256_storeu_ps(g + r + 8 * j, a[j]);
    }
}
#else
#define cell_simd cell_scalar
#define gates_blocked gates_naive
#endif

template <void (*Gates)(const Layer&, const float*, const float*, float*), void (*Cell)(const float*, float*, float*)>
static float forward(const Model& m, const float* window) {
    float h[2][H] = {}, c[2][H] = {}, g[G];
    for (int t = 0; t < T; ++t) {
        const float* x = window + t * F;
        for (int i = 0; i < 2; ++i) {
            Gates(m.l[i], x, h[i], g);
            Cell(g, h[i], c[i]);
            x = h[i];
        }
    }
    float out = m.head_bias;
    for (int k = 0; k < H; ++k) out += m.head[k] * h[1][k];
    return out;
}

using Fn = float (*)(const Model&, const float*);

static void run(const Model& m, Fn fn, const std::vector<float>& X, std::vector<float>& out, unsigned threads) {
    const size_t n = out.size();
    auto work = [&](size_t a, size_t b) { for (size_t i = a; i < b; ++i) out[i] = fn(m, X.data() + i * T * F); };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work, n * t / threads, n * (t + 1) / threads);
    work(0, n / threads);
    for (auto& th : pool) th.join();
}

#ifdef __AVX2__
// Batched: each of the 8 SIMD lanes is a different window. Four gate rows are
// computed together so their accumulators stay in registers.
static void forward8(const Model& m, const float* windows, float* out) {
    __m256 h[2][H], c[2][H], g[G], x0[F];
    for (int i = 0; i < 2; ++i)
        for (int k = 0; k < H; ++k) h[i][k] = c[i][k] = _mm256_setzero_ps();
    const __m256i stride = _mm256_setr_epi32(0, T * F, 2 * T * F, 3 * T * F, 4 * T * F, 5 * T * F, 6 * T * F, 7 * T * F);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < F; ++k) x0[k] = _mm256_i32gather_ps(windows + t * F + k, stride, 4);
        const __m256* x = x0;
        for (int i = 0; i < 2; ++i) {
            const Layer& l = m.l[i];
            for (int r = 0; r < G; r += 4) {
                __m256 a[4];
                for (int j = 0; j < 4; ++j) a[j] = _mm256_set1_ps(l.bias[r + j]);
                auto add = [&](const std::vector<float>& w, const __m256* v, int cols) {
                    for (int k = 0; k < cols; ++k)
                        for (int j = 0; j < 4; ++j) a[j] = _mm256_fmadd_ps(_mm256_broadcast_ss(&w[(r + j) * cols + k]), v[k], a[j]);
                };
                add(l.wih, x, l.in);
                add(l.whh, h[i], H);
                for (int j = 0; j < 4; ++j) g[r + j] = a[j];
            }
            for (int k = 0; k < H; ++k) {
                c[i][k] = _mm256_fmadd_ps(sigmoid8(g[H + k]), c[i][k], _mm256_mul_ps(sigmoid8(g[k]), tanh8(g[2 * H + k])));
                h[i][k] = _mm256_mul_ps(sigmoid8(g[3 * H + k]), tanh8(c[i][k]));
            }
            x = h[i];
        }
    }
    __m256 y = _mm256_set1_ps(m.head_bias);
    for (int k = 0; k < H; ++k) y = _mm256_fmadd_ps(_mm256_set1_ps(m.head[k]), h[1][k], y);
    _mm256_storeu_ps(out, y);
}
#endif

static void run_batched(const Model& m, const std::vector<float>& X, std::vector<float>& out, unsigned threads) {
    const size_t n = out.size(), blocks = n / 8;
    auto work = [&](size_t a, size_t b) {
        for (size_t i = a; i < b; ++i) {
#ifdef __AVX2__
            forward8(m, X.data() + i * 8 * T * F, out.data() + i * 8);
#else
            for (size_t j = i * 8; j < i * 8 + 8; ++j) out[j] = forward<gates_naive, cell_scalar>(m, X.data() + j * T * F);
#endif
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work, blocks * t / threads, blocks * (t + 1) / threads);
    work(0, blocks / threads);
    for (auto& th : pool) th.join();
    for (size_t j = blocks * 8; j < n; ++j) out[j] = forward<gates_blocked, cell_simd>(m, X.data() + j * T * F);
}

static double rmse(const std::vector<float>& p, const std::vector<float>& y) {
    double s = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double d = std::clamp(p[i], 0.0f, 125.0f) - y[i];
        s += d * d;
    }
    return std::sqrt(s / p.size());
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "cpp";
    const Model m = load((dir + "/weights.bin").c_str());
    std::ifstream f(dir + "/data.bin", std::ios::binary);
    int n = 0;
    if (!f.read(reinterpret_cast<char*>(&n), 4) || n <= 0) { std::fprintf(stderr, "run cpp/export.py first\n"); return 1; }
    std::vector<float> X, y, ref;
    read(f, X, size_t(n) * T * F); read(f, y, n); read(f, ref, n);

    const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    struct Case { const char* name; Fn fn; unsigned threads; };  // fn == nullptr: batched
    const Case cases[] = {{"naive, 1 thread", forward<gates_naive, cell_scalar>, 1},
                          {"SIMD matmul", forward<gates_simd, cell_scalar>, 1},
                          {"+ SIMD activations", forward<gates_simd, cell_simd>, 1},
                          {"+ register blocking", forward<gates_blocked, cell_simd>, 1},
                          {"+ all threads", forward<gates_blocked, cell_simd>, cores},
                          {"batched x8, 1 thread", nullptr, 1},
                          {"batched x8, threads", nullptr, cores}};
    std::printf("windows=%d threads=%u PyTorch RMSE=%.4f\n", n, cores, rmse(ref, y));
    bool ok = true;
    for (const auto& k : cases) {
        std::vector<float> out(n);
        std::vector<double> secs;
        for (int rep = 0; rep < 5; ++rep) {
            const auto a = std::chrono::steady_clock::now();
            if (k.fn) run(m, k.fn, X, out, k.threads);
            else run_batched(m, X, out, k.threads);
            secs.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(secs.begin(), secs.end());
        float err = 0;
        for (int i = 0; i < n; ++i) err = std::max(err, std::fabs(out[i] - ref[i]));
        ok = ok && err < 1e-2f;
        std::printf("%-21s %10.0f windows/s  max |diff vs PyTorch|=%.2e  RMSE=%.4f\n", k.name, n / secs[2], err, rmse(out, y));
    }
    std::puts(ok ? "PARITY OK" : "PARITY FAILED");
    return ok ? 0 : 1;
}
