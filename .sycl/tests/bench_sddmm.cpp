// SDDMM Kernel Benchmark for Intel GPU (B70 / BMG-G31)
// Benchmarks the SDDMMCoo kernel at representative graph sizes.

#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>

// Simplified SDDMMCoo kernel (edge-parallel dot-product)
template <typename Idx, typename DType>
void SDDMMCooKernel_bench(
    sycl::queue& q,
    const DType* ufeat, const DType* vfeat, DType* out,
    const Idx* row, const Idx* col,
    int64_t E, int64_t K, int block_size)
{
    const int64_t global = ((E + block_size - 1) / block_size) * block_size;
    q.parallel_for(sycl::nd_range<1>(global, block_size), [=](sycl::nd_item<1> it) {
        const int64_t e = it.get_global_id(0);
        if (e >= E) return;
        const Idx src = row[e];
        const Idx dst = col[e];
        DType dot = 0;
        for (int64_t k = 0; k < K; ++k) {
            dot += ufeat[src * K + k] * vfeat[dst * K + k];
        }
        out[e] = dot;
    });
}

void generate_test_coo(int64_t N, int64_t E, std::vector<int32_t>& row, std::vector<int32_t>& col) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> dist(0, N - 1);
    row.resize(E); col.resize(E);
    for (int64_t i = 0; i < E; ++i) {
        row[i] = dist(rng);
        col[i] = dist(rng);
    }
}

double benchmark(sycl::queue& q, int64_t N, int64_t E, int64_t K,
                 int32_t* row_d, int32_t* col_d,
                 float* ufeat_d, float* vfeat_d, float* out_d,
                 int block_size, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        SDDMMCooKernel_bench<int32_t, float>(q, ufeat_d, vfeat_d, out_d,
                                              row_d, col_d, E, K, block_size);
        q.wait();
    }
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        SDDMMCooKernel_bench<int32_t, float>(q, ufeat_d, vfeat_d, out_d,
                                              row_d, col_d, E, K, block_size);
        q.wait();
    }
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::micro>(end - start).count() / iters;
}

int main(int argc, char** argv) {
    int warmup = 3, iters = 20;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
    }
    try {
        sycl::queue q(sycl::gpu_selector_v);
        std::cout << "{ \"benchmark\": \"SDDMMCoo\", \"results\": [\n";
        constexpr int BLOCK = 256;

        struct Shape { const char* name; int64_t N; int64_t E; int64_t K; };
        Shape shapes[] = {
            {"cora_like",     2708,   10556,    64},
            {"pubmed_like",   19717,  44338,    64},
            {"reddit_like",   20000,  200000,   128},
            {"products_like", 50000,  750000,   128},
            {"papers_like",   100000, 1000000,  256},
        };
        const int n_shapes = sizeof(shapes) / sizeof(shapes[0]);

        for (int s = 0; s < n_shapes; ++s) {
            auto& shape = shapes[s];
            std::vector<int32_t> row, col;
            generate_test_coo(shape.N, shape.E, row, col);

            int32_t* row_d = sycl::malloc_device<int32_t>(shape.E, q);
            int32_t* col_d = sycl::malloc_device<int32_t>(shape.E, q);
            float* ufeat_d = sycl::malloc_device<float>(shape.N * shape.K, q);
            float* vfeat_d = sycl::malloc_device<float>(shape.N * shape.K, q);
            float* out_d = sycl::malloc_device<float>(shape.E, q);

            std::vector<float> ufeat(shape.N * shape.K), vfeat(shape.N * shape.K);
            std::mt19937 rng(12345);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (auto& v : ufeat) v = dist(rng);
            for (auto& v : vfeat) v = dist(rng);
            q.memcpy(row_d, row.data(), shape.E * sizeof(int32_t));
            q.memcpy(col_d, col.data(), shape.E * sizeof(int32_t));
            q.memcpy(ufeat_d, ufeat.data(), shape.N * shape.K * sizeof(float));
            q.memcpy(vfeat_d, vfeat.data(), shape.N * shape.K * sizeof(float));
            q.wait();

            double us = benchmark(q, shape.N, shape.E, shape.K, row_d, col_d,
                                  ufeat_d, vfeat_d, out_d, BLOCK, warmup, iters);

            // FLOPS: 2*K per edge (mul+add) = 2*E*K
            double gflops = (2.0 * shape.E * shape.K) / (us * 1000.0); // us→ms→GFLOPS
            double peak = 22940.0; // B70 FP32 peak GFLOPS
            double pct = 100.0 * gflops / peak;

            std::cout << "  {\"name\":\"" << shape.name << "\",\"N\":" << shape.N
                      << ",\"E\":" << shape.E << ",\"K\":" << shape.K
                      << ",\"time_us\":" << us << ",\"gflops\":" << gflops
                      << ",\"pct_peak\":" << pct << "}";
            if (s < n_shapes - 1) std::cout << ",";
            std::cout << std::endl;

            sycl::free(row_d, q); sycl::free(col_d, q);
            sycl::free(ufeat_d, q); sycl::free(vfeat_d, q); sycl::free(out_d, q);
        }
        std::cout << "]}\n";
        return 0;
    } catch (const sycl::exception& e) {
        std::cerr << "SYCL error: " << e.what() << std::endl;
        return 1;
    }
}