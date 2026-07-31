// SpMM Kernel Benchmark for Intel GPU (B70 / BMG-G31)
// Benchmarks the SpMMCsr kernel at representative graph sizes.
// Usage: ./bench_spmm [--iters N] [--warmup M]

#include <sycl/sycl.hpp>
#include <iostream>
#include <fstream>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <random>

// Simplified SpMMCsr kernel (same pattern as the migrated one)
template <typename Idx, typename DType>
void SpMMCsrKernel_bench(
    sycl::queue& q,
    const DType* ufeat, const DType* efeat, DType* out,
    const Idx* indptr, const Idx* indices,
    int64_t N, int64_t F, int64_t E, int block_size)
{
    const int64_t global = N * block_size;
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> it) {
                const int64_t rid = it.get_group(0);
                if (rid >= N) return;
                const int64_t tid = it.get_local_id(0);
                const int64_t stride = block_size;
                const Idx i_start = indptr[rid];
                const Idx i_end = indptr[rid + 1];

                for (int64_t j = tid; j < F; j += stride) {
                    DType accum = 0;
                    for (Idx e = i_start; e < i_end; ++e) {
                        accum += ufeat[indices[e] * F + j] + efeat[e * F + j];
                    }
                    out[rid * F + j] = accum;
                }
            });
    });
}

// Generate a random CSR graph with roughly avg_degree edges per node
void generate_test_graph(int64_t N, int64_t avg_deg, int64_t& E,
                         std::vector<int32_t>& indptr,
                         std::vector<int32_t>& indices) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> src_dist(0, N - 1);
    std::uniform_int_distribution<int32_t> deg_dist(avg_deg / 2, avg_deg * 3 / 2);

    indptr.resize(N + 1);
    indptr[0] = 0;
    for (int64_t i = 0; i < N; ++i) {
        int deg = std::max(1, deg_dist(rng));
        indptr[i + 1] = indptr[i] + deg;
    }
    E = indptr[N];
    indices.resize(E);
    for (int64_t i = 0; i < E; ++i) {
        indices[i] = src_dist(rng);
    }
}

double benchmark(sycl::queue& q, int64_t N, int64_t F, int64_t E,
                 int32_t* indptr_d, int32_t* indices_d,
                 float* ufeat_d, float* efeat_d, float* out_d,
                 int block_size, int warmup, int iters) {
    // Warmup
    for (int i = 0; i < warmup; ++i) {
        SpMMCsrKernel_bench<int32_t, float>(q, ufeat_d, efeat_d, out_d,
                                            indptr_d, indices_d, N, F, E, block_size);
        q.wait();
    }

    // Timed iterations
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        SpMMCsrKernel_bench<int32_t, float>(q, ufeat_d, efeat_d, out_d,
                                            indptr_d, indices_d, N, F, E, block_size);
        q.wait();
    }
    auto end = std::chrono::high_resolution_clock::now();

    double total_us = std::chrono::duration<double, std::micro>(end - start).count();
    return total_us / iters;  // microseconds per iteration
}

int main(int argc, char** argv) {
    int warmup = 3, iters = 20;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
    }

    try {
        sycl::queue q(sycl::gpu_selector_v);
        std::cout << "{\n  \"device\": \""
                  << q.get_device().get_info<sycl::info::device::name>() << "\",\n";
        std::cout << "  \"benchmark\": \"SpMMCsr\",\n  \"results\": [\n";

        constexpr int BLOCK = 256;

        // Representative shapes for GNN workloads:
        // (nodes, features, avg_degree) tuples
        struct Shape { const char* name; int64_t N; int64_t F; int64_t avg_deg; };
        Shape shapes[] = {
            {"small_cora",     2708,   64,   4},    // Cora-like
            {"medium_pubmed",  19717,  64,   5},    // PubMed-like
            {"medium_reddit",  20000,  128,  10},   // Reddit-like
            {"large_products", 50000,  128,  15},   // OGBN-Products-like
            {"large_papers",   100000, 256,  10},   // OGBN-Papers100M-like subgraph
            {"huge_deep",      50000,  512,  30},   // Deep GNN with large features
        };
        const int n_shapes = sizeof(shapes) / sizeof(shapes[0]);

        for (int s = 0; s < n_shapes; ++s) {
            auto& shape = shapes[s];

            std::vector<int32_t> indptr, indices;
            int64_t E;
            generate_test_graph(shape.N, shape.avg_deg, E, indptr, indices);

            // Allocate device memory
            int32_t* indptr_d = sycl::malloc_device<int32_t>(shape.N + 1, q);
            int32_t* indices_d = sycl::malloc_device<int32_t>(E, q);
            float* ufeat_d = sycl::malloc_device<float>(shape.N * shape.F, q);
            float* efeat_d = sycl::malloc_device<float>(E * shape.F, q);
            float* out_d = sycl::malloc_device<float>(shape.N * shape.F, q);

            // Initialize with random data
            std::vector<float> ufeat_host(shape.N * shape.F);
            std::vector<float> efeat_host(E * shape.F);
            std::mt19937 rng(12345);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (auto& v : ufeat_host) v = dist(rng);
            for (auto& v : efeat_host) v = dist(rng);

            q.memcpy(indptr_d, indptr.data(), (shape.N + 1) * sizeof(int32_t));
            q.memcpy(indices_d, indices.data(), E * sizeof(int32_t));
            q.memcpy(ufeat_d, ufeat_host.data(), shape.N * shape.F * sizeof(float));
            q.memcpy(efeat_d, efeat_host.data(), E * shape.F * sizeof(float));
            q.wait();

            double us = benchmark(q, shape.N, shape.F, E, indptr_d, indices_d,
                                  ufeat_d, efeat_d, out_d, BLOCK, warmup, iters);

            // Compute bandwidth utilization
            double bytes_read = (shape.N + 1) * sizeof(int32_t)   // indptr
                              + E * sizeof(int32_t)                // indices
                              + shape.N * shape.F * sizeof(float)  // ufeat
                              + E * shape.F * sizeof(float);       // efeat
            double bytes_write = shape.N * shape.F * sizeof(float); // out
            double total_bytes = bytes_read + bytes_write;
            double bw_gbps = total_bytes / (us * 1000.0);  // GB/s (us→ms→s)
            double peak_bw = 608.0;  // B70 peak
            double bw_pct = 100.0 * bw_gbps / peak_bw;

            std::cout << "    {\"name\": \"" << shape.name << "\","
                      << "\"N\": " << shape.N << ","
                      << "\"F\": " << shape.F << ","
                      << "\"avg_deg\": " << shape.avg_deg << ","
                      << "\"E\": " << E << ","
                      << "\"time_us\": " << us << ","
                      << "\"bw_gbps\": " << bw_gbps << ","
                      << "\"bw_pct\": " << bw_pct << "}";

            if (s < n_shapes - 1) std::cout << ",";
            std::cout << std::endl;

            // Free
            sycl::free(indptr_d, q);
            sycl::free(indices_d, q);
            sycl::free(ufeat_d, q);
            sycl::free(efeat_d, q);
            sycl::free(out_d, q);
        }

        std::cout << "  ]\n}" << std::endl;
        return 0;
    } catch (const sycl::exception& e) {
        std::cerr << "SYCL error: " << e.what() << std::endl;
        return 1;
    }
}