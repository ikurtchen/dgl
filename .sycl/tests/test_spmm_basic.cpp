// SYCL SpMM basic correctness test for Intel GPU (B70 / BMG-G31)
// Validates that the SpMMCsrKernel produces correct results against a CPU reference.
// This is a standalone test — does not require the full DGL build.

#include <sycl/sycl.hpp>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <cstring>

// Minimal SpMMCsr kernel for testing (simplified copy of the SYCL migration).
// In the full DGL SYCL migration, this is in src/array/sycl/spmm.cpp.
// Here we inline a simplified version for standalone testing.

template <typename Idx, typename DType, typename BinaryOp, typename ReduceOp>
void SpMMCsrKernel_sycl(
    sycl::queue& q,
    const DType* ufeat, const DType* efeat, DType* out,
    Idx* arg_u, Idx* arg_e,
    const Idx* indptr, const Idx* indices, const Idx* edge_map,
    int64_t N, int64_t M, int64_t E,
    int64_t ufeat_len, int64_t efeat_len, int64_t out_len,
    int block_size)
{
    // One work-group per output row
    const int64_t global = N * block_size;
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> it) {
                const int64_t rid = it.get_group(0);
                if (rid >= N) return;
                const int64_t tid = it.get_local_id(0);
                const int64_t stride = it.get_local_range(0);

                // Per-row neighbor loop
                const Idx i_start = indptr[rid];
                const Idx i_end = indptr[rid + 1];

                for (int64_t j = tid; j < out_len; j += stride) {
                    DType accum = ReduceOp::zero();
                    Idx arg_u_val = -1, arg_e_val = -1;

                    for (Idx e = i_start; e < i_end; ++e) {
                        const Idx src = indices[e];
                        const Idx eid = edge_map ? edge_map[e] : e;
                        const DType* uoff = ufeat + src * ufeat_len;
                        const DType* eoff = efeat + eid * efeat_len;
                        DType val = BinaryOp::Call(uoff + j, eoff + j);
                        ReduceOp::CallArg(&accum, &arg_u_val, &arg_e_val, val, src, eid);
                    }
                    ReduceOp::Write(&out[rid * out_len + j], &arg_u[rid * out_len + j],
                                    &arg_e[rid * out_len + j], accum, arg_u_val, arg_e_val);
                }
            });
    });
}

// Simple functors: add + sum (no atomics needed for CSR since per-row)
struct AddFunctor {
    static inline float Call(const float* a, const float* b) { return *a + *b; }
};

struct SumReduce {
    static constexpr float zero() { return 0.0f; }
    static inline void CallArg(float* accum, int32_t*, int32_t*, float val, int32_t, int32_t) {
        *accum += val;
    }
    static inline void Write(float* out, int32_t*, int32_t*, float val, int32_t, int32_t) {
        *out = val;
    }
};

// CPU reference for SpMM on CSR
void spmm_cpu_reference(
    const float* ufeat, const float* efeat, float* out,
    const int32_t* indptr, const int32_t* indices,
    int32_t N, int32_t ufeat_len, int32_t efeat_len)
{
    for (int32_t r = 0; r < N; ++r) {
        for (int32_t j = 0; j < ufeat_len; ++j) {
            float sum = 0.0f;
            for (int32_t e = indptr[r]; e < indptr[r + 1]; ++e) {
                int32_t src = indices[e];
                sum += ufeat[src * ufeat_len + j] + efeat[e * efeat_len + j];
            }
            out[r * ufeat_len + j] = sum;
        }
    }
}

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v);
        std::cout << "Running on: "
                  << q.get_device().get_info<sycl::info::device::name>() << std::endl;

        // Small test problem: 4 nodes, 3 features, 6 edges
        const int32_t N = 4;  // output rows (dest nodes)
        const int32_t F = 3;  // feature dim
        const int32_t E = 6;  // edges

        // CSR graph: edges going to node 0: none, node 1: src 0→1, node 2: src 0→2 and 1→2, node 3: src 0→3,1→3,2→3
        int32_t indptr_host[] = {0, 0, 1, 3, 6};
        int32_t indices_host[] = {0, 0, 1, 0, 1, 2};

        // Input features
        float ufeat_host[N * F] = {
            1.0f, 2.0f, 3.0f,  // node 0
            4.0f, 5.0f, 6.0f,  // node 1
            7.0f, 8.0f, 9.0f,  // node 2
            0.0f, 0.0f, 0.0f   // node 3 (unused dest)
        };
        float efeat_host[E * F] = {
            0.1f, 0.2f, 0.3f,  // edge 0: 0→1
            0.4f, 0.5f, 0.6f,  // edge 1: 0→2
            0.7f, 0.8f, 0.9f,  // edge 2: 1→2
            0.2f, 0.3f, 0.4f,  // edge 3: 0→3
            0.5f, 0.6f, 0.7f,  // edge 4: 1→3
            0.8f, 0.9f, 1.0f   // edge 5: 2→3
        };

        // Allocate device memory
        int32_t* indptr_dev = sycl::malloc_device<int32_t>(N + 1, q);
        int32_t* indices_dev = sycl::malloc_device<int32_t>(E, q);
        float* ufeat_dev = sycl::malloc_device<float>(N * F, q);
        float* efeat_dev = sycl::malloc_device<float>(E * F, q);
        float* out_dev = sycl::malloc_device<float>(N * F, q);
        int32_t* arg_u_dev = sycl::malloc_device<int32_t>(N * F, q);
        int32_t* arg_e_dev = sycl::malloc_device<int32_t>(N * F, q);

        q.memcpy(indptr_dev, indptr_host, (N + 1) * sizeof(int32_t));
        q.memcpy(indices_dev, indices_host, E * sizeof(int32_t));
        q.memcpy(ufeat_dev, ufeat_host, N * F * sizeof(float));
        q.memcpy(efeat_dev, efeat_host, E * F * sizeof(float));
        q.fill(out_dev, 0.0f, N * F);
        q.wait();

        // Run SYCL SpMM
        constexpr int BLOCK = 256;
        SpMMCsrKernel_sycl<int32_t, float, AddFunctor, SumReduce>(
            q, ufeat_dev, efeat_dev, out_dev, arg_u_dev, arg_e_dev,
            indptr_dev, indices_dev, nullptr,
            N, 0, E, F, F, F, BLOCK);
        q.wait();

        // Copy result back
        float out_sycl[N * F];
        q.memcpy(out_sycl, out_dev, N * F * sizeof(float)).wait();

        // Compute CPU reference
        float out_cpu[N * F] = {0};
        spmm_cpu_reference(ufeat_host, efeat_host, out_cpu, indptr_host, indices_host, N, F, F);

        // Compare
        const float rtol = 1e-5f;
        const float atol = 1e-6f;
        bool pass = true;
        std::cout << "\nSpMMCsr Correctness Test:\n";
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < F; j++) {
                int idx = i * F + j;
                float diff = std::fabs(out_sycl[idx] - out_cpu[idx]);
                float tol = atol + rtol * std::fabs(out_cpu[idx]);
                if (diff > tol) {
                    std::cout << "  FAIL at [" << i << "," << j << "]: SYCL=" << out_sycl[idx]
                              << " CPU=" << out_cpu[idx] << " diff=" << diff << " tol=" << tol
                              << std::endl;
                    pass = false;
                }
            }
        }
        if (pass) {
            std::cout << "  PASS: all outputs match CPU reference within tolerance\n";
        }

        // Print results
        std::cout << "\nSYCL output:\n";
        for (int i = 0; i < N; i++) {
            std::cout << "  row " << i << ": ";
            for (int j = 0; j < F; j++) std::cout << out_sycl[i * F + j] << " ";
            std::cout << std::endl;
        }
        std::cout << "CPU reference:\n";
        for (int i = 0; i < N; i++) {
            std::cout << "  row " << i << ": ";
            for (int j = 0; j < F; j++) std::cout << out_cpu[i * F + j] << " ";
            std::cout << std::endl;
        }

        // Cleanup
        sycl::free(indptr_dev, q);
        sycl::free(indices_dev, q);
        sycl::free(ufeat_dev, q);
        sycl::free(efeat_dev, q);
        sycl::free(out_dev, q);
        sycl::free(arg_u_dev, q);
        sycl::free(arg_e_dev, q);

        std::cout << "\nTest " << (pass ? "PASSED" : "FAILED") << std::endl;
        return pass ? 0 : 1;
    } catch (const sycl::exception& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        return 1;
    }
}