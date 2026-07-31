// SYCL Array Ops correctness test for Intel GPU
// Tests element-wise binary ops and fill/range kernels.

#include <sycl/sycl.hpp>
#include <iostream>
#include <cmath>
#include <cstdlib>

// Minimal BinaryElewise kernel (array-array add)
template <typename DType>
void binary_elewise_add(sycl::queue& q, const DType* a, const DType* b, DType* out, int64_t N) {
    constexpr int WG = 256;
    const int64_t global = ((N + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
        const int64_t i = it.get_global_id(0);
        if (i < N) out[i] = a[i] + b[i];
    });
}

template <typename DType>
void fill_kernel(sycl::queue& q, DType* out, int64_t N, DType val) {
    constexpr int WG = 256;
    const int64_t global = ((N + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
        const int64_t i = it.get_global_id(0);
        if (i < N) out[i] = val;
    });
}

template <typename IdType>
void range_kernel(sycl::queue& q, IdType* out, IdType low, int64_t N) {
    constexpr int WG = 256;
    const int64_t global = ((N + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
        const int64_t i = it.get_global_id(0);
        if (i < N) out[i] = static_cast<IdType>(low + i);
    });
}

// SegmentReduce-like operation: segmented sum over variable-length rows
template <typename DType, typename IdType>
void segment_reduce_sum(sycl::queue& q, const DType* feat, const IdType* offsets,
                        DType* out, int64_t num_rows, int64_t feat_dim) {
    constexpr int WG = 256;
    const int64_t global = num_rows * WG;
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
            const int64_t row = it.get_group(0);
            if (row >= num_rows) return;
            const int64_t tid = it.get_local_id(0);
            const int64_t stride = WG;
            const IdType start = offsets[row];
            const IdType end = offsets[row + 1];
            for (int64_t j = tid; j < feat_dim; j += stride) {
                DType sum = 0;
                for (IdType i = start; i < end; ++i) {
                    sum += feat[i * feat_dim + j];
                }
                out[row * feat_dim + j] = sum;
            }
        });
    });
}

// ScatterAdd: atomic scatter
template <typename DType, typename IdType>
void scatter_add(sycl::queue& q, const DType* feat, const IdType* idx,
                 DType* out, int64_t num_rows, int64_t feat_dim) {
    constexpr int WG = 256;
    const int64_t global = ((num_rows + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
        const int64_t i = it.get_global_id(0);
        if (i >= num_rows) return;
        const IdType target = idx[i];
        for (int64_t j = 0; j < feat_dim; ++j) {
            auto ref = sycl::atomic_ref<DType, sycl::memory_order::relaxed,
                                        sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>(
                out[target * feat_dim + j]);
            ref += feat[i * feat_dim + j];
        }
    });
}

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v);
        std::cout << "Running on: "
                  << q.get_device().get_info<sycl::info::device::name>() << std::endl;

        bool all_pass = true;

        // === Test 1: BinaryElewise Add ===
        {
            const int64_t N = 1000;
            float a[N], b[N], expected[N];
            for (int64_t i = 0; i < N; i++) {
                a[i] = i * 1.0f;
                b[i] = i * 0.5f;
                expected[i] = a[i] + b[i];
            }

            float *d_a = sycl::malloc_device<float>(N, q);
            float *d_b = sycl::malloc_device<float>(N, q);
            float *d_out = sycl::malloc_device<float>(N, q);
            q.memcpy(d_a, a, N * sizeof(float));
            q.memcpy(d_b, b, N * sizeof(float));
            q.wait();

            binary_elewise_add(q, d_a, d_b, d_out, N);
            q.wait();

            float result[N];
            q.memcpy(result, d_out, N * sizeof(float)).wait();

            float max_diff = 0.0f;
            for (int64_t i = 0; i < N; i++)
                max_diff = std::max(max_diff, std::fabs(result[i] - expected[i]));

            std::cout << "BinaryElewise Add: max_diff=" << max_diff
                      << (max_diff < 1e-5f ? " PASS" : " FAIL") << std::endl;
            if (max_diff >= 1e-5f) all_pass = false;

            sycl::free(d_a, q); sycl::free(d_b, q); sycl::free(d_out, q);
        }

        // === Test 2: Fill ===
        {
            const int64_t N = 500;
            float *d_out = sycl::malloc_device<float>(N, q);
            fill_kernel(q, d_out, N, 42.0f);
            q.wait();

            float result[N];
            q.memcpy(result, d_out, N * sizeof(float)).wait();
            bool pass = true;
            for (int64_t i = 0; i < N; i++)
                if (result[i] != 42.0f) { pass = false; break; }
            std::cout << "Fill: " << (pass ? "PASS" : "FAIL") << std::endl;
            if (!pass) all_pass = false;
            sycl::free(d_out, q);
        }

        // === Test 3: Range ===
        {
            const int64_t N = 100;
            int32_t *d_out = sycl::malloc_device<int32_t>(N, q);
            range_kernel(q, d_out, 10, N);
            q.wait();

            int32_t result[N];
            q.memcpy(result, d_out, N * sizeof(int32_t)).wait();
            bool pass = true;
            for (int64_t i = 0; i < N; i++)
                if (result[i] != 10 + i) { pass = false; break; }
            std::cout << "Range: " << (pass ? "PASS" : "FAIL") << std::endl;
            if (!pass) all_pass = false;
            sycl::free(d_out, q);
        }

        // === Test 4: SegmentReduce (sum) ===
        {
            const int64_t rows = 3, dim = 4;
            const int32_t offsets[] = {0, 2, 3, 5};  // row 0: items 0-1, row 1: item 2, row 2: items 3-4
            float feat[] = {
                1,2,3,4,   // item 0
                5,6,7,8,   // item 1
                9,8,7,6,   // item 2
                5,4,3,2,   // item 3
                1,0,-1,-2  // item 4
            };
            float expected_row0[] = {6,8,10,12};   // 1+5, 2+6, 3+7, 4+8
            float expected_row1[] = {9,8,7,6};     // 9,8,7,6
            float expected_row2[] = {6,4,2,0};     // 5+1, 4+0, 3-1, 2-2

            int32_t *d_offsets = sycl::malloc_device<int32_t>(rows + 1, q);
            float *d_feat = sycl::malloc_device<float>(5 * dim, q);
            float *d_out = sycl::malloc_device<float>(rows * dim, q);
            q.memcpy(d_offsets, offsets, (rows + 1) * sizeof(int32_t));
            q.memcpy(d_feat, feat, 5 * dim * sizeof(float));
            q.wait();

            segment_reduce_sum(q, d_feat, d_offsets, d_out, rows, dim);
            q.wait();

            float result[rows * dim];
            q.memcpy(result, d_out, rows * dim * sizeof(float)).wait();

            bool pass = true;
            auto check = [&](int r, const float* exp) {
                for (int j = 0; j < dim; j++) {
                    float diff = std::fabs(result[r * dim + j] - exp[j]);
                    if (diff > 1e-4f) {
                        std::cout << "  SegmentReduce mismatch row " << r << " col " << j
                                  << ": got " << result[r * dim + j] << " exp " << exp[j] << std::endl;
                        pass = false;
                    }
                }
            };
            check(0, expected_row0);
            check(1, expected_row1);
            check(2, expected_row2);
            std::cout << "SegmentReduce Sum: " << (pass ? "PASS" : "FAIL") << std::endl;
            if (!pass) all_pass = false;

            sycl::free(d_offsets, q); sycl::free(d_feat, q); sycl::free(d_out, q);
        }

        // === Test 5: ScatterAdd ===
        {
            const int64_t rows = 3, dim = 2;
            int32_t idx[] = {0, 2, 0};  // scatter row 0 → 0, row 1 → 2, row 2 → 0
            float feat[] = {
                1,2,   // row 0
                3,4,   // row 1
                5,6    // row 2
            };
            float expected[] = {
                6,8,    // row 0: 1+5, 2+6
                0,0,    // row 1: nothing
                3,4     // row 2: 3,4
            };

            int32_t *d_idx = sycl::malloc_device<int32_t>(rows, q);
            float *d_feat = sycl::malloc_device<float>(rows * dim, q);
            float *d_out = sycl::malloc_device<float>(3 * dim, q);
            q.memcpy(d_idx, idx, rows * sizeof(int32_t));
            q.memcpy(d_feat, feat, rows * dim * sizeof(float));
            q.fill(d_out, 0.0f, 3 * dim);
            q.wait();

            scatter_add(q, d_feat, d_idx, d_out, rows, dim);
            q.wait();

            float result[3 * dim];
            q.memcpy(result, d_out, 3 * dim * sizeof(float)).wait();

            bool pass = true;
            for (int i = 0; i < 3 * dim; i++) {
                if (std::fabs(result[i] - expected[i]) > 1e-4f) {
                    std::cout << "  ScatterAdd mismatch at " << i << ": got " << result[i]
                              << " exp " << expected[i] << std::endl;
                    pass = false;
                }
            }
            std::cout << "ScatterAdd: " << (pass ? "PASS" : "FAIL") << std::endl;
            if (!pass) all_pass = false;

            sycl::free(d_idx, q); sycl::free(d_feat, q); sycl::free(d_out, q);
        }

        std::cout << "\nAll tests " << (all_pass ? "PASSED" : "FAILED") << std::endl;
        return all_pass ? 0 : 1;
    } catch (const sycl::exception& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        return 1;
    }
}