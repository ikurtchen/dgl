// Combined benchmark: SegmentReduce, BinaryElewiseAdd, GatherMMScatter
// Self-contained SYCL — no DGL headers.
// Target: Intel Arc Pro B70 (BMG-G31), FP32 peak 22.94 TFLOPS, BW 608 GB/s.

#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

static constexpr double PEAK_FP32_GFLOPS = 22940.0;   // B70
static constexpr double PEAK_BW_GBS     = 608.0;       // B70

inline int find_num_threads(int dim, int max_nthrs = 256) {
    if (dim <= 0) return 1;
    int ret = max_nthrs;
    while (ret > dim) ret >>= 1;
    return ret;
}

inline int find_num_blocks(int n, int max_nblks = 65535) {
    return (n < max_nblks) ? n : max_nblks;
}

// ─────────────────────────────────────────────────────────────────────────
// 1. SegmentReduce: segmented sum over variable rows
// ─────────────────────────────────────────────────────────────────────────

void launch_segment_reduce(
    sycl::queue& q,
    float* feat_d, int32_t* offsets_d, float* out_d,
    int64_t n, int64_t dim)
{
    int ntx  = find_num_threads(dim);
    int nbx  = find_num_blocks(static_cast<int>(n));
    int nby  = find_num_blocks((dim + ntx - 1) / ntx);
    int nblks = nbx * nby;
    int nthrs = ntx;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(nblks * nthrs, nthrs),
            [=](sycl::nd_item<1> item) {
                int gidx     = item.get_global_id(0);
                int block_x  = gidx / ntx;
                int thread_x = gidx % ntx;
                int row      = block_x / nby;
                int col      = (block_x % nby) * ntx + thread_x;

                while (row < n) {
                    int c = col;
                    while (c < dim) {
                        float accum = 0.0f;
                        for (int32_t i = offsets_d[row]; i < offsets_d[row + 1]; ++i)
                            accum += static_cast<float>(feat_d[i * dim + c]);
                        out_d[row * dim + c] = accum;
                        c += nby * ntx;
                    }
                    row += nbx;
                }
            });
    });
}

// ─────────────────────────────────────────────────────────────────────────
// 2. Binary Elementwise Add
// ─────────────────────────────────────────────────────────────────────────

void launch_elewise_add(
    sycl::queue& q, float* a_d, float* b_d, float* c_d, int64_t N)
{
    int ntx   = 256;
    int nblks = static_cast<int>((N + ntx - 1) / ntx);
    q.parallel_for(sycl::nd_range<1>(nblks * ntx, ntx),
        [=](sycl::nd_item<1> item) {
            int64_t i = item.get_global_id(0);
            if (i < N) c_d[i] = a_d[i] + b_d[i];
        });
}

// ─────────────────────────────────────────────────────────────────────────
// 3. Gather-MM Scatter (simplified, shared-memory tiling)
// ─────────────────────────────────────────────────────────────────────────

void launch_gather_mm_scatter(
    sycl::queue& q,
    float* A_d, float* B_d, float* C_d,
    int32_t* idx_a_d, int32_t* idx_b_d, int32_t* idx_c_d,
    int64_t rows, int64_t in_len, int64_t out_len)
{
    const int ntx  = 128;
    const int warp = 32;
    int nbx = static_cast<int>((rows * warp + ntx - 1) / ntx);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_A(sycl::range<1>(4 * 64), h);
        h.parallel_for(sycl::nd_range<1>(nbx * ntx, ntx),
            [=](sycl::nd_item<1> item) {
                unsigned tId   = item.get_local_id(0);
                unsigned lane  = tId & 31;
                unsigned gId   = item.get_global_id(0);
                unsigned row   = gId >> 5;

                if (row >= (unsigned)rows) return;

                unsigned lrow  = row & 3;
                int32_t ra     = idx_a_d[row];
                int32_t rb     = idx_b_d[row];
                int32_t rc     = idx_c_d[row];

                const int32_t B_off = rb * (int32_t)in_len * (int32_t)out_len;
                const int     TILE  = 64;

                int a_tile = TILE;
                for (unsigned k0 = 0; k0 < (unsigned)in_len; k0 += 64) {
                    if ((int)(in_len - k0) < a_tile) a_tile = (int)(in_len - k0);
                    for (unsigned l = lane; l < (unsigned)a_tile; l += 32)
                        sh_A[lrow * TILE + l] = A_d[ra * in_len + (k0 + l)];
                    sycl::group_barrier(item.get_sub_group());

                    for (unsigned ol = 0; ol < (unsigned)out_len; ol += 32) {
                        float reg = 0.0f;
                        unsigned l = lane;
                        if (l < (unsigned)out_len) {
                            for (int i = 0; i < a_tile; ++i) {
                                float av = sh_A[lrow * TILE + i];
                                reg += av * B_d[B_off + ((i + (int)k0) * (int)out_len + (int)(ol + l))];
                            }
                            sycl::atomic_ref<float, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space>
                                ref(C_d[rc * out_len + (ol + l)]);
                            ref += reg;
                        }
                    }
                }
            });
    });
}

// ── Timing helper ─────────────────────────────────────────────────────────

template <typename F>
double time_kernel(sycl::queue& q, F&& launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) { launch(); q.wait(); }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i)   { launch(); q.wait(); }
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

// ─────────────────────────────────────────────────────────────────────────
//  main
// ─────────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    int warmup = 5, iters = 20;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        if (strcmp(argv[i], "--iters")  == 0 && i + 1 < argc) iters  = atoi(argv[++i]);
    }

    try {
        sycl::queue q(sycl::gpu_selector_v);
        auto dev = q.get_device();
        std::cout << "{ \"device\": \"" << dev.get_info<sycl::info::device::name>() << "\",\n";
        std::cout << "  \"peak_fp32_gflops\": " << PEAK_FP32_GFLOPS << ",\n";
        std::cout << "  \"peak_bw_gbs\": " << PEAK_BW_GBS << ",\n";
        std::cout << "  \"results\": [\n";

        bool first = true;
        auto comma = [&]() -> const char* {
            if (first) { first = false; return ""; }
            return ",";
        };

        // ================================================================
        // 1. SegmentReduce benchmarks
        // ================================================================
        {
            struct Case { const char* name; int64_t n_rows; int64_t dim; int avg_seg; };
            Case cases[] = {
                {"segred_5k_128_avg10",   5000,  128, 10},
                {"segred_5k_128_avg50",   5000,  128, 50},
                {"segred_5k_128_avg200",  5000,  128, 200},
                {"segred_20k_256_avg100", 20000, 256, 100},
            };

            for (auto& c : cases) {
                int64_t n_feat = c.n_rows * c.avg_seg;

                std::vector<float>  feat(n_feat * c.dim);
                std::vector<int32_t> offsets(c.n_rows + 1);
                std::vector<float>  out(c.n_rows * c.dim);

                std::mt19937 rng(42);
                std::uniform_real_distribution<float> fdist(0.0f, 1.0f);
                for (auto& v : feat) v = fdist(rng);

                offsets[0] = 0;
                for (int64_t i = 0; i < c.n_rows; ++i) {
                    int seg = c.avg_seg + (static_cast<int>(rng()) % 5 - 2);
                    if (seg < 1) seg = 1;
                    offsets[i + 1] = offsets[i] + seg;
                }
                int64_t actual_n_feat = offsets[c.n_rows];

                float*   feat_d    = sycl::malloc_device<float>(actual_n_feat * c.dim, q);
                int32_t* offsets_d = sycl::malloc_device<int32_t>(c.n_rows + 1, q);
                float*   out_d     = sycl::malloc_device<float>(c.n_rows * c.dim, q);

                q.memcpy(feat_d,    feat.data(),    actual_n_feat * c.dim * sizeof(float));
                q.memcpy(offsets_d, offsets.data(), (c.n_rows + 1) * sizeof(int32_t));
                q.memcpy(out_d,     out.data(),     c.n_rows * c.dim * sizeof(float));
                q.wait();

                double us = time_kernel(q, [&]() {
                    launch_segment_reduce(q, feat_d, offsets_d, out_d, c.n_rows, c.dim);
                }, warmup, iters);

                double gflops = static_cast<double>(actual_n_feat * c.dim) / (us * 1000.0);
                double pct    = 100.0 * gflops / PEAK_FP32_GFLOPS;

                std::cout << std::fixed << std::setprecision(3);
                std::cout << "    " << comma() << "{\"kernel\":\"SegmentReduce\","
                          << "\"name\":\"" << c.name << "\","
                          << "\"n_rows\":"   << c.n_rows << ","
                          << "\"dim\":"      << c.dim << ","
                          << "\"avg_seg\":"  << c.avg_seg << ","
                          << "\"actual_feat\":" << actual_n_feat << ","
                          << "\"time_us\":"  << us << ","
                          << "\"gflops\":"   << gflops << ","
                          << "\"pct_peak\":" << pct << "}\n";

                sycl::free(feat_d, q); sycl::free(offsets_d, q); sycl::free(out_d, q);
            }
        }

        // ================================================================
        // 2. Elementwise binary add (10M elements)
        // ================================================================
        {
            const int64_t N = 10000000;
            std::vector<float> a_h(N), b_h(N), c_h(N);
            std::mt19937 rng(123);
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            for (int64_t i = 0; i < N; ++i) { a_h[i] = dist(rng); b_h[i] = dist(rng); }

            float* a_d = sycl::malloc_device<float>(N, q);
            float* b_d = sycl::malloc_device<float>(N, q);
            float* c_d = sycl::malloc_device<float>(N, q);
            q.memcpy(a_d, a_h.data(), N * sizeof(float));
            q.memcpy(b_d, b_h.data(), N * sizeof(float));
            q.memcpy(c_d, c_h.data(), N * sizeof(float));
            q.wait();

            double us = time_kernel(q, [&]() {
                launch_elewise_add(q, a_d, b_d, c_d, N);
            }, warmup, iters);

            double bytes    = 3.0 * N * sizeof(float);
            double bw_gbs   = bytes / (us * 1e-6) / 1e9;
            double bw_pct   = 100.0 * bw_gbs / PEAK_BW_GBS;
            double gflops   = static_cast<double>(N) / (us * 1000.0);
            double flop_pct = 100.0 * gflops / PEAK_FP32_GFLOPS;

            std::cout << std::fixed << std::setprecision(3);
            std::cout << "    " << comma() << "{\"kernel\":\"BinaryElewiseAdd\","
                      << "\"name\":\"add_10M\","
                      << "\"N\":" << N << ","
                      << "\"time_us\":" << us << ","
                      << "\"bw_gbs\":"  << bw_gbs << ","
                      << "\"bw_pct_peak\":" << bw_pct << ","
                      << "\"gflops\":"  << gflops << ","
                      << "\"pct_peak\":" << flop_pct << "}\n";

            sycl::free(a_d, q); sycl::free(b_d, q); sycl::free(c_d, q);
        }

        // ================================================================
        // 3. Gather-MM Scatter
        // ================================================================
        {
            const int64_t rows    = 1024;
            const int64_t in_len  = 64;
            const int64_t out_len = 64;
            const int32_t src_rows = 256;

            std::mt19937 rng(42);
            std::uniform_real_distribution<float> fdist(0.0f, 1.0f);

            std::vector<float> A_h(rows * in_len);
            std::vector<float> B_h(src_rows * in_len * out_len);
            std::vector<float> C_h(rows * out_len, 0.0f);
            for (auto& v : A_h) v = fdist(rng);
            for (auto& v : B_h) v = fdist(rng);

            std::vector<int32_t> ia(rows), ib(rows), ic(rows);
            std::uniform_int_distribution<int32_t> idist(0, src_rows - 1);
            for (int64_t i = 0; i < rows; ++i) {
                ia[i] = idist(rng);
                ib[i] = idist(rng);
                ic[i] = static_cast<int32_t>(i);
            }

            float*   A_d    = sycl::malloc_device<float>(rows * in_len, q);
            float*   B_d    = sycl::malloc_device<float>(src_rows * in_len * out_len, q);
            float*   C_d    = sycl::malloc_device<float>(rows * out_len, q);
            int32_t* ia_d   = sycl::malloc_device<int32_t>(rows, q);
            int32_t* ib_d   = sycl::malloc_device<int32_t>(rows, q);
            int32_t* ic_d   = sycl::malloc_device<int32_t>(rows, q);

            q.memcpy(A_d,  A_h.data(),  rows * in_len * sizeof(float));
            q.memcpy(B_d,  B_h.data(),  src_rows * in_len * out_len * sizeof(float));
            q.memcpy(C_d,  C_h.data(),  rows * out_len * sizeof(float));
            q.memcpy(ia_d, ia.data(),   rows * sizeof(int32_t));
            q.memcpy(ib_d, ib.data(),   rows * sizeof(int32_t));
            q.memcpy(ic_d, ic.data(),   rows * sizeof(int32_t));
            q.wait();

            double us = time_kernel(q, [&]() {
                launch_gather_mm_scatter(
                    q, A_d, B_d, C_d, ia_d, ib_d, ic_d, rows, in_len, out_len);
            }, warmup, iters);

            double gflops = 2.0 * rows * in_len * out_len / (us * 1000.0);
            double pct    = 100.0 * gflops / PEAK_FP32_GFLOPS;

            std::cout << std::fixed << std::setprecision(3);
            std::cout << "    " << comma() << "{\"kernel\":\"GatherMMScatter\","
                      << "\"name\":\"gathermm_1024x64\","
                      << "\"rows\":"     << rows << ","
                      << "\"in_len\":"   << in_len << ","
                      << "\"out_len\":"  << out_len << ","
                      << "\"src_rows\":" << src_rows << ","
                      << "\"time_us\":"  << us << ","
                      << "\"gflops\":"   << gflops << ","
                      << "\"pct_peak\":" << pct << "}\n";

            sycl::free(A_d, q);  sycl::free(B_d, q);  sycl::free(C_d, q);
            sycl::free(ia_d, q); sycl::free(ib_d, q); sycl::free(ic_d, q);
        }

        std::cout << "  ]\n}\n";
        return 0;
    } catch (const sycl::exception& e) {
        std::cerr << "SYCL error: " << e.what() << std::endl;
        return 1;
    }
}