// SDDMM Work-Group Tiled Kernel V2 — WG-per-source-node SLM Caching for Intel B70 (Xe2)
//
// Algorithm: 1D source-node WG-level tiling (256 threads per WG, not sub-groups).
//   - Edges grouped by source node (CPU histogram + prefix-sum, same as tiled v1)
//   - One whole work-group per active source node — much better occupancy
//   - All 256 threads cooperatively load the source node's U row into SLM (vectorized float4)
//   - Each thread processes edges in a grid-stride loop (chunking for high-degree nodes)
//   - Dot-product: SLM source (float4, cached) × global destination (float4) with 4-way ILP
//   - For nodes with >WG_SIZE edges: WG loops over edge batches
//
// Compared against:
//   1. Naive edge-parallel scalar kernel
//   2. Baseline float4+4xILP edge-parallel kernel
//   3. Sub-group tiled kernel (v1, 16-lane SG, multi-SG per WG)
//
// Build: icpx -fsycl -O3 -o /tmp/bench_sddmm_tiled_v2 .sycl/tests/bench_sddmm_tiled_v2.cpp
// Run:   /tmp/bench_sddmm_tiled_v2 --warmup 5 --iters 20

#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <iomanip>
#include <algorithm>
#include <numeric>

static constexpr int WG_SIZE = 256;
static constexpr double PEAK_FP32_GFLOPS = 22940.0;

void group_by_src(const int32_t* row, const int32_t* col, int N, int64_t E,
                   std::vector<int32_t>& src_deg, std::vector<int32_t>& src_off,
                   std::vector<int32_t>& scols, std::vector<int32_t>& sidx)
{
    src_deg.assign(N, 0);
    for (int64_t e = 0; e < E; ++e) src_deg[row[e]]++;
    src_off.resize(N + 1); src_off[0] = 0;
    for (int i = 0; i < N; ++i) src_off[i + 1] = src_off[i] + src_deg[i];
    scols.resize(E); sidx.resize(E);
    std::vector<int32_t> cur = src_off;
    for (int64_t e = 0; e < E; ++e) {
        int s = row[e], p = cur[s]++;
        scols[p] = col[e]; sidx[p] = static_cast<int32_t>(e);
    }
}

// Naive: edge-parallel scalar
void sddmm_naive(
    sycl::queue& q, const float* uf, const float* vf, float* out,
    const int32_t* row, const int32_t* col, int64_t E, int K, int bsz)
{
    int64_t g = ((E + bsz - 1) / bsz) * bsz;
    int K_ = K;
    q.parallel_for(sycl::nd_range<1>(g, bsz), [=](sycl::nd_item<1> it) {
        int64_t e = it.get_global_id(0);
        if (e >= E) return;
        int s = row[e], d = col[e];
        float dot = 0.0f;
        for (int k = 0; k < K_; ++k) dot += uf[s * K_ + k] * vf[d * K_ + k];
        out[e] = dot;
    });
}

// Baseline: edge-parallel float4 + 4x ILP
void sddmm_baseline(
    sycl::queue& q, const float* uf, const float* vf, float* out,
    const int32_t* row, const int32_t* col, int64_t E, int K, int bsz)
{
    int64_t g = ((E + bsz - 1) / bsz) * bsz;
    int K_ = K;
    q.parallel_for(sycl::nd_range<1>(g, bsz), [=](sycl::nd_item<1> it) {
        int64_t e = it.get_global_id(0);
        if (e >= E) return;
        int s = row[e], d = col[e];
        using float4 = sycl::vec<float, 4>;
        const float4* u4 = reinterpret_cast<const float4*>(uf + s * K_);
        const float4* v4 = reinterpret_cast<const float4*>(vf + d * K_);
        float4 a0{0,0,0,0},a1{0,0,0,0},a2{0,0,0,0},a3{0,0,0,0};
        int K4 = K_ >> 2, KA = (K4 / 16) * 16, i = 0;
        for (; i < KA; i += 16) {
            a0 += u4[i+0]*v4[i+0]+u4[i+4]*v4[i+4]+u4[i+8]*v4[i+8]+u4[i+12]*v4[i+12];
            a1 += u4[i+1]*v4[i+1]+u4[i+5]*v4[i+5]+u4[i+9]*v4[i+9]+u4[i+13]*v4[i+13];
            a2 += u4[i+2]*v4[i+2]+u4[i+6]*v4[i+6]+u4[i+10]*v4[i+10]+u4[i+14]*v4[i+14];
            a3 += u4[i+3]*v4[i+3]+u4[i+7]*v4[i+7]+u4[i+11]*v4[i+11]+u4[i+15]*v4[i+15];
        }
        for (; i < K4; ++i) a0 += u4[i] * v4[i];
        float4 acc = a0 + a1 + a2 + a3;
        float dot = acc.x()+acc.y()+acc.z()+acc.w();
        if (int rem = K_ & 3) {
            for (int r = 0; r < rem; ++r) dot += uf[s*K_+K4*4+r] * vf[d*K_+K4*4+r];
        }
        out[e] = dot;
    });
}

// SG-tiled V1: 16-lane SG, multi-SG per WG
template<int K_T>
void sddmm_tiled_sg_k(
    sycl::queue& q,
    const float* uf, const float* vf, float* out,
    const int32_t* src_off, const int32_t* scols, const int32_t* sidx,
    const int32_t* act_src, int N_act,
    int sg_sz, int sgs_per_wg)
{
    constexpr int K = K_T;
    int wg_sz = sg_sz * sgs_per_wg;
    int n_grps = (N_act + sgs_per_wg - 1) / sgs_per_wg;
    int64_t gsz = static_cast<int64_t>(n_grps) * wg_sz;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> us(sycl::range<1>(K * sgs_per_wg), cgh);
        cgh.parallel_for(sycl::nd_range<1>(gsz, wg_sz), [=](sycl::nd_item<1> it) {
            using float4 = sycl::vec<float, 4>;
            int g = it.get_group(0), li = it.get_local_id(0);
            int sg = li / sg_sz, ln = li % sg_sz;
            int ni = g * sgs_per_wg + sg;
            if (ni >= N_act) return;

            int src = act_src[ni];
            int es = src_off[src], ee = src_off[src + 1];
            if (ee <= es) return;

            int so = sg * K;
            constexpr int K4 = K >> 2, KA = (K4 / 16) * 16;

            const float4* u4g = reinterpret_cast<const float4*>(uf + src * K);
            float4* u4s = reinterpret_cast<float4*>(&us[so]);
            for (int k = ln; k < K4; k += sg_sz) u4s[k] = u4g[k];
            if constexpr (K & 3) {
                for (int k = K4 * 4 + ln; k < K; k += sg_sz)
                    us[so + k] = uf[src * K + k];
            }
            sycl::group_barrier(it.get_sub_group());

            for (int e = es + ln; e < ee; e += sg_sz) {
                int dst = scols[e], oi = sidx[e];
                const float4* v4 = reinterpret_cast<const float4*>(vf + dst * K);

                float4 a0{0,0,0,0},a1{0,0,0,0},a2{0,0,0,0},a3{0,0,0,0};
                int i = 0;
                for (; i < KA; i += 16) {
                    float4 u0=u4s[i+0], u1=u4s[i+1], u2=u4s[i+2], u3=u4s[i+3];
                    float4 u4=u4s[i+4], u5=u4s[i+5], u6=u4s[i+6], u7=u4s[i+7];
                    float4 u8=u4s[i+8], u9=u4s[i+9], u10=u4s[i+10],u11=u4s[i+11];
                    float4 u12=u4s[i+12],u13=u4s[i+13],u14=u4s[i+14],u15=u4s[i+15];
                    a0 += u0*v4[i+0]+u4*v4[i+4]+u8*v4[i+8]+u12*v4[i+12];
                    a1 += u1*v4[i+1]+u5*v4[i+5]+u9*v4[i+9]+u13*v4[i+13];
                    a2 += u2*v4[i+2]+u6*v4[i+6]+u10*v4[i+10]+u14*v4[i+14];
                    a3 += u3*v4[i+3]+u7*v4[i+7]+u11*v4[i+11]+u15*v4[i+15];
                }
                for (; i < K4; ++i) a0 += u4s[i] * v4[i];
                float4 acc = a0 + a1 + a2 + a3;
                float dot = acc.x()+acc.y()+acc.z()+acc.w();
                if constexpr (K & 3) {
                    for (int r = K4 * 4; r < K; ++r)
                        dot += us[so + r] * vf[dst * K + r];
                }
                out[oi] = dot;
            }
        });
    });
}

void sddmm_tiled_sg(
    sycl::queue& q,
    const float* uf, const float* vf, float* out,
    const int32_t* src_off, const int32_t* scols, const int32_t* sidx,
    const int32_t* act_src, int N_act, int K,
    int sg_sz, int sgs_per_wg)
{
    switch (K) {
    case 64:  sddmm_tiled_sg_k<64>(q, uf, vf, out, src_off, scols, sidx, act_src, N_act, sg_sz, sgs_per_wg); break;
    case 128: sddmm_tiled_sg_k<128>(q, uf, vf, out, src_off, scols, sidx, act_src, N_act, sg_sz, sgs_per_wg); break;
    case 256: sddmm_tiled_sg_k<256>(q, uf, vf, out, src_off, scols, sidx, act_src, N_act, sg_sz, sgs_per_wg); break;
    default:  sddmm_tiled_sg_k<512>(q, uf, vf, out, src_off, scols, sidx, act_src, N_act, sg_sz, sgs_per_wg); break;
    }
}

// ─── V2: WG-level source-node SLM caching (256 threads per WG) ─────────
//
// One WG per active source node.
// SLM layout: [K] floats for the source node's U row.
// All 256 threads cooperatively load U row into SLM using float4 vectorized loads,
// each thread loading K/WG_SIZE float4 elements in strided fashion.
// Then a WG barrier, followed by per-thread edge processing in grid-stride loop.
// For high-degree nodes (>WG_SIZE edges): WG loops over edge batches of WG_SIZE.

template<int K_T>
void sddmm_tiled_wg_k(
    sycl::queue& q,
    const float* uf, const float* vf, float* out,
    const int32_t* src_off, const int32_t* scols, const int32_t* sidx,
    const int32_t* act_src, int N_act)
{
    constexpr int K = K_T;
    constexpr int K4 = K >> 2;
    constexpr int KA = (K4 / 16) * 16;
    constexpr int STEPS = K4 / WG_SIZE;
    constexpr int REM_K4 = K4 % WG_SIZE;
    constexpr int SCALAR_STEPS = (K - K4 * 4) / WG_SIZE;
    constexpr int SCALAR_REM = (K - K4 * 4) % WG_SIZE;

    int64_t gsz = static_cast<int64_t>(N_act) * WG_SIZE;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> u_slm(sycl::range<1>(K), cgh);
        cgh.parallel_for(sycl::nd_range<1>(gsz, WG_SIZE), [=](sycl::nd_item<1> it) {
            using float4 = sycl::vec<float, 4>;

            int gid = it.get_group(0);
            int lid = it.get_local_id(0);

            if (gid >= N_act) return;

            int src = act_src[gid];
            int es = src_off[src], ee = src_off[src + 1];
            int nedges = ee - es;
            if (nedges <= 0) return;

            float4* u4_slm = reinterpret_cast<float4*>(&u_slm[0]);
            const float4* u4_global = reinterpret_cast<const float4*>(uf + src * K);

            // Cooperative vectorized load of source row into SLM
            if constexpr (STEPS > 0) {
                for (int s = 0; s < STEPS; ++s) {
                    int k4 = lid * STEPS + s;
                    u4_slm[k4] = u4_global[k4];
                }
            }
            if constexpr (REM_K4 > 0) {
                if (lid < REM_K4) {
                    int k4 = STEPS * WG_SIZE + lid;
                    u4_slm[k4] = u4_global[k4];
                }
            }
            if constexpr (K & 3) {
                if constexpr (SCALAR_STEPS > 0) {
                    for (int s = 0; s < SCALAR_STEPS; ++s) {
                        int k = K4 * 4 + lid * SCALAR_STEPS + s;
                        u_slm[k] = uf[src * K + k];
                    }
                }
                if constexpr (SCALAR_REM > 0) {
                    if (lid < SCALAR_REM) {
                        int k = K4 * 4 + SCALAR_STEPS * WG_SIZE + lid;
                        u_slm[k] = uf[src * K + k];
                    }
                }
            }
            sycl::group_barrier(it.get_group());

            // Process edges in grid-stride loop. For high-degree nodes this
            // naturally chunkifies — each thread processes nedges/WG_SIZE edges
            // (plus one extra for the remainder if lid < rem).
            for (int e = es + lid; e < ee; e += WG_SIZE) {
                int dst = scols[e], oi = sidx[e];
                const float4* v4 = reinterpret_cast<const float4*>(vf + dst * K);

                float4 a0{0,0,0,0}, a1{0,0,0,0}, a2{0,0,0,0}, a3{0,0,0,0};
                int i = 0;
                for (; i < KA; i += 16) {
                    float4 u0  = u4_slm[i+0];
                    float4 u1  = u4_slm[i+1];
                    float4 u2  = u4_slm[i+2];
                    float4 u3  = u4_slm[i+3];
                    float4 u4  = u4_slm[i+4];
                    float4 u5  = u4_slm[i+5];
                    float4 u6  = u4_slm[i+6];
                    float4 u7  = u4_slm[i+7];
                    float4 u8  = u4_slm[i+8];
                    float4 u9  = u4_slm[i+9];
                    float4 u10 = u4_slm[i+10];
                    float4 u11 = u4_slm[i+11];
                    float4 u12 = u4_slm[i+12];
                    float4 u13 = u4_slm[i+13];
                    float4 u14 = u4_slm[i+14];
                    float4 u15 = u4_slm[i+15];
                    a0 += u0*v4[i+0]  + u4*v4[i+4]  + u8*v4[i+8]  + u12*v4[i+12];
                    a1 += u1*v4[i+1]  + u5*v4[i+5]  + u9*v4[i+9]  + u13*v4[i+13];
                    a2 += u2*v4[i+2]  + u6*v4[i+6]  + u10*v4[i+10] + u14*v4[i+14];
                    a3 += u3*v4[i+3]  + u7*v4[i+7]  + u11*v4[i+11] + u15*v4[i+15];
                }
                for (; i < K4; ++i) a0 += u4_slm[i] * v4[i];
                float4 acc = a0 + a1 + a2 + a3;
                float dot = acc.x() + acc.y() + acc.z() + acc.w();
                if constexpr (K & 3) {
                    for (int r = K4 * 4; r < K; ++r)
                        dot += u_slm[r] * vf[dst * K + r];
                }
                out[oi] = dot;
            }
        });
    });
}

void sddmm_tiled_wg(
    sycl::queue& q,
    const float* uf, const float* vf, float* out,
    const int32_t* src_off, const int32_t* scols, const int32_t* sidx,
    const int32_t* act_src, int N_act, int K)
{
    switch (K) {
    case 64:  sddmm_tiled_wg_k<64>(q, uf, vf, out, src_off, scols, sidx, act_src, N_act); break;
    case 128: sddmm_tiled_wg_k<128>(q, uf, vf, out, src_off, scols, sidx, act_src, N_act); break;
    case 256: sddmm_tiled_wg_k<256>(q, uf, vf, out, src_off, scols, sidx, act_src, N_act); break;
    default:  sddmm_tiled_wg_k<512>(q, uf, vf, out, src_off, scols, sidx, act_src, N_act); break;
    }
}

// ─── Helpers ──────────────────────────────────────────────────────────
void gen_coo(int N, int64_t E, std::vector<int32_t>& row, std::vector<int32_t>& col) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> d(0, N - 1);
    row.resize(E); col.resize(E);
    for (int64_t i = 0; i < E; ++i) { row[i] = d(rng); col[i] = d(rng); }
}

template <typename F>
double time_ms(sycl::queue& q, F&& f, int w, int it) {
    for (int i = 0; i < w; ++i) { f(); q.wait(); }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < it; ++i) { f(); q.wait(); }
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / it;
}

int main(int argc, char** argv) {
    int warmup = 5, iters = 20;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    }
    try {
        sycl::queue q{sycl::gpu_selector_v};
        auto dev = q.get_device();
        std::cout << "# Device: " << dev.get_info<sycl::info::device::name>() << "\n";
        std::cout << "# SLM: " << dev.get_info<sycl::info::device::local_mem_size>() << " B\n";
        std::cout << "# Max WG: " << dev.get_info<sycl::info::device::max_work_group_size>() << "\n\n";

        struct S { const char* n; int N; int64_t E; int K; };
        S shapes[] = {
            {"cora_like",     2708,     10556,   64},
            {"pubmed_like",   19717,    44338,   64},
            {"reddit_like",   20000,   200000,  128},
            {"products_like", 50000,   750000,  128},
            {"papers_like",  100000, 1000000,  256},
        };
        const int ns = sizeof(shapes) / sizeof(shapes[0]);
        std::cout << "{ \"benchmark\":\"SDDMM_tiled_wg_v2\",\"peak_fp32_gflops\":" << PEAK_FP32_GFLOPS
                  << ",\"results\":[\n";
        std::cout << std::fixed << std::setprecision(4);

        for (int si = 0; si < ns; ++si) {
            auto& sh = shapes[si];
            int N = sh.N, K = sh.K; int64_t E = sh.E;

            std::vector<int32_t> row, col;
            gen_coo(N, E, row, col);

            std::mt19937 rng(12345);
            std::uniform_real_distribution<float> d(-1, 1);
            std::vector<float> uf(N * K), vf(N * K);
            for (auto& v : uf) v = d(rng);
            for (auto& v : vf) v = d(rng);

            // CPU group-by
            auto t0 = std::chrono::high_resolution_clock::now();
            std::vector<int32_t> deg, off, sc, si_;
            group_by_src(row.data(), col.data(), N, E, deg, off, sc, si_);
            std::vector<int32_t> act;
            for (int i = 0; i < N; ++i) if (deg[i] > 0) act.push_back(i);
            int Na = (int)act.size();
            auto t1 = std::chrono::high_resolution_clock::now();
            double pre_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            int max_deg = 0;
            for (int i = 0; i < N; ++i) if (deg[i] > max_deg) max_deg = deg[i];
            double avg_deg = Na > 0 ? (double)E / Na : 0;

            // Device alloc
            int32_t *rd, *cd, *offd, *scd, *sid, *ad;
            float *ud, *vd, *od;
            rd  = sycl::malloc_device<int32_t>(E, q);
            cd  = sycl::malloc_device<int32_t>(E, q);
            offd= sycl::malloc_device<int32_t>(N + 1, q);
            scd = sycl::malloc_device<int32_t>(E, q);
            sid = sycl::malloc_device<int32_t>(E, q);
            ad  = sycl::malloc_device<int32_t>(Na, q);
            ud  = sycl::malloc_device<float>(N * K, q);
            vd  = sycl::malloc_device<float>(N * K, q);
            od  = sycl::malloc_device<float>(E, q);

            q.memcpy(rd, row.data(), E * 4);
            q.memcpy(cd, col.data(), E * 4);
            q.memcpy(offd, off.data(), (N+1) * 4);
            q.memcpy(scd, sc.data(), E * 4);
            q.memcpy(sid, si_.data(), E * 4);
            q.memcpy(ad, act.data(), Na * 4);
            q.memcpy(ud, uf.data(), N * K * 4);
            q.memcpy(vd, vf.data(), N * K * 4);
            q.wait();

            // Naive
            double naive_ms = time_ms(q, [&]() { sddmm_naive(q, ud, vd, od, rd, cd, E, K, 256); }, warmup, iters);
            double naive_gflops = (2.0 * E * K) / (naive_ms * 1e6);

            // Baseline float4+4xILP
            double bl_ms = time_ms(q, [&]() { sddmm_baseline(q, ud, vd, od, rd, cd, E, K, 256); }, warmup, iters);
            double bl_gflops = (2.0 * E * K) / (bl_ms * 1e6);

            // SG Tiled V1
            int sg_sz = 16;
            int max_wg = (int)dev.get_info<sycl::info::device::max_work_group_size>();
            size_t max_slm = dev.get_info<sycl::info::device::local_mem_size>();
            int sgs_per_wg = 1;
            {
                int slm_per_sg = K * (int)sizeof(float);
                if (slm_per_sg > 0) {
                    int max_sgs = (int)(max_slm / (size_t)(slm_per_sg * sg_sz));
                    if (max_sgs < 1) max_sgs = 1;
                    int max_sgs_by_wg = max_wg / sg_sz;
                    if (max_sgs_by_wg < 1) max_sgs_by_wg = 1;
                    sgs_per_wg = std::min(max_sgs, max_sgs_by_wg);
                }
            }

            double sg_ms = 99999.0;
            double sg_gflops = 0.0;
            try {
                sg_ms = time_ms(q, [&]() {
                    sddmm_tiled_sg(q, ud, vd, od, offd, scd, sid, ad, Na, K, sg_sz, sgs_per_wg);
                }, warmup, iters);
                sg_gflops = (2.0 * E * K) / (sg_ms * 1e6);
            } catch (...) {
                sg_ms = 99999.0;
                sg_gflops = 0.0;
            }

            // WG Tiled V2
            double wg_ms = time_ms(q, [&]() {
                sddmm_tiled_wg(q, ud, vd, od, offd, scd, sid, ad, Na, K);
            }, warmup, iters);
            double wg_gflops = (2.0 * E * K) / (wg_ms * 1e6);

            std::cout << "  {\"name\":\"" << sh.n << "\","
                      << "\"N\":" << N << ",\"E\":" << E << ",\"K\":" << K
                      << ",\"N_act\":" << Na << ",\"avg_deg\":" << avg_deg << ",\"max_deg\":" << max_deg
                      << ",\"wg_size\":" << WG_SIZE
                      << ",\"pre_ms\":" << pre_ms
                      << ",\"naive_ms\":" << naive_ms
                      << ",\"naive_gflops\":" << naive_gflops
                      << ",\"naive_pct\":" << (100.0 * naive_gflops / PEAK_FP32_GFLOPS)
                      << ",\"baseline_ms\":" << bl_ms
                      << ",\"baseline_gflops\":" << bl_gflops
                      << ",\"baseline_pct\":" << (100.0 * bl_gflops / PEAK_FP32_GFLOPS)
                      << ",\"sg_ms\":" << sg_ms
                      << ",\"sg_gflops\":" << sg_gflops
                      << ",\"sg_pct\":" << (100.0 * sg_gflops / PEAK_FP32_GFLOPS)
                      << ",\"sg_sgs_per_wg\":" << sgs_per_wg
                      << ",\"wg_v2_ms\":" << wg_ms
                      << ",\"wg_v2_gflops\":" << wg_gflops
                      << ",\"wg_v2_pct\":" << (100.0 * wg_gflops / PEAK_FP32_GFLOPS)
                      << ",\"speedup_vs_naive\":" << (naive_ms / wg_ms)
                      << ",\"speedup_vs_baseline\":" << (bl_ms / wg_ms)
                      << ",\"speedup_vs_sg\":" << (sg_ms / wg_ms)
                      << "}";
            if (si < ns - 1) std::cout << ",";
            std::cout << "\n";

            sycl::free(rd, q); sycl::free(cd, q); sycl::free(offd, q);
            sycl::free(scd, q); sycl::free(sid, q); sycl::free(ad, q);
            sycl::free(ud, q); sycl::free(vd, q); sycl::free(od, q);
        }
        std::cout << "]}\n";
        return 0;
    } catch (const sycl::exception& e) {
        std::cerr << "SYCL error: " << e.what() << "\n";
        return 1;
    }
}