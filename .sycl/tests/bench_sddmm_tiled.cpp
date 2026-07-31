// SDDMM Node-Level Tiled Kernel — Source-Node SLM Caching for Intel B70 (BMG-G31, Xe2)
//
// Algorithm: 1D source-node tiling with sub-group cooperative SLM caching.
//   - Edges grouped by source node (CPU histogram + prefix-sum)
//   - Each sub-group handles one source node
//   - Source node's U features loaded into SLM cooperatively
//   - All lanes in the sub-group process different edges of the same node
//   - U row from SLM (cached), V row from global (random) — AI roughly halves
//     compared to the baseline which loads both from global.
//
// Compared against the vectorized edge-parallel float4+4xILP baseline.
//
// Build: icpx -fsycl -O3 -o /tmp/bench_sddmm_tiled .sycl/tests/bench_sddmm_tiled.cpp
// Run:   /tmp/bench_sddmm_tiled --warmup 5 --iters 20

#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <iomanip>
#include <algorithm>

static constexpr double PEAK_FP32_GFLOPS = 22940.0;

// ─── CPU: Group edges by source node ─────────────────────────────────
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

// ─── Baseline: edge-parallel float4 + 4x ILP ─────────────────────────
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

// ─── Tiled: SG-level source-node SLM caching ──────────────────────────
// Each sub-group handles one active source node.
// SG loads U row into SLM, barrier, then all lanes grid-stride process edges.
// K is an explicit template parameter to enable compile-time local_accessor sizing.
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

void sddmm_tiled(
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
        std::cout << "{ \"benchmark\":\"SDDMM_tiled_sg\",\"peak_fp32_gflops\":" << PEAK_FP32_GFLOPS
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

            // Baseline
            double opt_ms = time_ms(q, [&]() { sddmm_baseline(q, ud, vd, od, rd, cd, E, K, 256); }, warmup, iters);
            double opt_gflops = (2.0 * E * K) / (opt_ms * 1e6);

            // Tiled SG: 16-lane SG, pack as many SGs as SLM allows
            int sg_sz = 16;
            int sgs_per_wg = std::min(dev.get_info<sycl::info::device::max_work_group_size>() / sg_sz,
                                        dev.get_info<sycl::info::device::local_mem_size>() / (K * sizeof(float) * sg_sz));
            if (sgs_per_wg < 1) sgs_per_wg = 1;

            double t_ms = time_ms(q, [&]() {
                sddmm_tiled(q, ud, vd, od, offd, scd, sid, ad, Na, K, sg_sz, sgs_per_wg);
            }, warmup, iters);
            double t_gflops = (2.0 * E * K) / (t_ms * 1e6);

            std::cout << "  {\"name\":\"" << sh.n << "\","
                      << "\"N\":" << N << ",\"E\":" << E << ",\"K\":" << K
                      << ",\"N_act\":" << Na << ",\"avg_deg\":" << avg_deg << ",\"max_deg\":" << max_deg
                      << ",\"sg_sz\":" << sg_sz << ",\"sgs_per_wg\":" << sgs_per_wg
                      << ",\"wg_sz\":" << (sg_sz * sgs_per_wg)
                      << ",\"pre_ms\":" << pre_ms
                      << ",\"baseline_ms\":" << opt_ms
                      << ",\"baseline_pct\":" << (100.0 * opt_gflops / PEAK_FP32_GFLOPS)
                      << ",\"tiled_ms\":" << t_ms
                      << ",\"tiled_pct\":" << (100.0 * t_gflops / PEAK_FP32_GFLOPS)
                      << ",\"speedup\":" << (opt_ms / t_ms)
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