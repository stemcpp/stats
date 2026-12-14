// stemcpp/stats/src/resample_lhs_mv.cpp
// Pure zero-STL Random Sampling, Resampling, CV Partition, LHS & Multivariate Batch Kernels.

#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "keel/random.h"
#include "stem/specfun.h"

using namespace keel;

namespace stem::stats {

namespace {

[[nodiscard]] inline bool mul_overflows(usize a, usize b) noexcept {
    return a != 0u && b > Limits<usize>::kMax / a;
}

[[nodiscard]] inline u64 gcd_u64(u64 a, u64 b) noexcept {
    while (b != 0ULL) {
        const u64 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Tiny URBG adapter wrapping RngStreams so keel::random algorithms work seamlessly.
struct RngUrbg {
    RngStreams streams;

    [[nodiscard]] u32 next_u32() const noexcept {
        if (streams.next_u32) {
            return streams.next_u32();
        }
        if (streams.next_uniform) {
            const f64 u = clamp(streams.next_uniform(), 0.0, 1.0 - 1e-16);
            return as<u32>(keel::floor(u * 4294967296.0));
        }
        return 0u;
    }

    [[nodiscard]] f64 next_f64() const noexcept {
        if (streams.next_uniform) {
            return streams.next_uniform();
        }
        const u64 hi = as<u64>(next_u32());
        const u64 lo = as<u64>(next_u32());
        return as<f64>(((hi << 32) | lo) >> 11) * (1.0 / 9007199254740992.0);
    }
};

[[nodiscard]] inline f64 draw_uniform(RngStreams rng) noexcept {
    if (rng.next_uniform) {
        return rng.next_uniform();
    }
    RngUrbg urbg{rng};
    return random::uniform_f64(urbg);
}

[[nodiscard]] inline f64 draw_uniform_open(RngStreams rng) noexcept {
    if (rng.next_uniform) {
        for (i32 attempt = 0; attempt < 64; ++attempt) {
            const f64 u = rng.next_uniform();
            if (u > 0.0 && u < 1.0) {
                return u;
            }
        }
        return 0.5;
    }
    RngUrbg urbg{rng};
    return random::uniform_f64_open(urbg);
}

[[nodiscard]] inline f64 draw_normal(RngStreams rng) noexcept {
    if (rng.next_normal) {
        return rng.next_normal();
    }
    RngUrbg urbg{rng};
    return random::normal_f64(urbg);
}

[[nodiscard]] inline bool validate_mu_shape(MatRef<f64> mu, usize cases, usize d) noexcept {
    if (mu.empty()) {
        return true;
    }
    const usize mr = mu.rows();
    const usize mc = mu.cols();
    if (mr == 1u && mc == 1u) {
        return true;
    }
    if (mr == cases && mc == d) {
        return true;
    }
    if ((mr == 1u && mc == d) || (mr == d && mc == 1u)) {
        return true;
    }
    return false;
}

[[nodiscard]] inline f64 mu_at(MatRef<f64> mu, usize r, usize j, usize d) noexcept {
    if (mu.empty()) {
        return 0.0;
    }
    const usize mr = mu.rows();
    const usize mc = mu.cols();
    if (mr == 1u && mc == 1u) {
        return mu(0u, 0u);
    }
    if (mr == 1u && mc == d) {
        return mu(0u, j);
    }
    if (mr == d && mc == 1u) {
        return mu(j, 0u);
    }
    return mu(r, j);
}

[[nodiscard]] inline f64 norm_phi(f64 x) noexcept {
    if (is_nan(x)) {
        return keel::kNaN;
    }
    if (is_inf(x)) {
        return (x > 0.0) ? 1.0 : 0.0;
    }
    return norm_cdf(x, 0.0, 1.0);
}

[[nodiscard]] inline f64 student_t_cdf_ext(f64 x, f64 df) noexcept {
    if (is_nan(x)) {
        return keel::kNaN;
    }
    if (is_inf(x)) {
        return (x > 0.0) ? 1.0 : 0.0;
    }
    return t_cdf(x, df);
}

[[nodiscard]] bool build_copula_corr(ArrayRef<f64> param, usize d, Array<f64>& out_r) {
    if (d < 2u || mul_overflows(d, d)) {
        return false;
    }
    if (d == 2u && param.size() == 1u) {
        const f64 rho = param[0u];
        if (!is_finite(rho) || rho <= -1.0 || rho >= 1.0) {
            return false;
        }
        out_r.assign(4u, 1.0);
        out_r[1u] = rho;
        out_r[2u] = rho;
        return true;
    }
    if (param.size() != d * d) {
        return false;
    }
    out_r.assign(d * d, 0.0);
    for (usize i = 0u; i < d; ++i) {
        const f64 diag = param[i + i * d];
        if (!is_finite(diag) || keel::abs(diag - 1.0) > 1e-9) {
            return false;
        }
        for (usize j = 0u; j < d; ++j) {
            const f64 vij = param[i + j * d];
            const f64 vji = param[j + i * d];
            if (!is_finite(vij) || !is_finite(vji) || keel::abs(vij - vji) > 1e-9) {
                return false;
            }
            out_r[i + j * d] = vij;
        }
    }
    return true;
}

[[nodiscard]] f64 sorted_quantile_linear(ArrayRef<f64> sorted, f64 q) noexcept {
    const usize n = sorted.size();
    if (n == 0u) {
        return keel::kNaN;
    }
    if (n == 1u) {
        return sorted[0u];
    }
    const f64 qc = clamp(q, 0.0, 1.0);
    const f64 pos = qc * as<f64>(n - 1u);
    const usize lo = as<usize>(keel::floor(pos));
    const usize hi = min(lo + 1u, n - 1u);
    const f64 frac = pos - as<f64>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

void build_one_lhs(f64* od, usize n, usize p, bool smooth, RngStreams rng, RngUrbg& urbg,
                   usize* perm) noexcept {
    const f64 inv_n = 1.0 / as<f64>(n);
    for (usize j = 0u; j < p; ++j) {
        for (usize i = 0u; i < n; ++i) {
            perm[i] = i + 1u;
        }
        for (usize i = n - 1u; i > 0u; --i) {
            const usize k = random::uniform_usize(urbg, 0u, i);
            keel::swap(perm[i], perm[k]);
        }
        if (smooth) {
            for (usize i = 0u; i < n; ++i) {
                od[j * n + i] = (as<f64>(perm[i]) - draw_uniform(rng)) * inv_n;
            }
        } else {
            for (usize i = 0u; i < n; ++i) {
                od[j * n + i] = (as<f64>(perm[i]) - 0.5) * inv_n;
            }
        }
    }
}

[[nodiscard]] f64 min_pairwise_dist_sq(const f64* x, usize n, usize p) noexcept {
    if (n < 2u) {
        return 0.0;
    }
    f64 best = keel::kInf;
    for (usize i = 0u; i < n; ++i) {
        for (usize k = i + 1u; k < n; ++k) {
            f64 s = 0.0;
            for (usize j = 0u; j < p; ++j) {
                const f64 d = x[j * n + i] - x[j * n + k];
                s += d * d;
            }
            if (s < best) {
                best = s;
            }
        }
    }
    return best;
}

[[nodiscard]] f64 max_abs_col_correlation(const f64* x, usize n, usize p, Allocator* alloc) {
    if (p < 2u || n < 2u) {
        return 0.0;
    }
    Array<f64> mu(p, 0.0, alloc);
    Array<f64> sd(p, 0.0, alloc);
    for (usize j = 0u; j < p; ++j) {
        f64 s = 0.0;
        for (usize i = 0u; i < n; ++i) {
            s += x[j * n + i];
        }
        mu[j] = s / as<f64>(n);
    }
    for (usize j = 0u; j < p; ++j) {
        f64 v = 0.0;
        for (usize i = 0u; i < n; ++i) {
            const f64 d = x[j * n + i] - mu[j];
            v += d * d;
        }
        sd[j] = keel::sqrt(v / as<f64>(n - 1u));
        if (sd[j] < 1e-300) {
            sd[j] = 1e-300;
        }
    }
    f64 best = 0.0;
    for (usize a = 0u; a < p; ++a) {
        for (usize b = a + 1u; b < p; ++b) {
            f64 s = 0.0;
            for (usize i = 0u; i < n; ++i) {
                s += (x[a * n + i] - mu[a]) * (x[b * n + i] - mu[b]);
            }
            const f64 r = s / (as<f64>(n - 1u) * sd[a] * sd[b]);
            const f64 abr = keel::abs(r);
            if (abr > best) {
                best = abr;
            }
        }
    }
    return best;
}

} // namespace

// ============================================================================
// Scalar Random Samplers
// ============================================================================

f64 rand_gamma_unit(RngStreams rng, f64 a) noexcept {
    if (!(a > 0.0)) {
        return (a == 0.0) ? 0.0 : keel::kNaN;
    }
    if (is_inf(a)) {
        return keel::kInf;
    }
    const f64 d = (a < 1.0 ? (a + 1.0) : a) - 1.0 / 3.0;
    const f64 c = 1.0 / keel::sqrt(9.0 * d);
    f64 u = draw_uniform_open(rng);
    const f64 u_boost = (a < 1.0) ? draw_uniform_open(rng) : 1.0;
    f64 v = 0.0;
    for (;;) {
        const f64 z = draw_normal(rng);
        v = 1.0 + c * z;
        if (v > 0.0) {
            v = v * v * v;
            const f64 z2 = z * z;
            if (u < 1.0 - 0.0331 * z2 * z2 ||
                keel::log(u) < 0.5 * z2 + d * (1.0 - v + keel::log(v))) {
                break;
            }
        }
        u = draw_uniform_open(rng);
    }
    return (a < 1.0) ? (d * v * keel::pow(u_boost, 1.0 / a)) : (d * v);
}

f64 rand_poisson(RngStreams rng, f64 lambda) noexcept {
    if (!(lambda > 0.0)) {
        return (lambda == 0.0) ? 0.0 : keel::kNaN;
    }
    if (!is_finite(lambda)) {
        return keel::kNaN;
    }
    f64 k = 0.0;
    while (lambda >= 15.0) {
        const f64 m = keel::floor(7.0 * lambda / 8.0);
        const f64 x = rand_gamma_unit(rng, m);
        if (x <= lambda) {
            k += m;
            lambda -= x;
        } else {
            if (m > 1.0) {
                k += rand_binomial(rng, m - 1.0, lambda / x);
            }
            return k;
        }
    }
    f64 t = -keel::log(draw_uniform_open(rng));
    while (t <= lambda) {
        k += 1.0;
        t -= keel::log(draw_uniform_open(rng));
    }
    return k;
}

f64 rand_binomial(RngStreams rng, f64 n, f64 p) noexcept {
    if (!(n >= 0.0) || !is_finite(n) || keel::floor(n) != n || !(p >= 0.0 && p <= 1.0)) {
        return keel::kNaN;
    }
    if (n == 0.0 || p == 0.0) {
        return 0.0;
    }
    if (p == 1.0) {
        return n;
    }
    if (n >= 18446744073709551615.0) {
        const f64 mean_v = n * p;
        const f64 sd_v = keel::sqrt(mean_v * (1.0 - p));
        return clamp(keel::round(mean_v + sd_v * draw_normal(rng)), 0.0, n);
    }
    RngUrbg urbg{rng};
    return as<f64>(random::binomial_u64(urbg, as<u64>(n), p));
}

f64 rand_negbin(RngStreams rng, f64 r, f64 p) noexcept {
    if (!(r > 0.0) || !is_finite(r) || !(p > 0.0 && p <= 1.0)) {
        return keel::kNaN;
    }
    if (p == 1.0) {
        return 0.0;
    }
    const f64 lam = ((1.0 - p) / p) * rand_gamma_unit(rng, r);
    if (!(lam > 0.0)) {
        return 0.0;
    }
    if (!is_finite(lam)) {
        return nbin_inv(draw_uniform(rng), r, p);
    }
    return rand_poisson(rng, lam);
}

f64 rand_hypergeom(RngStreams rng, f64 m, f64 k, f64 n) noexcept {
    if (!(m >= 0.0) || !(k >= 0.0) || !(n >= 0.0) || !is_finite(m) || !is_finite(k) ||
        !is_finite(n) || keel::floor(m) != m || keel::floor(k) != k || keel::floor(n) != n ||
        k > m || n > m) {
        return keel::kNaN;
    }
    return hyge_inv(draw_uniform(rng), m, k, n);
}

f64 rand_ncx2(RngStreams rng, f64 df, f64 delta) noexcept {
    if (!(df > 0.0) || !is_finite(df) || !(delta >= 0.0) || !is_finite(delta)) {
        return keel::kNaN;
    }
    const f64 j = (delta == 0.0) ? 0.0 : rand_poisson(rng, 0.5 * delta);
    return 2.0 * rand_gamma_unit(rng, 0.5 * df + j);
}

f64 rand_nct(RngStreams rng, f64 nu, f64 delta) noexcept {
    if (!(nu > 0.0) || !is_finite(delta)) {
        return keel::kNaN;
    }
    const f64 z = draw_normal(rng);
    if (is_inf(nu)) {
        return z + delta;
    }
    f64 x = 2.0 * rand_gamma_unit(rng, 0.5 * nu);
    if (!(x > 0.0)) {
        x = Limits<f64>::kMinPositive;
    }
    return (z + delta) / keel::sqrt(x / nu);
}

f64 rand_ncf(RngStreams rng, f64 nu1, f64 nu2, f64 delta) noexcept {
    if (!(nu1 > 0.0) || !is_finite(nu1) || !(nu2 > 0.0) || !is_finite(nu2) || !(delta >= 0.0) ||
        !is_finite(delta)) {
        return keel::kNaN;
    }
    const f64 x1 = rand_ncx2(rng, nu1, delta);
    f64 x2 = 2.0 * rand_gamma_unit(rng, 0.5 * nu2);
    if (!(x2 > 0.0)) {
        x2 = Limits<f64>::kMinPositive;
    }
    return (x1 / nu1) / (x2 / nu2);
}

// ============================================================================
// Matrix Symmetry, PSD Factorization & Multivariate Random Samplers
// ============================================================================

bool is_symmetric_matrix(MatRef<f64> m) noexcept {
    if (m.rows() != m.cols()) {
        return false;
    }
    const usize d = m.rows();
    for (usize j = 0u; j < d; ++j) {
        if (is_nan(m(j, j))) {
            return false;
        }
        for (usize i = j + 1u; i < d; ++i) {
            if (m(i, j) != m(j, i)) {
                return false;
            }
        }
    }
    return true;
}

Error psd_chol_factor(MatRef<f64> sigma, Array<f64>& out_l_cm, usize& out_rank, Allocator* alloc) {
    if (sigma.rows() != sigma.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize d = sigma.rows();
    if (d == 0u) {
        out_l_cm.clear();
        out_rank = 0u;
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    Result<CholCovResult> cc_res = cholcov(sigma, scratch.allocator());
    if (cc_res.is_err()) {
        return cc_res.error();
    }
    const CholCovResult& cc = *cc_res;
    if (cc.non_pd_count > 0u) {
        return Error{ErrorCode::Singular};
    }
    const usize r = cc.rows;
    out_rank = r;
    out_l_cm.assign(d * r, 0.0);
    for (usize col = 0u; col < r; ++col) {
        for (usize i = 0u; i < d; ++i) {
            out_l_cm[i + col * d] = cc.t[col + i * r];
        }
    }
    return Error::ok();
}

Error mvnrnd_sample(MatRef<f64> mu, MatRef<f64> t_or_sigma, bool is_factor, usize cases,
                    RngStreams rng, MutMatRef<f64> out_r, Array<f64>* out_t, usize* out_rank,
                    Allocator* alloc) {
    usize d = t_or_sigma.cols();
    if (d == 0u && !mu.empty()) {
        d = (mu.rows() == 1u) ? mu.cols() : (mu.cols() == 1u ? mu.rows() : mu.cols());
    }
    if (d == 0u) {
        if (!out_r.empty()) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (out_t) {
            out_t->clear();
        }
        if (out_rank) {
            *out_rank = 0u;
        }
        return Error::ok();
    }
    if (!is_factor && !t_or_sigma.empty() && t_or_sigma.rows() != d) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!is_factor && t_or_sigma.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (cases > 0u && !validate_mu_shape(mu, cases, d)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (cases == 0u) {
        if (!out_r.empty()) {
            return Error{ErrorCode::InvalidArgument};
        }
    } else {
        if (out_r.rows() != cases || out_r.cols() != d) {
            return Error{ErrorCode::InvalidArgument};
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    usize rank = 0u;
    Array<f64> t_buf(sa);
    const f64* t_ptr = nullptr;

    if (is_factor) {
        rank = t_or_sigma.rows();
        t_ptr = t_or_sigma.data();
        if (out_t) {
            out_t->assign(rank * d, 0.0);
            for (usize j = 0u; j < d; ++j) {
                for (usize i = 0u; i < rank; ++i) {
                    (*out_t)[i + j * rank] = t_or_sigma(i, j);
                }
            }
        }
    } else {
        if (!is_symmetric_matrix(t_or_sigma)) {
            return Error{ErrorCode::Singular};
        }
        Result<CholCovResult> cc_res = cholcov(t_or_sigma, sa);
        if (cc_res.is_err()) {
            return cc_res.error();
        }
        const CholCovResult& cc = *cc_res;
        if (cc.non_pd_count > 0u) {
            return Error{ErrorCode::Singular};
        }
        rank = cc.rows;
        t_buf = Array<f64>::from(cc.t.as_ref(), sa);
        t_ptr = t_buf.data();
        if (out_t) {
            out_t->assign(t_buf.as_ref());
        }
    }
    if (out_rank) {
        *out_rank = rank;
    }

    if (cases == 0u) {
        return Error::ok();
    }

    if (rank > 0u) {
        Array<f64> z(cases * rank, 0.0, sa);
        for (usize k = 0u; k < rank; ++k) {
            for (usize r = 0u; r < cases; ++r) {
                z[r + k * cases] = draw_normal(rng);
            }
        }
        linalg::blas::gemm(linalg::MatrixTranspose::NoTrans, linalg::MatrixTranspose::NoTrans,
                           cases, d, rank, 1.0, z.data(), cases, t_ptr, rank, 0.0, out_r.data(),
                           cases);
    } else {
        for (usize j = 0u; j < d; ++j) {
            for (usize r = 0u; r < cases; ++r) {
                out_r(r, j) = 0.0;
            }
        }
    }

    for (usize j = 0u; j < d; ++j) {
        const bool zero_var = !is_factor && (t_or_sigma(j, j) == 0.0);
        for (usize r = 0u; r < cases; ++r) {
            const f64 mij = mu_at(mu, r, j, d);
            out_r(r, j) = zero_var ? mij : (out_r(r, j) + mij);
        }
    }
    return Error::ok();
}

Error mvtrnd_sample(MatRef<f64> corr, f64 df, usize cases, RngStreams rng, MutMatRef<f64> out_r,
                    Allocator* alloc) {
    if (!(df > 0.0) || is_nan(df) || corr.rows() != corr.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize d = corr.rows();
    if (d == 0u || cases == 0u) {
        return out_r.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if (out_r.rows() != cases || out_r.cols() != d) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> cm(d * d, 0.0, sa);
    Array<f64> sq(d, 0.0, sa);
    bool unit_diag = true;
    for (usize i = 0u; i < d; ++i) {
        const f64 diag = corr(i, i);
        if (!(diag >= 0.0) || !is_finite(diag)) {
            return Error{ErrorCode::Singular};
        }
        sq[i] = keel::sqrt(diag);
        if (diag != 1.0) {
            unit_diag = false;
        }
    }
    for (usize j = 0u; j < d; ++j) {
        for (usize i = 0u; i < d; ++i) {
            const f64 v = corr(i, j);
            if (!is_finite(v)) {
                return Error{ErrorCode::Singular};
            }
            if (!unit_diag) {
                const f64 denom = sq[i] * sq[j];
                if (denom == 0.0) {
                    if (v != 0.0) {
                        return Error{ErrorCode::Singular};
                    }
                    cm[i + j * d] = 0.0;
                } else {
                    cm[i + j * d] = v / denom;
                }
            } else {
                cm[i + j * d] = v;
            }
        }
    }
    const MatRef<f64> cm_ref(cm.as_ref(), d, d);
    if (!is_symmetric_matrix(cm_ref)) {
        return Error{ErrorCode::Singular};
    }
    Result<CholCovResult> cc_res = cholcov(cm_ref, sa);
    if (cc_res.is_err()) {
        return cc_res.error();
    }
    const CholCovResult& cc = *cc_res;
    if (cc.non_pd_count > 0u) {
        return Error{ErrorCode::Singular};
    }
    const usize rank = cc.rows;

    if (rank > 0u) {
        Array<f64> z(cases * rank, 0.0, sa);
        for (usize k = 0u; k < rank; ++k) {
            for (usize r = 0u; r < cases; ++r) {
                z[r + k * cases] = draw_normal(rng);
            }
        }
        linalg::blas::gemm(linalg::MatrixTranspose::NoTrans, linalg::MatrixTranspose::NoTrans,
                           cases, d, rank, 1.0, z.data(), cases, cc.t.data(), rank, 0.0,
                           out_r.data(), cases);
    } else {
        for (usize j = 0u; j < d; ++j) {
            for (usize r = 0u; r < cases; ++r) {
                out_r(r, j) = 0.0;
            }
        }
    }

    for (usize r = 0u; r < cases; ++r) {
        f64 scale = 1.0;
        if (!is_inf(df)) {
            f64 chi2_draw = 2.0 * rand_gamma_unit(rng, 0.5 * df);
            if (!(chi2_draw > 0.0)) {
                chi2_draw = Limits<f64>::kMinPositive;
            }
            scale = keel::sqrt(df / chi2_draw);
        }
        for (usize j = 0u; j < d; ++j) {
            out_r(r, j) *= scale;
        }
    }
    return Error::ok();
}

Error mnrnd_sample(MatRef<f64> p_mat, usize n_trials, usize cases, RngStreams rng,
                   MutMatRef<f64> out_r, Allocator* alloc) {
    keel::unused(alloc);
    if (p_mat.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize k = p_mat.cols();
    const usize mm = p_mat.rows();
    if (cases == 0u) {
        return out_r.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if ((mm != 1u && mm != cases) || out_r.rows() != cases || out_r.cols() != k) {
        return Error{ErrorCode::InvalidArgument};
    }

    RngUrbg urbg{rng};
    for (usize r = 0u; r < cases; ++r) {
        const usize pr = (mm == 1u) ? 0u : r;
        f64 sum_p = 0.0;
        bool any_nan = false;
        usize last_pos = 0u;
        for (usize j = 0u; j < k; ++j) {
            const f64 v = p_mat(pr, j);
            if (is_nan(v)) {
                any_nan = true;
                continue;
            }
            if (v < 0.0 || !is_finite(v)) {
                return Error{ErrorCode::InvalidArgument};
            }
            if (v > 0.0) {
                sum_p += v;
                last_pos = j;
            }
        }
        if (any_nan || !is_finite(sum_p) || keel::abs(sum_p - 1.0) > as<f64>(k) * 1e-12) {
            for (usize j = 0u; j < k; ++j) {
                out_r(r, j) = keel::kNaN;
            }
            continue;
        }
        if (n_trials == 0u) {
            for (usize j = 0u; j < k; ++j) {
                out_r(r, j) = 0.0;
            }
            continue;
        }

        u64 rem_n = as<u64>(n_trials);
        f64 rem_p = sum_p;
        for (usize j = 0u; j < last_pos; ++j) {
            const f64 pj = p_mat(pr, j);
            if (pj <= 0.0 || rem_n == 0ULL || !(rem_p > 0.0)) {
                out_r(r, j) = 0.0;
                continue;
            }
            const f64 cond_p = clamp(pj / rem_p, 0.0, 1.0);
            const u64 draw = random::binomial_u64(urbg, rem_n, cond_p);
            out_r(r, j) = as<f64>(draw);
            rem_n -= draw;
            rem_p -= pj;
        }
        out_r(r, last_pos) = as<f64>(rem_n);
        for (usize j = last_pos + 1u; j < k; ++j) {
            out_r(r, j) = 0.0;
        }
    }
    return Error::ok();
}

Error wishrnd_sample(MatRef<f64> factor_or_sigma, bool is_factor, f64 df, bool inverse_wishart,
                     RngStreams rng, MutMatRef<f64> out_w, Allocator* alloc) {
    if (factor_or_sigma.rows() != factor_or_sigma.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize d = factor_or_sigma.rows();
    if (d == 0u) {
        return out_w.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if (out_w.rows() != d || out_w.cols() != d) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!(df > as<f64>(d) - 1.0) || !is_finite(df)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    // Build d x d lower-triangular column-major L such that L * L' == Sigma (or inv(Tau)).
    Array<f64> l_mat(d * d, 0.0, sa);
    if (is_factor) {
        if (inverse_wishart) {
            for (usize c = 0u; c < d; ++c) {
                for (usize r = c; r < d; ++r) {
                    const f64 v = factor_or_sigma(r, c);
                    if (!is_finite(v)) {
                        return Error{ErrorCode::InvalidArgument};
                    }
                    l_mat[r + c * d] = v;
                }
            }
        } else {
            for (usize c = 0u; c < d; ++c) {
                for (usize r = c; r < d; ++r) {
                    const f64 v = factor_or_sigma(c, r);
                    if (!is_finite(v)) {
                        return Error{ErrorCode::InvalidArgument};
                    }
                    l_mat[r + c * d] = v;
                }
            }
        }
    } else {
        if (!is_symmetric_matrix(factor_or_sigma)) {
            return Error{ErrorCode::Singular};
        }
        Array<f64> work(d * d, 0.0, sa);
        for (usize j = 0u; j < d; ++j) {
            for (usize i = 0u; i < d; ++i) {
                const f64 v = factor_or_sigma(i, j);
                if (!is_finite(v)) {
                    return Error{ErrorCode::Singular};
                }
                work[i + j * d] = v;
            }
        }
        if (linalg::lapack::cholesky_factor(linalg::MatrixUplo::Lower, d, work.data(), d) != 0u) {
            return Error{ErrorCode::Singular};
        }
        if (inverse_wishart) {
            if (!linalg::lapack::cholesky_inv(linalg::MatrixUplo::Lower, d, work.data(), d)) {
                return Error{ErrorCode::Singular};
            }
            for (usize c = 0u; c < d; ++c) {
                for (usize r = 0u; r < c; ++r) {
                    work[r + c * d] = work[c + r * d];
                }
            }
            if (linalg::lapack::cholesky_factor(linalg::MatrixUplo::Lower, d, work.data(), d) !=
                0u) {
                return Error{ErrorCode::Singular};
            }
        }
        for (usize c = 0u; c < d; ++c) {
            for (usize r = c; r < d; ++r) {
                l_mat[r + c * d] = work[r + c * d];
            }
        }
    }

    Array<f64> y_mat(d * d, 0.0, sa);
    if (df <= 81.0 + as<f64>(d) && df == keel::floor(df)) {
        const usize m = as<usize>(df);
        Array<f64> x_mat(m * d, 0.0, sa);
        for (usize c = 0u; c < d; ++c) {
            for (usize r = 0u; r < m; ++r) {
                x_mat[r + c * m] = draw_normal(rng);
            }
        }
        Array<f64> xd(m * d, 0.0, sa);
        linalg::blas::gemm(linalg::MatrixTranspose::NoTrans, linalg::MatrixTranspose::Trans, m, d,
                           d, 1.0, x_mat.data(), m, l_mat.data(), d, 0.0, xd.data(), m);
        linalg::blas::gemm(linalg::MatrixTranspose::Trans, linalg::MatrixTranspose::NoTrans, d, d,
                           m, 1.0, xd.data(), m, xd.data(), m, 0.0, y_mat.data(), d);
    } else {
        Array<f64> b_mat(d * d, 0.0, sa);
        for (usize i = 0u; i < d; ++i) {
            const f64 dfi = df - as<f64>(i);
            const f64 chi2_draw = 2.0 * rand_gamma_unit(rng, 0.5 * dfi);
            b_mat[i + i * d] = keel::sqrt(max(0.0, chi2_draw));
            for (usize j = 0u; j < i; ++j) {
                b_mat[i + j * d] = draw_normal(rng);
            }
        }
        Array<f64> m_mat(d * d, 0.0, sa);
        linalg::blas::gemm(linalg::MatrixTranspose::NoTrans, linalg::MatrixTranspose::NoTrans, d, d,
                           d, 1.0, l_mat.data(), d, b_mat.data(), d, 0.0, m_mat.data(), d);
        linalg::blas::gemm(linalg::MatrixTranspose::NoTrans, linalg::MatrixTranspose::Trans, d, d,
                           d, 1.0, m_mat.data(), d, m_mat.data(), d, 0.0, y_mat.data(), d);
    }

    if (inverse_wishart) {
        if (linalg::lapack::cholesky_factor(linalg::MatrixUplo::Lower, d, y_mat.data(), d) != 0u ||
            !linalg::lapack::cholesky_inv(linalg::MatrixUplo::Lower, d, y_mat.data(), d)) {
            return Error{ErrorCode::Singular};
        }
        for (usize c = 0u; c < d; ++c) {
            for (usize r = 0u; r < c; ++r) {
                y_mat[r + c * d] = y_mat[c + r * d];
            }
        }
    }

    for (usize c = 0u; c < d; ++c) {
        for (usize r = 0u; r < d; ++r) {
            out_w(r, c) = y_mat[r + c * d];
        }
    }
    return Error::ok();
}

// ============================================================================
// Multivariate CDF & PDF Batch Kernels
// ============================================================================

Error mvncdf_batch(MatRef<f64> lower, MatRef<f64> upper, MatRef<f64> mu, MatRef<f64> sigma,
                   usize max_evals, f64 tol, MutArrayRef<f64> out_y, MutArrayRef<f64> out_err,
                   Allocator* alloc) {
    if (!(tol >= 0.0) || is_nan(tol)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (upper.empty()) {
        if (!lower.empty() || !out_y.empty() || !out_err.empty()) {
            return Error{ErrorCode::InvalidArgument};
        }
        return Error::ok();
    }
    const usize n = upper.rows();
    const usize d = upper.cols();
    if (out_y.size() < n || (!out_err.empty() && out_err.size() < n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool has_box = !lower.empty();
    if (has_box) {
        if (lower.rows() != n || lower.cols() != d) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize j = 0u; j < d; ++j) {
            for (usize r = 0u; r < n; ++r) {
                const f64 lv = lower(r, j);
                const f64 uv = upper(r, j);
                if (lv > uv) {
                    return Error{ErrorCode::InvalidArgument};
                }
            }
        }
    }
    if (!validate_mu_shape(mu, n, d)) {
        return Error{ErrorCode::InvalidArgument};
    }

    const usize max_evals_eff = (max_evals == 0u) ? usize{10000} : max_evals;
    const f64 tol_eff = (tol == 0.0) ? 1e-5 : tol;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    bool is_diag = false;
    Array<f64> sd(d, 1.0, sa);
    Array<f64> l_corr(sa);

    if (sigma.empty()) {
        is_diag = true;
    } else if (sigma.rows() == 1u && sigma.cols() == d && d > 1u) {
        is_diag = true;
        for (usize j = 0u; j < d; ++j) {
            const f64 v = sigma(0u, j);
            if (!(v > 0.0) || !is_finite(v)) {
                return Error{ErrorCode::InvalidArgument};
            }
            sd[j] = keel::sqrt(v);
        }
    } else {
        if (sigma.rows() != d || sigma.cols() != d) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (!is_symmetric_matrix(sigma)) {
            return Error{ErrorCode::Singular};
        }
        Result<CholCovResult> cc_res = cholcov(sigma, sa);
        if (cc_res.is_err()) {
            return cc_res.error();
        }
        if (cc_res->non_pd_count > 0u) {
            return Error{ErrorCode::Singular};
        }
        for (usize j = 0u; j < d; ++j) {
            const f64 v = sigma(j, j);
            if (!(v > 0.0) || !is_finite(v)) {
                return Error{ErrorCode::Singular};
            }
            sd[j] = keel::sqrt(v);
        }
        l_corr.assign(d * d, 0.0);
        for (usize j = 0u; j < d; ++j) {
            for (usize i = 0u; i < d; ++i) {
                l_corr[i + j * d] = sigma(i, j) / (sd[i] * sd[j]);
            }
        }
        if (linalg::lapack::cholesky_factor(linalg::MatrixUplo::Lower, d, l_corr.data(), d) != 0u) {
            return Error{ErrorCode::Singular};
        }
        for (usize c = 0u; c < d; ++c) {
            for (usize r = 0u; r < c; ++r) {
                l_corr[r + c * d] = 0.0;
            }
        }
    }

    if (is_diag || d == 1u) {
        for (usize r = 0u; r < n; ++r) {
            f64 p = 1.0;
            for (usize j = 0u; j < d; ++j) {
                const f64 m = mu_at(mu, r, j, d);
                const f64 u = (upper(r, j) - m) / sd[j];
                const f64 pu = norm_phi(u);
                if (has_box) {
                    const f64 l = (lower(r, j) - m) / sd[j];
                    const f64 pl = norm_phi(l);
                    const f64 diff = pu - pl;
                    p *= is_nan(diff) ? keel::kNaN : max(0.0, diff);
                } else {
                    p *= pu;
                }
            }
            out_y[r] = p;
            if (!out_err.empty()) {
                out_err[r] = 0.0;
            }
        }
        return Error::ok();
    }

    if (d == 2u) {
        const f64 rho = l_corr[1u];
        for (usize r = 0u; r < n; ++r) {
            const f64 m0 = mu_at(mu, r, 0u, d);
            const f64 m1 = mu_at(mu, r, 1u, d);
            const f64 hu = (upper(r, 0u) - m0) / sd[0u];
            const f64 ku = (upper(r, 1u) - m1) / sd[1u];
            if (!has_box) {
                out_y[r] = bivnorm_cdf(hu, ku, rho);
            } else {
                const f64 hl = (lower(r, 0u) - m0) / sd[0u];
                const f64 kl = (lower(r, 1u) - m1) / sd[1u];
                const f64 p = bivnorm_cdf(hu, ku, rho) - bivnorm_cdf(hl, ku, rho) -
                              bivnorm_cdf(hu, kl, rho) + bivnorm_cdf(hl, kl, rho);
                out_y[r] = is_nan(p) ? keel::kNaN : max(0.0, p);
            }
            if (!out_err.empty()) {
                out_err[r] = 0.0;
            }
        }
        return Error::ok();
    }

    const MatRef<f64> l_mat(l_corr.as_ref(), d, d);
    Array<f64> ql(d, -keel::kInf, sa);
    Array<f64> qu(d, 0.0, sa);
    for (usize r = 0u; r < n; ++r) {
        bool any_nan = false;
        for (usize j = 0u; j < d; ++j) {
            const f64 m = mu_at(mu, r, j, d);
            qu[j] = (upper(r, j) - m) / sd[j];
            ql[j] = has_box ? ((lower(r, j) - m) / sd[j]) : -keel::kInf;
            if (is_nan(qu[j]) || is_nan(ql[j])) {
                any_nan = true;
            }
        }
        if (any_nan) {
            out_y[r] = keel::kNaN;
        } else {
            const Result<f64> res =
                genz_sov_mvncdf(l_mat, ql.as_ref(), qu.as_ref(), max_evals_eff, tol_eff, sa);
            out_y[r] = res.is_ok() ? *res : keel::kNaN;
        }
        if (!out_err.empty()) {
            out_err[r] = tol_eff;
        }
    }
    return Error::ok();
}

Error mvtcdf_batch(MatRef<f64> lower, MatRef<f64> upper, MatRef<f64> corr, f64 df, usize max_evals,
                   f64 tol, MutArrayRef<f64> out_y, MutArrayRef<f64> out_err, Allocator* alloc) {
    if (!(df > 0.0) || is_nan(df) || !(tol >= 0.0) || is_nan(tol)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (corr.rows() != corr.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize d = corr.rows();
    if (d == 0u) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (upper.empty()) {
        if (!lower.empty() || !out_y.empty() || !out_err.empty()) {
            return Error{ErrorCode::InvalidArgument};
        }
        return Error::ok();
    }
    const usize n = upper.rows();
    if (upper.cols() != d || out_y.size() < n || (!out_err.empty() && out_err.size() < n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool has_box = !lower.empty();
    if (has_box) {
        if (lower.rows() != n || lower.cols() != d) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize j = 0u; j < d; ++j) {
            for (usize r = 0u; r < n; ++r) {
                if (lower(r, j) > upper(r, j)) {
                    return Error{ErrorCode::InvalidArgument};
                }
            }
        }
    }

    if (d == 1u) {
        if (!(corr(0u, 0u) > 0.0) || !is_finite(corr(0u, 0u))) {
            return Error{ErrorCode::Singular};
        }
        for (usize r = 0u; r < n; ++r) {
            const f64 fu = student_t_cdf_ext(upper(r, 0u), df);
            if (!has_box) {
                out_y[r] = fu;
            } else {
                const f64 fl = student_t_cdf_ext(lower(r, 0u), df);
                const f64 diff = fu - fl;
                out_y[r] = is_nan(diff) ? keel::kNaN : max(0.0, diff);
            }
            if (!out_err.empty()) {
                out_err[r] = 0.0;
            }
        }
        return Error::ok();
    }

    if (d == 2u) {
        if (!(corr(0u, 0u) > 0.0) || !is_finite(corr(0u, 0u)) || !(corr(1u, 1u) > 0.0) ||
            !is_finite(corr(1u, 1u)) || !is_finite(corr(0u, 1u)) || !is_finite(corr(1u, 0u)) ||
            keel::abs(corr(0u, 1u) - corr(1u, 0u)) > 1e-12 * max(1.0, keel::abs(corr(0u, 1u)))) {
            return Error{ErrorCode::Singular};
        }
        const f64 rho = corr(0u, 1u) / keel::sqrt(corr(0u, 0u) * corr(1u, 1u));
        if (keel::abs(rho) > 1.0 + 1e-12) {
            return Error{ErrorCode::Singular};
        }
        auto bivt_cdf = [df, rho](f64 h, f64 k) noexcept -> f64 {
            if (is_nan(h) || is_nan(k)) return keel::kNaN;
            if (h == -keel::kInf || k == -keel::kInf) return 0.0;
            if (h == keel::kInf && k == keel::kInf) return 1.0;
            if (h == keel::kInf) return student_t_cdf_ext(k, df);
            if (k == keel::kInf) return student_t_cdf_ext(h, df);
            const f64 r_c = clamp(rho, -1.0, 1.0);
            if (r_c >= 1.0 - 1e-14) return student_t_cdf_ext(min(h, k), df);
            if (r_c <= -1.0 + 1e-14) return max(0.0, student_t_cdf_ext(h, df) + student_t_cdf_ext(k, df) - 1.0);
            const f64 a = (r_c >= 0.0) ? keel::asin(r_c) : (-0.5 * keel::kPi);
            const f64 b = (r_c >= 0.0) ? (0.5 * keel::kPi) : keel::asin(r_c);
            constexpr i32 kSteps = 128;
            const f64 dt = (b - a) / as<f64>(kSteps);
            auto eval_integrand = [&](f64 th) noexcept -> f64 {
                const f64 s = keel::sin(th);
                const f64 c = keel::cos(th);
                if (keel::abs(c) < 1e-12) {
                    if ((r_c >= 0.0 && h == k) || (r_c < 0.0 && h == -k)) {
                        return is_inf(df) ? keel::exp(-0.5 * h * h)
                                          : keel::exp(-0.5 * df * keel::log1p((h * h) / df));
                    }
                    return 0.0;
                }
                const f64 q = (h * h + k * k - 2.0 * h * k * s) / (df * c * c);
                if (is_inf(df)) {
                    const f64 qn = (h * h + k * k - 2.0 * h * k * s) / (c * c);
                    return keel::exp(-0.5 * qn);
                }
                return keel::exp(-0.5 * df * keel::log1p(q));
            };
            f64 integral = eval_integrand(a) + eval_integrand(b);
            for (i32 i = 1; i < kSteps; ++i) {
                const f64 th = a + as<f64>(i) * dt;
                integral += ((i & 1) ? 4.0 : 2.0) * eval_integrand(th);
            }
            integral *= dt / 3.0;
            if (r_c >= 0.0) {
                return clamp(student_t_cdf_ext(min(h, k), df) - integral / (2.0 * keel::kPi), 0.0, 1.0);
            }
            return clamp(max(0.0, student_t_cdf_ext(h, df) + student_t_cdf_ext(k, df) - 1.0) +
                             integral / (2.0 * keel::kPi),
                         0.0, 1.0);
        };
        for (usize r = 0u; r < n; ++r) {
            const f64 u0 = upper(r, 0u);
            const f64 u1 = upper(r, 1u);
            if (!has_box) {
                out_y[r] = bivt_cdf(u0, u1);
            } else {
                const f64 l0 = lower(r, 0u);
                const f64 l1 = lower(r, 1u);
                if (is_nan(l0) || is_nan(l1) || is_nan(u0) || is_nan(u1)) {
                    out_y[r] = keel::kNaN;
                } else {
                    const f64 val = bivt_cdf(u0, u1) - bivt_cdf(l0, u1) - bivt_cdf(u0, l1) + bivt_cdf(l0, l1);
                    out_y[r] = clamp(val, 0.0, 1.0);
                }
            }
            if (!out_err.empty()) {
                out_err[r] = 1e-8;
            }
        }
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> l_corr(d * d, 0.0, sa);
    Array<f64> sq(d, 0.0, sa);
    for (usize i = 0u; i < d; ++i) {
        const f64 diag = corr(i, i);
        if (!(diag > 0.0) || !is_finite(diag)) {
            return Error{ErrorCode::Singular};
        }
        sq[i] = keel::sqrt(diag);
    }
    for (usize j = 0u; j < d; ++j) {
        for (usize i = 0u; i < d; ++i) {
            const f64 v = corr(i, j);
            if (!is_finite(v)) {
                return Error{ErrorCode::Singular};
            }
            l_corr[i + j * d] = v / (sq[i] * sq[j]);
        }
    }
    if (!is_symmetric_matrix(MatRef<f64>(l_corr.as_ref(), d, d))) {
        return Error{ErrorCode::Singular};
    }
    if (linalg::lapack::cholesky_factor(linalg::MatrixUplo::Lower, d, l_corr.data(), d) != 0u) {
        return Error{ErrorCode::Singular};
    }
    for (usize c = 0u; c < d; ++c) {
        for (usize r = 0u; r < c; ++r) {
            l_corr[r + c * d] = 0.0;
        }
    }

    const f64 tol_eff = (tol > 0.0) ? tol : 0.01;
    const f64 n_from_tol = 1.0 / (tol_eff * tol_eff);
    i32 n_samples = (n_from_tol > 1e7) ? i32{10000000} : as<i32>(keel::ceil(n_from_tol));
    if (n_samples < 10000) {
        n_samples = 10000;
    }
    if (max_evals > 0u) {
        const i32 cap = (max_evals > as<usize>(Limits<i32>::kMax)) ? Limits<i32>::kMax
                                                                   : as<i32>(max_evals);
        if (n_samples > cap) {
            n_samples = cap;
        }
    }
    if (n_samples < 2) {
        n_samples = 2;
    }
    if ((n_samples & 1) != 0) {
        ++n_samples;
    }

    const MatRef<f64> l_mat(l_corr.as_ref(), d, d);
    Array<f64> xl(d, -keel::kInf, sa);
    Array<f64> xu(d, 0.0, sa);
    const f64 err_est = 1.0 / keel::sqrt(as<f64>(n_samples));

    for (usize r = 0u; r < n; ++r) {
        bool any_nan = false;
        for (usize j = 0u; j < d; ++j) {
            xu[j] = upper(r, j);
            xl[j] = has_box ? lower(r, j) : -keel::kInf;
            if (is_nan(xu[j]) || is_nan(xl[j])) {
                any_nan = true;
            }
        }
        if (any_nan) {
            out_y[r] = keel::kNaN;
        } else {
            const Result<f64> res =
                mvtcdf_mc(l_mat, df, xl.as_ref(), xu.as_ref(), n_samples, 12345ULL + as<u64>(r), sa);
            out_y[r] = res.is_ok() ? *res : keel::kNaN;
        }
        if (!out_err.empty()) {
            out_err[r] = err_est;
        }
    }
    return Error::ok();
}

Error mvnpdf_batch(MatRef<f64> x, MatRef<f64> mu, ArrayRef<f64> sigma_flat, i32 sigma_mode,
                   MutArrayRef<f64> out_y, Allocator* alloc) {
    if (x.empty()) {
        return out_y.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = x.rows();
    const usize d = x.cols();
    if (out_y.size() < n || !validate_mu_shape(mu, n, d)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> x0(n * d, 0.0, sa);
    for (usize j = 0u; j < d; ++j) {
        for (usize r = 0u; r < n; ++r) {
            x0[r + j * n] = x(r, j) - mu_at(mu, r, j, d);
        }
    }

    switch (sigma_mode) {
    case 0: {
        Array<f64> unit_diag(d, 1.0, sa);
        return mvnpdf_diag(MatRef<f64>(x0.as_ref(), n, d), unit_diag.as_ref(), out_y);
    }
    case 1: {
        if (sigma_flat.size() == d) {
            return mvnpdf_diag(MatRef<f64>(x0.as_ref(), n, d), sigma_flat, out_y);
        }
        if (sigma_flat.size() == n * d) {
            Array<f64> xrow(d, 0.0, sa);
            for (usize r = 0u; r < n; ++r) {
                for (usize j = 0u; j < d; ++j) {
                    xrow[j] = x0[r + j * n];
                }
                const Error err =
                    mvnpdf_diag(MatRef<f64>(xrow.as_ref(), 1u, d), sigma_flat.slice(r * d, d),
                                MutArrayRef<f64>(out_y.data() + r, 1u));
                if (err.is_err()) {
                    return err;
                }
            }
            return Error::ok();
        }
        return Error{ErrorCode::InvalidArgument};
    }
    case 2: {
        if (sigma_flat.size() != d * d) {
            return Error{ErrorCode::InvalidArgument};
        }
        return mvnpdf_full(MatRef<f64>(x0.as_ref(), n, d), MatRef<f64>(sigma_flat, d, d), out_y,
                           sa);
    }
    case 3: {
        if (sigma_flat.size() != n * d * d) {
            return Error{ErrorCode::InvalidArgument};
        }
        Array<f64> xrow(d, 0.0, sa);
        for (usize r = 0u; r < n; ++r) {
            for (usize j = 0u; j < d; ++j) {
                xrow[j] = x0[r + j * n];
            }
            const Error err = mvnpdf_full(MatRef<f64>(xrow.as_ref(), 1u, d),
                                          MatRef<f64>(sigma_flat.slice(r * d * d, d * d), d, d),
                                          MutArrayRef<f64>(out_y.data() + r, 1u), sa);
            if (err.is_err()) {
                return err;
            }
        }
        return Error::ok();
    }
    default:
        return Error{ErrorCode::InvalidArgument};
    }
}

Error mvtpdf_batch(MatRef<f64> x, MatRef<f64> corr, ArrayRef<f64> df, MutArrayRef<f64> out_y,
                   Allocator* alloc) {
    if (x.empty()) {
        return out_y.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = x.rows();
    if (df.size() == n) {
        return mvtpdf_full(x, corr, df, out_y, alloc);
    }
    if (df.size() == 1u) {
        ArenaTemp scratch = get_scratch(alloc);
        Array<f64> df_vec(n, df[0u], scratch.allocator());
        return mvtpdf_full(x, corr, df_vec.as_ref(), out_y, scratch.allocator());
    }
    return Error{ErrorCode::InvalidArgument};
}

Error mnpdf_batch(MatRef<f64> x, MatRef<f64> p, MutArrayRef<f64> out_y, Allocator* alloc) {
    if (x.empty()) {
        return out_y.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if (p.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (x.rows() == 1u && p.rows() > 1u && x.cols() == p.cols()) {
        const usize mm = p.rows();
        const usize k = p.cols();
        if (out_y.size() < mm) {
            return Error{ErrorCode::InvalidArgument};
        }
        ArenaTemp scratch = get_scratch(alloc);
        Array<f64> x_rep(mm * k, 0.0, scratch.allocator());
        for (usize j = 0u; j < k; ++j) {
            const f64 xj = x(0u, j);
            for (usize r = 0u; r < mm; ++r) {
                x_rep[r + j * mm] = xj;
            }
        }
        return mnpdf_rows(MatRef<f64>(x_rep.as_ref(), mm, k), p, out_y);
    }
    return mnpdf_rows(x, p, out_y);
}

// ============================================================================
// Copula Batch Kernels
// ============================================================================

Error copula_pdf_batch(CopulaFamily fam, MatRef<f64> u, ArrayRef<f64> param, f64 df,
                       MutArrayRef<f64> out_y, Allocator* alloc) {
    switch (fam) {
    case CopulaFamily::Gaussian:
    case CopulaFamily::T: {
        const usize d = u.empty() ? 2u : u.cols();
        ArenaTemp scratch = get_scratch(alloc);
        Array<f64> r_buf(scratch.allocator());
        if (!build_copula_corr(param, d, r_buf)) {
            return Error{ErrorCode::InvalidArgument};
        }
        const MatRef<f64> r_mat(r_buf.as_ref(), d, d);
        if (fam == CopulaFamily::Gaussian) {
            return copula_pdf_gaussian(u, r_mat, out_y, scratch.allocator());
        }
        return copula_pdf_t(u, r_mat, df, out_y, scratch.allocator());
    }
    case CopulaFamily::Clayton:
        if (param.size() != 1u) {
            return Error{ErrorCode::InvalidArgument};
        }
        return copula_pdf_clayton(u, param[0u], out_y);
    case CopulaFamily::Frank:
        if (param.size() != 1u) {
            return Error{ErrorCode::InvalidArgument};
        }
        return copula_pdf_frank(u, param[0u], out_y);
    case CopulaFamily::Gumbel:
        if (param.size() != 1u) {
            return Error{ErrorCode::InvalidArgument};
        }
        return copula_pdf_gumbel(u, param[0u], out_y);
    }
    return Error{ErrorCode::InvalidArgument};
}

Error copula_cdf_batch(CopulaFamily fam, MatRef<f64> u, ArrayRef<f64> param, f64 df,
                       usize max_evals, f64 tol, MutArrayRef<f64> out_y, Allocator* alloc) {
    switch (fam) {
    case CopulaFamily::Clayton:
        if (param.size() != 1u) {
            return Error{ErrorCode::InvalidArgument};
        }
        return copula_cdf_clayton(u, param[0u], out_y);
    case CopulaFamily::Frank:
        if (param.size() != 1u) {
            return Error{ErrorCode::InvalidArgument};
        }
        return copula_cdf_frank(u, param[0u], out_y);
    case CopulaFamily::Gumbel:
        if (param.size() != 1u) {
            return Error{ErrorCode::InvalidArgument};
        }
        return copula_cdf_gumbel(u, param[0u], out_y);
    case CopulaFamily::Gaussian:
    case CopulaFamily::T: {
        if (fam == CopulaFamily::T && (!(df > 0.0) || is_nan(df))) {
            return Error{ErrorCode::InvalidArgument};
        }
        const bool use_gauss = (fam == CopulaFamily::Gaussian) || is_inf(df);
        const usize d = u.empty() ? 2u : u.cols();
        ArenaTemp scratch = get_scratch(alloc);
        Allocator* const sa = scratch.allocator();
        Array<f64> r_buf(sa);
        if (!build_copula_corr(param, d, r_buf)) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (u.empty()) {
            return out_y.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
        }
        const usize n = u.rows();
        if (out_y.size() < n) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (use_gauss && d == 2u) {
            return copula_cdf_gaussian_2d(u, r_buf[1u], out_y);
        }

        // Transform margins u in (0, 1) -> z = F^{-1}(u), handling boundary/NaN rows directly.
        Array<f64> z_mat(n * d, 0.0, sa);
        Array<u8> row_done(n, u8{0}, sa);
        for (usize i = 0u; i < n; ++i) {
            bool has_nan = false;
            bool has_le0 = false;
            for (usize j = 0u; j < d; ++j) {
                const f64 uij = u(i, j);
                if (is_nan(uij)) {
                    has_nan = true;
                    break;
                }
                if (uij <= 0.0) {
                    has_le0 = true;
                }
            }
            if (has_nan) {
                out_y[i] = keel::kNaN;
                row_done[i] = u8{1};
                continue;
            }
            if (has_le0) {
                out_y[i] = 0.0;
                row_done[i] = u8{1};
                continue;
            }
            for (usize j = 0u; j < d; ++j) {
                const f64 uij = u(i, j);
                if (uij >= 1.0) {
                    z_mat[i + j * n] = keel::kInf;
                } else {
                    z_mat[i + j * n] =
                        use_gauss ? norm_inv(uij, 0.0, 1.0) : t_inv(uij, df);
                }
            }
        }

        // Compact active interior rows so mvncdf_batch / mvtcdf_batch only integrates what is needed.
        Array<usize> active_rows(sa);
        active_rows.reserve(n);
        for (usize i = 0u; i < n; ++i) {
            if (row_done[i] == u8{0}) {
                active_rows.push_back(i);
            }
        }
        const usize na = active_rows.size();
        if (na == 0u) {
            return Error::ok();
        }
        Array<f64> z_active(na * d, 0.0, sa);
        for (usize j = 0u; j < d; ++j) {
            for (usize r = 0u; r < na; ++r) {
                z_active[r + j * na] = z_mat[active_rows[r] + j * n];
            }
        }
        Array<f64> p_active(na, 0.0, sa);
        const MatRef<f64> r_mat(r_buf.as_ref(), d, d);
        const MatRef<f64> za_mat(z_active.as_ref(), na, d);
        const f64 tol_eff = (tol > 0.0) ? tol : (use_gauss ? 1e-5 : (d == 2u ? 0.001 : 0.005));
        const Error err = use_gauss
                              ? mvncdf_batch(MatRef<f64>{}, za_mat, MatRef<f64>{}, r_mat,
                                             max_evals, tol_eff, p_active.as_mut_ref(),
                                             MutArrayRef<f64>{}, sa)
                              : mvtcdf_batch(MatRef<f64>{}, za_mat, r_mat, df, max_evals, tol_eff,
                                             p_active.as_mut_ref(), MutArrayRef<f64>{}, sa);
        if (err.is_err()) {
            return err;
        }
        for (usize r = 0u; r < na; ++r) {
            out_y[active_rows[r]] = p_active[r];
        }
        return Error::ok();
    }
    }
    return Error{ErrorCode::InvalidArgument};
}

// ============================================================================
// Discrete Sampling & Combinatorics
// ============================================================================

Error sample_discrete_indices(usize n, usize k, bool with_replacement, ArrayRef<f64> weights,
                              RngStreams rng, MutArrayRef<i32> out_idx0, Allocator* alloc) {
    if (out_idx0.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize pos_count = 0u;
    if (!weights.empty()) {
        if (weights.size() != n) {
            return Error{ErrorCode::InvalidArgument};
        }
        f64 sum_w = 0.0;
        for (usize i = 0u; i < n; ++i) {
            const f64 w = weights[i];
            if (!is_finite(w) || w < 0.0) {
                return Error{ErrorCode::InvalidArgument};
            }
            if (w > 0.0) {
                sum_w += w;
                ++pos_count;
            }
        }
        if (!(sum_w > 0.0)) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    if (k == 0u) {
        return Error::ok();
    }
    if (n == 0u) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!with_replacement) {
        if (k > n) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (!weights.empty() && pos_count < k) {
            return Error{ErrorCode::InvalidArgument};
        }
    }

    RngUrbg urbg{rng};
    if (weights.empty()) {
        if (with_replacement) {
            for (usize i = 0u; i < k; ++i) {
                const f64 u = draw_uniform(rng);
                i32 idx = as<i32>(keel::floor(u * as<f64>(n)));
                if (idx >= as<i32>(n)) {
                    idx = as<i32>(n) - 1;
                }
                if (idx < 0) {
                    idx = 0;
                }
                out_idx0[i] = idx;
            }
            return Error::ok();
        }
        ArenaTemp scratch = get_scratch(alloc);
        MutArrayRef<usize> tmp = scratch.alloc_slice<usize>(k);
        if (n <= usize{1000000} || k > n / usize{8}) {
            const usize taken = random::sample_indices(urbg, n, tmp);
            if (taken != k) {
                return Error{ErrorCode::InvalidArgument};
            }
            for (usize i = 0u; i < k; ++i) {
                out_idx0[i] = as<i32>(tmp[i]);
            }
            return Error::ok();
        }
        // Floyd's O(k) algorithm for k << n without O(n) scan.
        for (usize i = 0u; i < k; ++i) {
            const usize t = n - k + i;
            const usize r = random::uniform_usize(urbg, 0u, t);
            bool found = false;
            for (usize j = 0u; j < i; ++j) {
                if (tmp[j] == r) {
                    found = true;
                    break;
                }
            }
            tmp[i] = found ? t : r;
        }
        random::shuffle(urbg, tmp);
        for (usize i = 0u; i < k; ++i) {
            out_idx0[i] = as<i32>(tmp[i]);
        }
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<usize> tmp = scratch.alloc_slice<usize>(k);
    if (with_replacement) {
        const Error err = random::discrete_sample_n(urbg, weights, tmp, scratch.allocator());
        if (err.is_err()) {
            return err;
        }
        for (usize i = 0u; i < k; ++i) {
            out_idx0[i] = as<i32>(tmp[i]);
        }
        return Error::ok();
    }
    const Result<usize> res =
        random::discrete_sample_without_replacement(urbg, weights, tmp, scratch.allocator());
    if (res.is_err()) {
        return res.error();
    }
    if (*res != k) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0u; i < k; ++i) {
        out_idx0[i] = as<i32>(tmp[i]);
    }
    return Error::ok();
}

i64 combnk_count(usize n, usize k) noexcept {
    if (k > n) {
        return 0;
    }
    const usize k_eff = min(k, n - k);
    if (k_eff == 0u) {
        return 1;
    }
    u64 c = 1ULL;
    for (usize i = 0u; i < k_eff; ++i) {
        const u64 num = as<u64>(n - i);
        const u64 den = as<u64>(i + 1u);
        const u64 g = gcd_u64(c, den);
        const u64 c_red = c / g;
        const u64 d_red = den / g;
        const u64 n_red = num / d_red;
        if (n_red > 0ULL && c_red > as<u64>(Limits<i64>::kMax) / n_red) {
            return -1;
        }
        c = c_red * n_red;
    }
    return as<i64>(c);
}

Error combnk_matrix(ArrayRef<f64> items, usize k, MutMatRef<f64> out_cm, Allocator* alloc) {
    const usize n = items.size();
    if (k > n) {
        return out_cm.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const i64 c_signed = combnk_count(n, k);
    if (c_signed < 0) {
        return Error{ErrorCode::Overflow};
    }
    const usize c = as<usize>(c_signed);
    if (c == 0u || k == 0u) {
        return out_cm.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if (out_cm.rows() != c || out_cm.cols() != k) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<usize> idx(k, 0u, scratch.allocator());
    for (usize i = 0u; i < k; ++i) {
        idx[i] = i;
    }
    usize row = 0u;
    for (;;) {
        for (usize j = 0u; j < k; ++j) {
            out_cm(row, j) = items[idx[j]];
        }
        ++row;
        usize j = k;
        while (j > 0u && idx[j - 1u] == n - k + (j - 1u)) {
            --j;
        }
        if (j == 0u) {
            break;
        }
        --j;
        ++idx[j];
        for (usize m = j + 1u; m < k; ++m) {
            idx[m] = idx[m - 1u] + 1u;
        }
    }
    return Error::ok();
}

// ============================================================================
// CV Partition & Bootstrap CI
// ============================================================================

Error cvpartition_assign(ArrayRef<i32> group_ids_0based, usize n_groups, CvPartitionKind kind,
                         f64 param, RngStreams rng, MutArrayRef<i32> out_fold_ids,
                         usize& out_num_test_sets, Array<usize>& out_train_sizes,
                         Array<usize>& out_test_sizes, Allocator* alloc) {
    const usize n_obs = out_fold_ids.size();
    if (n_obs == 0u) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<Array<usize>> strata(sa);
    if (group_ids_0based.empty()) {
        Array<usize> all(n_obs, 0u, sa);
        for (usize i = 0u; i < n_obs; ++i) {
            all[i] = i;
        }
        strata.push_back(keel::move(all));
    } else {
        if (group_ids_0based.size() != n_obs || n_groups == 0u) {
            return Error{ErrorCode::InvalidArgument};
        }
        strata.reserve(n_groups);
        for (usize g = 0u; g < n_groups; ++g) {
            strata.push_back(Array<usize>(sa));
        }
        for (usize i = 0u; i < n_obs; ++i) {
            const i32 gid = group_ids_0based[i];
            if (gid < 0 || as<usize>(gid) >= n_groups) {
                return Error{ErrorCode::InvalidArgument};
            }
            strata[as<usize>(gid)].push_back(i);
        }
    }

    RngUrbg urbg{rng};
    auto shuffle_vec = [&](Array<usize>& vec) noexcept {
        for (usize i = vec.size(); i > 1u; --i) {
            const usize j = as<usize>(random::uniform_i64(urbg, 0, as<i64>(i - 1u)));
            keel::swap(vec[i - 1u], vec[j]);
        }
    };

    for (usize i = 0u; i < n_obs; ++i) {
        out_fold_ids[i] = 0;
    }

    switch (kind) {
    case CvPartitionKind::Holdout: {
        const f64 p = is_nan(param) ? 0.1 : param;
        if (!is_finite(p) || p <= 0.0 || p >= as<f64>(n_obs)) {
            return Error{ErrorCode::InvalidArgument};
        }
        const bool is_frac = (p < 1.0);
        if (!is_frac && p != keel::floor(p)) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize s = 0u; s < strata.size(); ++s) {
            if (strata[s].empty()) {
                continue;
            }
            shuffle_vec(strata[s]);
            usize n_test = 0u;
            if (strata.size() == 1u && !is_frac) {
                n_test = as<usize>(p);
            } else if (is_frac) {
                n_test = as<usize>(keel::floor(p * as<f64>(strata[s].size()) + 0.5));
            } else {
                n_test = as<usize>(
                    keel::floor(p * as<f64>(strata[s].size()) / as<f64>(n_obs) + 0.5));
            }
            if (n_test >= strata[s].size() && strata[s].size() > 1u) {
                n_test = strata[s].size() - 1u;
            }
            for (usize i = 0u; i < n_test; ++i) {
                out_fold_ids[strata[s][i]] = 1;
            }
        }
        out_num_test_sets = 1u;
        break;
    }
    case CvPartitionKind::KFold: {
        usize k = 10u;
        if (is_nan(param) || param == 0.0) {
            if (k > n_obs) {
                k = n_obs;
            }
            if (k < 2u) {
                return Error{ErrorCode::InvalidArgument};
            }
        } else {
            if (!is_finite(param) || param < 2.0 || param > as<f64>(n_obs) ||
                param != keel::floor(param)) {
                return Error{ErrorCode::InvalidArgument};
            }
            k = as<usize>(param);
        }
        usize cursor = 0u;
        for (usize s = 0u; s < strata.size(); ++s) {
            if (strata[s].empty()) {
                continue;
            }
            shuffle_vec(strata[s]);
            for (usize i = 0u; i < strata[s].size(); ++i) {
                out_fold_ids[strata[s][i]] = as<i32>((cursor % k) + 1u);
                ++cursor;
            }
        }
        out_num_test_sets = k;
        break;
    }
    case CvPartitionKind::LeaveOut:
        for (usize i = 0u; i < n_obs; ++i) {
            out_fold_ids[i] = as<i32>(i + 1u);
        }
        out_num_test_sets = n_obs;
        break;
    case CvPartitionKind::Resubstitution:
        out_num_test_sets = 1u;
        break;
    default:
        return Error{ErrorCode::InvalidArgument};
    }

    out_train_sizes.assign(out_num_test_sets, 0u);
    out_test_sizes.assign(out_num_test_sets, 0u);
    if (kind == CvPartitionKind::Resubstitution) {
        out_train_sizes[0u] = n_obs;
        out_test_sizes[0u] = n_obs;
    } else if (kind == CvPartitionKind::Holdout) {
        usize n_test = 0u;
        for (usize i = 0u; i < n_obs; ++i) {
            if (out_fold_ids[i] == 1) {
                ++n_test;
            }
        }
        out_train_sizes[0u] = n_obs - n_test;
        out_test_sizes[0u] = n_test;
    } else {
        for (usize i = 0u; i < n_obs; ++i) {
            const usize f = as<usize>(out_fold_ids[i] - 1);
            if (f < out_num_test_sets) {
                ++out_test_sizes[f];
            }
        }
        for (usize k = 0u; k < out_num_test_sets; ++k) {
            out_train_sizes[k] = n_obs - out_test_sizes[k];
        }
    }
    return Error::ok();
}

Error cvpartition_repartition(ArrayRef<i32> old_fold_ids, CvPartitionKind kind, usize num_test_sets,
                              RngStreams rng, MutArrayRef<i32> new_fold_ids, Allocator* alloc) {
    keel::unused(num_test_sets);
    const usize n_obs = old_fold_ids.size();
    if (n_obs == 0u || new_fold_ids.size() < n_obs) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0u; i < n_obs; ++i) {
        new_fold_ids[i] = old_fold_ids[i];
    }
    if (kind == CvPartitionKind::Holdout || kind == CvPartitionKind::KFold) {
        ArenaTemp scratch = get_scratch(alloc);
        Array<usize> perm(n_obs, 0u, scratch.allocator());
        for (usize i = 0u; i < n_obs; ++i) {
            perm[i] = i;
        }
        RngUrbg urbg{rng};
        for (usize i = perm.size(); i > 1u; --i) {
            const usize j = as<usize>(random::uniform_i64(urbg, 0, as<i64>(i - 1u)));
            keel::swap(perm[i - 1u], perm[j]);
        }
        for (usize i = 0u; i < n_obs; ++i) {
            new_fold_ids[perm[i]] = old_fold_ids[i];
        }
    }
    return Error::ok();
}

void cvpartition_mask_1based(ArrayRef<i32> fold_ids, CvPartitionKind kind, bool is_test,
                             i32 fold_1based, MutArrayRef<u8> out_mask) noexcept {
    const usize n = min(fold_ids.size(), out_mask.size());
    if (kind == CvPartitionKind::Resubstitution) {
        for (usize i = 0u; i < n; ++i) {
            out_mask[i] = u8{1};
        }
        return;
    }
    const i32 target = (kind == CvPartitionKind::Holdout) ? i32{1} : fold_1based;
    for (usize i = 0u; i < n; ++i) {
        const bool in_test = (fold_ids[i] == target);
        out_mask[i] = (is_test ? in_test : !in_test) ? u8{1} : u8{0};
    }
}

Error bootci_interval(i32 kind, ArrayRef<f64> boot_vals, f64 theta_hat, ArrayRef<f64> jack_vals,
                      f64 alpha, f64& out_lo, f64& out_hi, Allocator* alloc) {
    const usize b = boot_vals.size();
    if (b < 2u || !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0u; i < b; ++i) {
        if (is_nan(boot_vals[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    if (kind == 2) {
        // Normal-approximated bootstrap CI: (2 * theta_hat - mean(boot)) +/- z * se(boot).
        if (!is_finite(theta_hat)) {
            return Error{ErrorCode::InvalidArgument};
        }
        f64 sum = 0.0;
        for (usize i = 0u; i < b; ++i) {
            if (!is_finite(boot_vals[i])) {
                return Error{ErrorCode::InvalidArgument};
            }
            sum += boot_vals[i];
        }
        const f64 boot_mean = sum / as<f64>(b);
        f64 ss = 0.0;
        for (usize i = 0u; i < b; ++i) {
            const f64 d = boot_vals[i] - boot_mean;
            ss += d * d;
        }
        const f64 se = keel::sqrt(ss / as<f64>(b - 1u));
        const f64 z = norm_inv(1.0 - 0.5 * alpha, 0.0, 1.0);
        const f64 center = 2.0 * theta_hat - boot_mean;
        out_lo = center - z * se;
        out_hi = center + z * se;
        return Error::ok();
    }

    Array<f64> sorted = Array<f64>::from(boot_vals, sa);
    keel::sort(sorted.begin(), sorted.end());

    if (kind == 1) {
        // Percentile bootstrap CI.
        out_lo = sorted_quantile_linear(sorted.as_ref(), 0.5 * alpha);
        out_hi = sorted_quantile_linear(sorted.as_ref(), 1.0 - 0.5 * alpha);
        return Error::ok();
    }

    if (kind == 3) {
        // Basic (reverse-percentile) bootstrap CI.
        if (!is_finite(theta_hat)) {
            return Error{ErrorCode::InvalidArgument};
        }
        out_lo = 2.0 * theta_hat - sorted_quantile_linear(sorted.as_ref(), 1.0 - 0.5 * alpha);
        out_hi = 2.0 * theta_hat - sorted_quantile_linear(sorted.as_ref(), 0.5 * alpha);
        return Error::ok();
    }

    if (kind == 0) {
        // Bias-corrected and accelerated (BCa) bootstrap CI.
        if (is_nan(theta_hat)) {
            return Error{ErrorCode::InvalidArgument};
        }
        usize lt_cnt = 0u;
        usize eq_cnt = 0u;
        for (usize i = 0u; i < b; ++i) {
            if (boot_vals[i] < theta_hat) {
                ++lt_cnt;
            } else if (boot_vals[i] == theta_hat) {
                ++eq_cnt;
            }
        }
        const f64 prop = (as<f64>(lt_cnt) + 0.5 * as<f64>(eq_cnt)) / as<f64>(b);
        const f64 z0 = (prop <= 0.0) ? -keel::kInf : ((prop >= 1.0) ? keel::kInf : norm_inv(prop, 0.0, 1.0));

        f64 a = 0.0;
        if (jack_vals.size() >= 2u) {
            const usize nj = jack_vals.size();
            f64 jsum = 0.0;
            for (usize i = 0u; i < nj; ++i) {
                if (is_nan(jack_vals[i])) {
                    return Error{ErrorCode::InvalidArgument};
                }
                jsum += jack_vals[i];
            }
            const f64 jmean = jsum / as<f64>(nj);
            f64 s2 = 0.0;
            f64 s3 = 0.0;
            for (usize i = 0u; i < nj; ++i) {
                const f64 d = jmean - jack_vals[i];
                const f64 d2 = d * d;
                s2 += d2;
                s3 += d2 * d;
            }
            const f64 den = 6.0 * keel::pow(s2, 1.5);
            if (den > 0.0) {
                a = s3 / den;
            }
        }

        auto adj_alpha = [&](f64 z_q) noexcept -> f64 {
            if (is_inf(z0)) {
                return (z0 > 0.0) ? 1.0 : 0.0;
            }
            const f64 num = z0 + z_q;
            const f64 denom = 1.0 - a * num;
            if (denom <= 0.0) {
                return (num >= 0.0) ? 1.0 : 0.0;
            }
            return norm_cdf(z0 + num / denom, 0.0, 1.0);
        };

        const f64 z_lo = norm_inv(0.5 * alpha, 0.0, 1.0);
        const f64 z_hi = norm_inv(1.0 - 0.5 * alpha, 0.0, 1.0);
        out_lo = sorted_quantile_linear(sorted.as_ref(), adj_alpha(z_lo));
        out_hi = sorted_quantile_linear(sorted.as_ref(), adj_alpha(z_hi));
        return Error::ok();
    }

    return Error{ErrorCode::InvalidArgument};
}

// ============================================================================
// Latin Hypercube Sampling
// ============================================================================

Error lhs_design(usize n, usize p, bool smooth, LhsCriterion criterion, usize iterations,
                 RngStreams rng, MutMatRef<f64> out_cm, Allocator* alloc) {
    if (n == 0u || p == 0u) {
        return out_cm.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if (out_cm.rows() != n || out_cm.cols() != p) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize iters = (iterations < 1u) ? 1u : iterations;
    if (criterion == LhsCriterion::None) {
        iters = 1u;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<usize> perm(n, 0u, sa);
    RngUrbg urbg{rng};

    f64* const od = out_cm.data();
    build_one_lhs(od, n, p, smooth, rng, urbg, perm.data());
    if (iters == 1u || criterion == LhsCriterion::None) {
        return Error::ok();
    }

    auto score_of = [&](const f64* x) -> f64 {
        if (criterion == LhsCriterion::Maximin) {
            return -min_pairwise_dist_sq(x, n, p);
        }
        return max_abs_col_correlation(x, n, p, sa);
    };

    f64 best_score = score_of(od);
    Array<f64> trial(n * p, 0.0, sa);
    for (usize it = 1u; it < iters; ++it) {
        build_one_lhs(trial.data(), n, p, smooth, rng, urbg, perm.data());
        const f64 s = score_of(trial.data());
        if (s < best_score) {
            best_score = s;
            for (usize i = 0u; i < n * p; ++i) {
                od[i] = trial[i];
            }
        }
    }
    return Error::ok();
}

Error lhs_norm(MatRef<f64> mvn_samples, ArrayRef<f64> mu, MatRef<f64> sigma, bool smooth,
               RngStreams rng, MutMatRef<f64> out_cm, Allocator* alloc) {
    usize n = 0u;
    usize d = 0u;
    if (!mvn_samples.empty()) {
        n = mvn_samples.rows();
        d = mvn_samples.cols();
    } else {
        n = out_cm.rows();
        d = out_cm.cols();
    }

    if (n == 0u || d == 0u) {
        if (!out_cm.empty()) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (!mu.empty() && !sigma.empty() &&
            (sigma.rows() != mu.size() || sigma.cols() != mu.size())) {
            return Error{ErrorCode::InvalidArgument};
        }
        return Error::ok();
    }
    if (mu.size() != d || sigma.rows() != d || sigma.cols() != d || out_cm.rows() != n ||
        out_cm.cols() != d) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize j = 0u; j < d; ++j) {
        if (!(sigma(j, j) >= 0.0) || !is_finite(sigma(j, j))) {
            return Error{ErrorCode::Singular};
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> drawn_z(sa);
    MatRef<f64> z_ref = mvn_samples;
    if (mvn_samples.empty()) {
        drawn_z.assign(n * d, 0.0);
        MutMatRef<f64> z_mut(drawn_z.as_mut_ref(), n, d);
        const MatRef<f64> mu_row(mu, 1u, d);
        const Error err =
            mvnrnd_sample(mu_row, sigma, false, n, rng, z_mut, nullptr, nullptr, sa);
        if (err.is_err()) {
            return err;
        }
        z_ref = MatRef<f64>(drawn_z.as_ref(), n, d);
    }

    const f64 inv_n = 1.0 / as<f64>(n);
    Array<usize> ord(n, 0u, sa);
    Array<usize> rank(n, 0u, sa);

    for (usize j = 0u; j < d; ++j) {
        for (usize i = 0u; i < n; ++i) {
            ord[i] = i;
        }
        keel::sort(ord.begin(), ord.end(), [&](usize a, usize b) noexcept {
            return z_ref(a, j) < z_ref(b, j);
        });
        for (usize r = 0u; r < n; ++r) {
            rank[ord[r]] = r + 1u;
        }
        const f64 muj = mu[j];
        const f64 sdj = keel::sqrt(max(0.0, sigma(j, j)));
        for (usize i = 0u; i < n; ++i) {
            const f64 xi = smooth ? draw_uniform(rng) : 0.5;
            const f64 u = clamp((as<f64>(rank[i]) - xi) * inv_n, 1e-16, 1.0 - 1e-16);
            out_cm(i, j) = (sdj > 0.0) ? norm_inv(u, muj, sdj) : keel::kNaN;
        }
    }
    return Error::ok();
}

} // namespace stem::stats
