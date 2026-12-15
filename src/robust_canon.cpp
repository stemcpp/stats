// stemcpp/stats/src/robust_canon.cpp
// Pure zero-STL implementations of:
//   robustfit (IRLS + DuMouchel-O'Brien leverage adjustment),
//   robustcov (FAST-MCD-lite + Pison-Van Aelst-Willems consistency scaling),
//   partialcorri (OLS residualization partial correlation),
//   canoncorr (QR + SVD canonical correlation analysis),
//   studentized_range_cdf / studentized_range_inv / multcompare.

#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"

using namespace keel;

namespace stem::stats {

namespace {

constexpr f64 kSqrtEps = 1.4901161193847656e-08;

// In-place Gaussian elimination with partial pivoting on p x p row-major M * x = b.
bool gauss_solve(f64* m, f64* b, usize p) noexcept {
    for (usize k = 0; k < p; ++k) {
        usize piv = k;
        f64 pmax = keel::abs(m[k * p + k]);
        for (usize rr = k + 1; rr < p; ++rr) {
            const f64 v = keel::abs(m[rr * p + k]);
            if (v > pmax) {
                pmax = v;
                piv = rr;
            }
        }
        if (pmax == 0.0) {
            return false;
        }
        if (piv != k) {
            for (usize j = 0; j < p; ++j) {
                swap(m[k * p + j], m[piv * p + j]);
            }
            swap(b[k], b[piv]);
        }
        const f64 pv = m[k * p + k];
        for (usize rr = k + 1; rr < p; ++rr) {
            const f64 f = m[rr * p + k] / pv;
            for (usize j = k; j < p; ++j) {
                m[rr * p + j] -= f * m[k * p + j];
            }
            b[rr] -= f * b[k];
        }
    }
    for (usize k = p; k-- > 0;) {
        f64 s = b[k];
        for (usize j = k + 1; j < p; ++j) {
            s -= m[k * p + j] * b[j];
        }
        b[k] = s / m[k * p + k];
    }
    return true;
}

// Weighted OLS: solve (X' W X) beta = X' W y. X is n x p col-major.
bool weighted_ls(const f64* x, usize n, usize p, const f64* y, const f64* w, f64* beta_out,
                 Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> m(p * p, 0.0, scratch.allocator());
    for (usize i = 0; i < p; ++i) {
        for (usize j = 0; j < p; ++j) {
            f64 s = 0.0;
            for (usize k = 0; k < n; ++k) {
                s += x[i * n + k] * w[k] * x[j * n + k];
            }
            m[i * p + j] = s;
        }
        f64 s = 0.0;
        for (usize k = 0; k < n; ++k) {
            s += x[i * n + k] * w[k] * y[k];
        }
        beta_out[i] = s;
    }
    if (!gauss_solve(m.data(), beta_out, p)) {
        const f64 nanv = Limits<f64>::quiet_nan();
        for (usize i = 0; i < p; ++i) {
            beta_out[i] = nanv;
        }
        return false;
    }
    return true;
}

f64 robust_weight_val(RobustWeight wt, f64 u) noexcept {
    const f64 a = keel::abs(u);
    switch (wt) {
    case RobustWeight::Andrews: {
        const f64 r = max(kSqrtEps, a);
        return (r < kPi) ? (keel::sin(r) / r) : 0.0;
    }
    case RobustWeight::Bisquare: {
        if (a >= 1.0) {
            return 0.0;
        }
        const f64 t = 1.0 - u * u;
        return t * t;
    }
    case RobustWeight::Cauchy:
        return 1.0 / (1.0 + u * u);
    case RobustWeight::Fair:
        return 1.0 / (1.0 + a);
    case RobustWeight::Huber:
        return 1.0 / max(1.0, a);
    case RobustWeight::Logistic: {
        const f64 r = max(kSqrtEps, a);
        return keel::tanh(r) / r;
    }
    case RobustWeight::Ols:
        return 1.0;
    case RobustWeight::Talwar:
        return (a < 1.0) ? 1.0 : 0.0;
    case RobustWeight::Welsch:
        return keel::exp(-(u * u));
    }
    return 1.0;
}

f64 madsigma(ArrayRef<f64> r_in, usize p, Allocator* alloc) {
    const usize n = r_in.size();
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> r(n, 0.0, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        r[i] = keel::abs(r_in[i]);
    }
    sort(r.begin(), r.end());
    const usize start = (p >= 1) ? (p - 1) : 0;
    const usize m = (start < n) ? (n - start) : 0;
    if (m == 0) {
        return 0.0;
    }
    const f64 med = (m & 1u) ? r[start + m / 2] : 0.5 * (r[start + m / 2 - 1] + r[start + m / 2]);
    return med / 0.6745;
}

f64 sample_std_vec(ArrayRef<f64> v) noexcept {
    const usize n = v.size();
    if (n < 2) {
        return 0.0;
    }
    f64 s = 0.0;
    for (usize i = 0; i < n; ++i) {
        s += v[i];
    }
    const f64 m = s / as<f64>(n);
    f64 ss = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = v[i] - m;
        ss += d * d;
    }
    return keel::sqrt(ss / as<f64>(n - 1));
}

bool invert_row_major(ArrayRef<f64> c, usize d, Array<f64>& out, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> a(d * 2 * d, 0.0, scratch.allocator());
    for (usize i = 0; i < d; ++i) {
        for (usize j = 0; j < d; ++j) {
            a[i * 2 * d + j] = c[i * d + j];
        }
        a[i * 2 * d + (d + i)] = 1.0;
    }
    for (usize k = 0; k < d; ++k) {
        usize piv = k;
        f64 pmax = keel::abs(a[k * 2 * d + k]);
        for (usize rr = k + 1; rr < d; ++rr) {
            const f64 v = keel::abs(a[rr * 2 * d + k]);
            if (v > pmax) {
                pmax = v;
                piv = rr;
            }
        }
        if (pmax == 0.0) {
            return false;
        }
        if (piv != k) {
            for (usize j = 0; j < 2 * d; ++j) {
                swap(a[k * 2 * d + j], a[piv * 2 * d + j]);
            }
        }
        const f64 pv = a[k * 2 * d + k];
        for (usize j = 0; j < 2 * d; ++j) {
            a[k * 2 * d + j] /= pv;
        }
        for (usize rr = 0; rr < d; ++rr) {
            if (rr == k) {
                continue;
            }
            const f64 f = a[rr * 2 * d + k];
            if (f == 0.0) {
                continue;
            }
            for (usize j = 0; j < 2 * d; ++j) {
                a[rr * 2 * d + j] -= f * a[k * 2 * d + j];
            }
        }
    }
    out.assign(d * d, 0.0);
    for (usize i = 0; i < d; ++i) {
        for (usize j = 0; j < d; ++j) {
            out[i * d + j] = a[i * 2 * d + (d + j)];
        }
    }
    return true;
}

void compute_leverage(const f64* x, usize n, usize p, Array<f64>& h, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> xtx(p * p, 0.0, scratch.allocator());
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < p; ++k) {
            f64 s = 0.0;
            for (usize i = 0; i < n; ++i) {
                s += x[j * n + i] * x[k * n + i];
            }
            xtx[j * p + k] = s;
        }
    }
    Array<f64> inv(p * p, 0.0, scratch.allocator());
    for (usize i = 0; i < p; ++i) {
        inv[i * p + i] = 1.0;
    }
    for (usize col = 0; col < p; ++col) {
        usize piv = col;
        f64 best = keel::abs(xtx[col * p + col]);
        for (usize r = col + 1; r < p; ++r) {
            const f64 v = keel::abs(xtx[r * p + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (piv != col) {
            for (usize c = 0; c < p; ++c) {
                swap(xtx[col * p + c], xtx[piv * p + c]);
                swap(inv[col * p + c], inv[piv * p + c]);
            }
        }
        const f64 d = xtx[col * p + col];
        const f64 invd = (d != 0.0) ? (1.0 / d) : 0.0;
        for (usize c = 0; c < p; ++c) {
            xtx[col * p + c] *= invd;
            inv[col * p + c] *= invd;
        }
        for (usize r = 0; r < p; ++r) {
            if (r == col) {
                continue;
            }
            const f64 f = xtx[r * p + col];
            if (f == 0.0) {
                continue;
            }
            for (usize c = 0; c < p; ++c) {
                xtx[r * p + c] -= f * xtx[col * p + c];
                inv[r * p + c] -= f * inv[col * p + c];
            }
        }
    }
    h.assign(n, 0.0);
    for (usize i = 0; i < n; ++i) {
        f64 s = 0.0;
        for (usize j = 0; j < p; ++j) {
            f64 t = 0.0;
            for (usize k = 0; k < p; ++k) {
                t += inv[j * p + k] * x[k * n + i];
            }
            s += x[j * n + i] * t;
        }
        h[i] = min(0.9999, s);
    }
}

void mean_cov_subset(const f64* x, usize n_orig, usize d, ArrayRef<usize> keep, Array<f64>& mu,
                     Array<f64>& cov, Allocator* alloc) {
    const usize k = keep.size();
    mu.assign(d, 0.0);
    for (usize idx = 0; idx < k; ++idx) {
        const usize row = keep[idx];
        for (usize j = 0; j < d; ++j) {
            mu[j] += x[j * n_orig + row];
        }
    }
    for (usize j = 0; j < d; ++j) {
        mu[j] /= as<f64>(k);
    }
    cov.assign(d * d, 0.0);
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> diff(d, 0.0, scratch.allocator());
    for (usize idx = 0; idx < k; ++idx) {
        const usize row = keep[idx];
        for (usize j = 0; j < d; ++j) {
            diff[j] = x[j * n_orig + row] - mu[j];
        }
        for (usize a = 0; a < d; ++a) {
            for (usize b = 0; b < d; ++b) {
                cov[a * d + b] += diff[a] * diff[b];
            }
        }
    }
    const f64 denom = as<f64>(k > 1 ? k - 1 : 1);
    for (usize i = 0; i < d * d; ++i) {
        cov[i] /= denom;
    }
}

void residualise_col(const f64* c_mat, usize n, usize p, const f64* mm, const f64* wcol, f64* out,
                     Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> b(p, 0.0, scratch.allocator());
    for (usize i = 0; i < p; ++i) {
        for (usize k = 0; k < n; ++k) {
            b[i] += c_mat[i * n + k] * wcol[k];
        }
    }
    Array<f64> mcopy(ArrayRef<f64>(mm, p * p), scratch.allocator());
    if (!gauss_solve(mcopy.data(), b.data(), p)) {
        fill(b.begin(), b.end(), 0.0);
    }
    for (usize k = 0; k < n; ++k) {
        f64 pred = 0.0;
        for (usize i = 0; i < p; ++i) {
            pred += c_mat[i * n + k] * b[i];
        }
        out[k] = wcol[k] - pred;
    }
}

f64 pearson_centered(const f64* a, const f64* b, usize n) noexcept {
    f64 sab = 0.0;
    f64 saa = 0.0;
    f64 sbb = 0.0;
    for (usize k = 0; k < n; ++k) {
        sab += a[k] * b[k];
        saa += a[k] * a[k];
        sbb += b[k] * b[k];
    }
    if (saa <= 0.0 || sbb <= 0.0) {
        return Limits<f64>::quiet_nan();
    }
    return sab / keel::sqrt(saa * sbb);
}

constexpr f64 kGl16X[8] = {
    0.0950125098376374401853, 0.2816035507792589132305, 0.4580167776572273863424,
    0.6178762444026437484467, 0.7554044083550030338951, 0.8656312023878317438805,
    0.9445750230732325760780, 0.9894009349916499325961};
constexpr f64 kGl16W[8] = {
    0.1894506104550684962854, 0.1826034150449235888668, 0.1691565193950025381893,
    0.1495959888165767320815, 0.1246289712555338720525, 0.0951585116824927848099,
    0.0622535239386478928628, 0.0271524594117540948518};

inline f64 norm_phi(f64 z) noexcept { return kInvSqrt2Pi * keel::exp(-0.5 * z * z); }
inline f64 norm_cdf0(f64 z) noexcept { return 0.5 * keel::erfc(-z * kInvSqrt2); }

f64 normal_range_cdf(f64 w, usize k) noexcept {
    if (w <= 0.0) {
        return 0.0;
    }
    const f64 kd = as<f64>(k);
    const f64 km1 = as<f64>(k - 1);
    auto integrand = [&](f64 z) noexcept -> f64 {
        const f64 diff = norm_cdf0(z + w) - norm_cdf0(z);
        if (diff <= 0.0) {
            return 0.0;
        }
        return norm_phi(z) * keel::pow(diff, km1);
    };
    auto quad16 = [&](f64 a, f64 b) noexcept -> f64 {
        const f64 mid = 0.5 * (a + b);
        const f64 half = 0.5 * (b - a);
        f64 s = 0.0;
        for (i32 i = 0; i < 8; ++i) {
            const f64 dx = half * kGl16X[i];
            s += kGl16W[i] * (integrand(mid - dx) + integrand(mid + dx));
        }
        return s * half;
    };
    const f64 z_lo = -12.0;
    const f64 z_hi = max(12.0, w + 8.0);
    f64 tot = 0.0;
    const i32 panels = 16;
    const f64 step = (z_hi - z_lo) / as<f64>(panels);
    for (i32 p = 0; p < panels; ++p) {
        tot += quad16(z_lo + as<f64>(p) * step, z_lo + as<f64>(p + 1) * step);
    }
    return min(1.0, max(0.0, kd * tot));
}

f64 normal_range_sf(f64 w, usize k) noexcept {
    if (w <= 0.0) {
        return 1.0;
    }
    const f64 kd = as<f64>(k);
    auto integrand = [&](f64 z) noexcept -> f64 {
        const f64 a = norm_cdf0(z);
        const f64 b = norm_cdf0(z - w);
        const f64 c = max(0.0, a - b);
        if (b <= 0.0) {
            return 0.0;
        }
        // Identity a^(k-1) - c^(k-1) = b * sum_{j=0}^{k-2} a^j * c^(k-2-j) avoids tail cancellation.
        f64 sum = 0.0;
        f64 aj = 1.0;
        for (usize j = 0; j + 1 < k; ++j) {
            f64 cp = 1.0;
            for (usize t = 0; t + 2 + j < k; ++t) {
                cp *= c;
            }
            sum += aj * cp;
            aj *= a;
        }
        return norm_phi(z) * b * sum;
    };
    auto quad16 = [&](f64 a, f64 b) noexcept -> f64 {
        if (b <= a) {
            return 0.0;
        }
        const f64 mid = 0.5 * (a + b);
        const f64 half = 0.5 * (b - a);
        f64 s = 0.0;
        for (i32 i = 0; i < 8; ++i) {
            const f64 dx = half * kGl16X[i];
            s += kGl16W[i] * (integrand(mid - dx) + integrand(mid + dx));
        }
        return s * half;
    };
    // Cover both z ~ [0, 8] (small/moderate w) and the saddle point z ~ w/2 (large w).
    const f64 z_lo = -12.0;
    const f64 z_hi = max(12.0, w + 12.0);
    f64 tot = 0.0;
    const i32 panels = 16;
    const f64 step = (z_hi - z_lo) / as<f64>(panels);
    for (i32 p = 0; p < panels; ++p) {
        tot += quad16(z_lo + as<f64>(p) * step, z_lo + as<f64>(p + 1) * step);
    }
    return min(1.0, max(0.0, kd * tot));
}

} // namespace

// ============================================================================
// Robust Regression & Covariance
// ============================================================================

f64 robust_default_tune(RobustWeight wt) noexcept {
    switch (wt) {
    case RobustWeight::Andrews:
        return 1.339;
    case RobustWeight::Bisquare:
        return 4.685;
    case RobustWeight::Cauchy:
        return 2.385;
    case RobustWeight::Fair:
        return 1.400;
    case RobustWeight::Huber:
        return 1.345;
    case RobustWeight::Logistic:
        return 1.205;
    case RobustWeight::Ols:
        return 1.0;
    case RobustWeight::Talwar:
        return 2.795;
    case RobustWeight::Welsch:
        return 2.985;
    }
    return 1.0;
}

Result<RobustFitStats> robustfit_ex(MatRef<f64> x, ArrayRef<f64> y, RobustWeight weight, f64 tune,
                                   Allocator* alloc) {
    const usize n = x.rows();
    const usize p = x.cols();
    if (p == 0 || n <= p || y.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (is_nan(tune)) {
        tune = robust_default_tune(weight);
    }
    if (!(tune > 0.0) || !is_finite(tune)) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        if (!is_finite(y[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    const ArrayRef<f64> x_flat = x.flat();
    for (usize i = 0; i < x_flat.size(); ++i) {
        if (!is_finite(x_flat[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
    }

    Allocator* const out_alloc = alloc ? alloc : default_allocator();
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> q_mat(n * n, 0.0, sa);
    Array<f64> r_full(n * p, 0.0, sa);
    Array<usize> perm(p, 0u, sa);
    KEEL_TRY(linalg::qr_pivoted(x, MutMatRef<f64>(q_mat.as_mut_ref(), n, n),
                                MutMatRef<f64>(r_full.as_mut_ref(), n, p), perm.as_mut_ref(), sa));

    RobustFitStats st(out_alloc);
    const f64 dfe = as<f64>(n - p);
    st.dfe = dfe;
    st.rtol = as<f64>(max(n, p)) * Limits<f64>::kEpsilon * keel::abs(r_full[0]);
    st.h.assign(n, 0.0);
    st.qy.assign(p, 0.0);
    st.r_mat.assign(p * p, 0.0);

    Array<f64> adj(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        f64 hi = 0.0;
        for (usize j = 0; j < p; ++j) {
            const f64 qij = q_mat[i + j * n];
            hi += qij * qij;
        }
        hi = min(1.0 - 1e-15, hi);
        st.h[i] = hi;
        adj[i] = 1.0 / keel::sqrt(max(1e-30, 1.0 - hi));
    }

    Array<f64> qt_y(p, 0.0, sa);
    for (usize j = 0; j < p; ++j) {
        f64 s = 0.0;
        for (usize i = 0; i < n; ++i) s += q_mat[i + j * n] * y[i];
        qt_y[j] = s;
        st.qy[perm[j]] = s;
        for (usize i = 0; i <= j; ++i) {
            st.r_mat[perm[i] + perm[j] * p] = r_full[i + j * n];
        }
    }

    // Check R diag relative to Rtol for rank deficiency; solve R * bp = qt_y
    Array<f64> bp(qt_y.as_ref(), sa);
    for (usize ii = p; ii-- > 0;) {
        const f64 rii = r_full[ii + ii * n];
        if (keel::abs(rii) <= st.rtol) return Error{ErrorCode::Singular};
        f64 rhs = bp[ii];
        for (usize j = ii + 1; j < p; ++j) rhs -= r_full[ii + j * n] * bp[j];
        bp[ii] = rhs / rii;
    }

    Array<f64> beta(p, 0.0, sa);
    for (usize j = 0; j < p; ++j) beta[perm[j]] = bp[j];

    f64 ss_ols = 0.0;
    for (usize i = 0; i < n; ++i) {
        f64 pred = 0.0;
        for (usize j = 0; j < p; ++j) pred += x(i, j) * beta[j];
        const f64 ri = y[i] - pred;
        ss_ols += ri * ri;
    }
    st.ols_s = keel::sqrt(ss_ols / dfe);

    f64 tiny_s = 1e-6 * sample_std_vec(y.slice(0, n));
    if (!(tiny_s > 0.0)) tiny_s = 1.0;

    Array<f64> w(n, 1.0, sa);
    Array<f64> beta_prev(p, 0.0, sa);
    Array<f64> r(n, 0.0, sa);
    Array<f64> radj(n, 0.0, sa);
    if (weight != RobustWeight::Ols) {
        for (i32 it = 0; it < 50; ++it) {
            for (usize i = 0; i < n; ++i) {
                f64 pred = 0.0;
                for (usize j = 0; j < p; ++j) pred += x(i, j) * beta[j];
                r[i] = y[i] - pred;
                radj[i] = r[i] * adj[i];
            }
            const f64 sig = madsigma(radj.as_ref(), p, sa);
            const f64 denom = max(sig, tiny_s) * tune;
            for (usize i = 0; i < n; ++i) {
                w[i] = robust_weight_val(weight, radj[i] / denom);
            }
            copy_n(beta.data(), p, beta_prev.data());
            if (!weighted_ls(x.data(), n, p, y.data(), w.data(), beta.data(), sa)) {
                copy_n(beta_prev.data(), p, beta.data());
                break;
            }
            bool changed = false;
            for (usize j = 0; j < p; ++j) {
                if (keel::abs(beta[j] - beta_prev[j]) >
                    kSqrtEps * max(keel::abs(beta[j]), keel::abs(beta_prev[j]))) {
                    changed = true;
                }
            }
            if (!changed) break;
        }
    }

    st.beta.assign(beta.as_ref());
    st.resid.assign(n, 0.0);
    st.w.assign(n, 1.0);
    st.rstud.assign(n, 0.0);
    for (usize i = 0; i < n; ++i) {
        f64 pred = 0.0;
        for (usize j = 0; j < p; ++j) pred += x(i, j) * beta[j];
        st.resid[i] = y[i] - pred;
        radj[i] = st.resid[i] * adj[i];
    }
    st.mad_s = madsigma(radj.as_ref(), p, sa);
    const f64 st_scale = max(st.mad_s, tiny_s) * tune;

    if (weight == RobustWeight::Ols) {
        st.robust_s = st.ols_s;
        st.s = st.ols_s;
    } else {
        constexpr f64 kFdStep = 1e-6;
        f64 dpsi_sum = 0.0;
        f64 weighted_ss = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 ui = radj[i] / st_scale;
            const f64 wi = robust_weight_val(weight, ui);
            st.w[i] = wi;
            const f64 rw = st.resid[i] * wi;
            weighted_ss += rw * rw;
            const f64 up = ui + kFdStep;
            const f64 um = ui - kFdStep;
            const f64 pp = up * robust_weight_val(weight, up);
            const f64 pm = um * robust_weight_val(weight, um);
            dpsi_sum += (pp - pm) / (2.0 * kFdStep);
        }
        const f64 m_dpsi = dpsi_sum / as<f64>(n);
        if (m_dpsi > 0.0) {
            const f64 k_corr = 1.0 + (as<f64>(p) / as<f64>(n)) * (1.0 - m_dpsi) / m_dpsi;
            st.robust_s = k_corr * keel::sqrt(weighted_ss / dfe) / m_dpsi;
        } else {
            st.robust_s = st.mad_s;
        }
        const f64 p2 = as<f64>(p * p);
        const f64 floor_s = keel::sqrt((st.ols_s * st.ols_s * p2 + st.robust_s * st.robust_s * dfe) /
                                       (p2 + dfe));
        st.s = max(st.robust_s, floor_s);
    }

    const f64 r_div = (st.s > 0.0) ? st.s : 1.0;
    for (usize i = 0; i < n; ++i) st.rstud[i] = radj[i] / r_div;

    Array<f64> xtx(p * p, 0.0, sa);
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < p; ++k) {
            f64 acc = 0.0;
            for (usize i = 0; i < n; ++i) acc += x(i, j) * x(i, k);
            xtx[j * p + k] = acc;
        }
    }
    Array<f64> inv_xtx(sa);
    if (!invert_row_major(xtx.as_ref(), p, inv_xtx, sa)) return Error{ErrorCode::Singular};

    st.covb.assign(p * p, 0.0);
    st.se.assign(p, 0.0);
    st.t.assign(p, 0.0);
    st.p.assign(p, 0.0);
    st.coeffcorr.assign(p * p, 0.0);
    const f64 s2 = st.s * st.s;
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < p; ++k) st.covb[j + k * p] = s2 * inv_xtx[j * p + k];
        st.se[j] = keel::sqrt(max(0.0, st.covb[j + j * p]));
        st.t[j] = (st.se[j] > 0.0) ? (beta[j] / st.se[j]) : 0.0;
        st.p[j] = 2.0 * t_cdf(-keel::abs(st.t[j]), dfe);
    }
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < p; ++k) {
            const f64 d_jk = st.se[j] * st.se[k];
            st.coeffcorr[j + k * p] = (d_jk > 0.0) ? (st.covb[j + k * p] / d_jk) : (j == k ? 1.0 : 0.0);
        }
    }
    return st;
}

Result<f64> robustfit(MatRef<f64> x, ArrayRef<f64> y, RobustWeight weight, f64 tune,
                      MutArrayRef<f64> out_beta, Allocator* alloc) {
    if (out_beta.size() < x.cols()) return Error{ErrorCode::InvalidArgument};
    auto st_res = robustfit_ex(x, y, weight, tune, alloc);
    if (st_res.is_err()) return st_res.error();
    copy_n(st_res->beta.data(), st_res->beta.size(), out_beta.data());
    return st_res->s;
}

namespace {

f64 slice_median(ArrayRef<f64> v, Allocator* alloc) {
    const usize n = v.size();
    if (n == 0) return 0.0;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> tmp(v, scratch.allocator());
    sort(tmp.begin(), tmp.end());
    if ((n & 1u) != 0) return tmp[n / 2u];
    return 0.5 * (tmp[n / 2u - 1u] + tmp[n / 2u]);
}

Pair<f64, f64> ogk_tau_loc_scale(ArrayRef<f64> u, Allocator* alloc) {
    const usize n = u.size();
    if (n == 0) return {0.0, 0.0};
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    const f64 med = slice_median(u, sa);
    Array<f64> ad(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) ad[i] = keel::abs(u[i] - med);
    f64 s0 = 1.4826022185056018 * slice_median(ad.as_ref(), sa);
    if (!(s0 > 0.0)) s0 = sample_std_vec(u);
    if (!(s0 > 0.0)) return {med, 0.0};
    f64 wsum = 0.0;
    f64 wusum = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 t = (u[i] - med) / (4.5 * s0);
        if (keel::abs(t) < 1.0) {
            const f64 wt = (1.0 - t * t) * (1.0 - t * t);
            wsum += wt;
            wusum += wt * u[i];
        }
    }
    const f64 loc = (wsum > 0.0) ? (wusum / wsum) : med;
    f64 rho_sum = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 z = (u[i] - loc) / s0;
        rho_sum += min(z * z, 9.0);
    }
    constexpr f64 kTauConsistency = 0.92768; // E_{N(0,1)}[min(Z^2, 3^2)]
    const f64 sc = s0 * keel::sqrt((rho_sum / as<f64>(n)) / kTauConsistency);
    return {loc, sc};
}

void mean_cov_subset_ddof(const f64* x, usize n_orig, usize d, ArrayRef<usize> keep,
                          bool sample_denom, Array<f64>& mu, Array<f64>& cov, Allocator* alloc) {
    const usize k = keep.size();
    mu.assign(d, 0.0);
    for (usize idx = 0; idx < k; ++idx) {
        const usize row = keep[idx];
        for (usize j = 0; j < d; ++j) mu[j] += x[j * n_orig + row];
    }
    for (usize j = 0; j < d; ++j) mu[j] /= as<f64>(k);
    cov.assign(d * d, 0.0);
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> diff(d, 0.0, scratch.allocator());
    for (usize idx = 0; idx < k; ++idx) {
        const usize row = keep[idx];
        for (usize j = 0; j < d; ++j) diff[j] = x[j * n_orig + row] - mu[j];
        for (usize a = 0; a < d; ++a) {
            for (usize b = 0; b < d; ++b) cov[a * d + b] += diff[a] * diff[b];
        }
    }
    const f64 denom = sample_denom ? as<f64>(k > 1 ? k - 1 : 1) : as<f64>(max<usize>(1u, k));
    for (usize i = 0; i < d * d; ++i) cov[i] /= denom;
}

bool compute_mahal_sq(const f64* x, usize n, usize d, ArrayRef<f64> mu, ArrayRef<f64> cov,
                      MutArrayRef<f64> out_md2, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> inv_c(sa);
    if (!invert_row_major(cov, d, inv_c, sa)) return false;
    Array<f64> diff(d, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        for (usize j = 0; j < d; ++j) diff[j] = x[j * n + i] - mu[j];
        f64 md = 0.0;
        for (usize a = 0; a < d; ++a) {
            for (usize b = 0; b < d; ++b) md += diff[a] * inv_c[a * d + b] * diff[b];
        }
        out_md2[i] = max(0.0, md);
    }
    return true;
}

} // namespace

Error robustcov_ex(MatRef<f64> x, const RobustCovOptions& opts, MutMatRef<f64> out_sigma,
                   MutArrayRef<f64> out_mu, MutArrayRef<f64> out_mah,
                   MutArrayRef<u8> out_outliers, Allocator* alloc) {
    const usize n = x.rows();
    const usize d = x.cols();
    if (d == 0 || n <= d + 1 || (d > Limits<usize>::kMax / d) || out_sigma.rows() != d ||
        out_sigma.cols() != d || out_mu.size() < d) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_mah.empty() && out_mah.size() < n) return Error{ErrorCode::InvalidArgument};
    if (!out_outliers.empty() && out_outliers.size() < n) return Error{ErrorCode::InvalidArgument};
    const ArrayRef<f64> x_flat = x.flat();
    for (usize i = 0; i < x_flat.size(); ++i) {
        if (!is_finite(x_flat[i])) return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> mu(d, 0.0, sa);
    Array<f64> cov(d * d, 0.0, sa);
    Array<f64> md2(n, 0.0, sa);

    if (opts.method == RobustCovMethod::Ogk) {
        const usize niters = max<usize>(1u, opts.num_ogk_iter);
        Array<f64> y(x_flat, sa);
        Array<f64> z(n * d, 0.0, sa);
        Array<f64> u(d * d, 0.0, sa);
        Array<f64> eigvecs(d * d, 0.0, sa);
        Array<f64> eigvals(d, 0.0, sa);
        Array<f64> a_mat(d * d, 0.0, sa);
        for (usize j = 0; j < d; ++j) a_mat[j * d + j] = 1.0;

        Array<f64> d_sc(d, 1.0, sa);
        Array<f64> plus_v(n, 0.0, sa);
        Array<f64> minus_v(n, 0.0, sa);
        Array<f64> y_next(n * d, 0.0, sa);
        Array<f64> a_next(d * d, 0.0, sa);

        for (usize it = 0; it < niters; ++it) {
            for (usize j = 0; j < d; ++j) {
                const auto ls = ogk_tau_loc_scale(ArrayRef<f64>(y.data() + j * n, n), sa);
                d_sc[j] = (ls.second > 0.0) ? ls.second : 1.0;
                const f64 inv_s = 1.0 / d_sc[j];
                for (usize i = 0; i < n; ++i) z[j * n + i] = y[j * n + i] * inv_s;
            }
            for (usize j = 0; j < d; ++j) {
                u[j + j * d] = 1.0;
                for (usize k = j + 1; k < d; ++k) {
                    for (usize i = 0; i < n; ++i) {
                        plus_v[i] = z[j * n + i] + z[k * n + i];
                        minus_v[i] = z[j * n + i] - z[k * n + i];
                    }
                    const f64 sp = ogk_tau_loc_scale(plus_v.as_ref(), sa).second;
                    const f64 sm = ogk_tau_loc_scale(minus_v.as_ref(), sa).second;
                    const f64 ujk = 0.25 * (sp * sp - sm * sm);
                    u[j + k * d] = ujk;
                    u[k + j * d] = ujk;
                }
            }
            KEEL_TRY(linalg::eig_sym(MatRef<f64>(u.as_ref(), d, d),
                                     MutMatRef<f64>(eigvecs.as_mut_ref(), d, d),
                                     eigvals.as_mut_ref(), sa));
            // y <- z * E
            for (usize col = 0; col < d; ++col) {
                for (usize i = 0; i < n; ++i) {
                    f64 acc = 0.0;
                    for (usize k = 0; k < d; ++k) acc += z[k * n + i] * eigvecs[k + col * d];
                    y_next[col * n + i] = acc;
                }
            }
            y.assign(y_next.as_ref());
            // A <- A * diag(d_sc) * E
            for (usize r = 0; r < d; ++r) {
                for (usize c = 0; c < d; ++c) {
                    f64 acc = 0.0;
                    for (usize k = 0; k < d; ++k) acc += a_mat[r * d + k] * d_sc[k] * eigvecs[k + c * d];
                    a_next[r * d + c] = acc;
                }
            }
            a_mat.assign(a_next.as_ref());
        }

        Array<f64> m_y(d, 0.0, sa);
        Array<f64> v_y(d, 0.0, sa);
        for (usize j = 0; j < d; ++j) {
            const auto ls = ogk_tau_loc_scale(ArrayRef<f64>(y.data() + j * n, n), sa);
            m_y[j] = ls.first;
            v_y[j] = ls.second * ls.second;
        }
        for (usize r = 0; r < d; ++r) {
            f64 mr_acc = 0.0;
            for (usize k = 0; k < d; ++k) mr_acc += a_mat[r * d + k] * m_y[k];
            mu[r] = mr_acc;
            for (usize c = 0; c < d; ++c) {
                f64 sc_acc = 0.0;
                for (usize k = 0; k < d; ++k) sc_acc += a_mat[r * d + k] * v_y[k] * a_mat[c * d + k];
                cov[r * d + c] = sc_acc;
            }
        }

        if (compute_mahal_sq(x.data(), n, d, mu.as_ref(), cov.as_ref(), md2.as_mut_ref(), sa)) {
            const f64 med_d2 = slice_median(md2.as_ref(), sa);
            const f64 cutoff = chi2_inv(0.9, as<f64>(d)) * med_d2 / chi2_inv(0.5, as<f64>(d));
            Array<usize> keep(sa);
            for (usize i = 0; i < n; ++i) {
                if (md2[i] <= cutoff) keep.push_back(i);
            }
            if (keep.size() <= d) {
                keep.clear();
                for (usize i = 0; i < n; ++i) keep.push_back(i);
            }
            mean_cov_subset_ddof(x.data(), n, d, keep.as_ref(), false, mu, cov, sa);
        }
    } else if (opts.method == RobustCovMethod::OliveHawkins) {
        const usize h = max<usize>(d + 1u, min<usize>(n, (n + d + 1u) / 2u));
        Array<usize> keep(sa);
        if (opts.start == RobustCovStart::MedianBall) {
            Array<f64> m_med(d, 0.0, sa);
            for (usize j = 0; j < d; ++j) {
                m_med[j] = slice_median(ArrayRef<f64>(x.data() + j * n, n), sa);
            }
            Array<Pair<f64, usize>> dists(n, Pair<f64, usize>{0.0, 0u}, sa);
            for (usize i = 0; i < n; ++i) {
                f64 ds = 0.0;
                for (usize j = 0; j < d; ++j) {
                    const f64 df = x(i, j) - m_med[j];
                    ds += df * df;
                }
                dists[i] = {ds, i};
            }
            const usize h0 = max<usize>(d + 1u, (n + 1u) / 2u);
            nth_element(dists.begin(), dists.begin() + h0, dists.end());
            keep.resize(h0);
            for (usize i = 0; i < h0; ++i) keep[i] = dists[i].second;
            sort(keep.begin(), keep.end());
        } else {
            keep.resize(n);
            for (usize i = 0; i < n; ++i) keep[i] = i;
        }
        mean_cov_subset_ddof(x.data(), n, d, keep.as_ref(), false, mu, cov, sa);

        Array<usize> prev_keep(sa);
        Array<Pair<f64, usize>> pairs(n, Pair<f64, usize>{0.0, 0u}, sa);
        Array<usize> new_keep(h, 0u, sa);
        for (i32 it = 0; it < 30; ++it) {
            if (!compute_mahal_sq(x.data(), n, d, mu.as_ref(), cov.as_ref(), md2.as_mut_ref(), sa)) {
                break;
            }
            for (usize i = 0; i < n; ++i) pairs[i] = {md2[i], i};
            if (h < n) nth_element(pairs.begin(), pairs.begin() + h, pairs.end());
            for (usize i = 0; i < h; ++i) new_keep[i] = pairs[i].second;
            sort(new_keep.begin(), new_keep.end());
            if (new_keep.size() == prev_keep.size() &&
                equal(new_keep.begin(), new_keep.end(), prev_keep.begin())) {
                break;
            }
            prev_keep.assign(new_keep.as_ref());
            mean_cov_subset_ddof(x.data(), n, d, prev_keep.as_ref(), false, mu, cov, sa);
        }

        if (compute_mahal_sq(x.data(), n, d, mu.as_ref(), cov.as_ref(), md2.as_mut_ref(), sa)) {
            const f64 q50 = chi2_inv(0.5, as<f64>(d));
            const f64 c1 = slice_median(md2.as_ref(), sa) / q50;
            const f64 q975 = chi2_inv(0.975, as<f64>(d));
            Array<usize> rew_keep(sa);
            for (usize i = 0; i < n; ++i) {
                const f64 scaled_d2 = (c1 > 0.0) ? (md2[i] / c1) : md2[i];
                if (scaled_d2 <= q975) rew_keep.push_back(i);
            }
            if (rew_keep.size() > d) {
                mean_cov_subset_ddof(x.data(), n, d, rew_keep.as_ref(), false, mu, cov, sa);
            }
            if (compute_mahal_sq(x.data(), n, d, mu.as_ref(), cov.as_ref(), md2.as_mut_ref(), sa)) {
                const f64 c2 = slice_median(md2.as_ref(), sa) / q50;
                if (c2 > 0.0) {
                    for (usize i = 0; i < d * d; ++i) cov[i] *= c2;
                }
            }
        }
    } else {
        Array<usize> keep(n, 0, sa);
        for (usize i = 0; i < n; ++i) keep[i] = i;
        mean_cov_subset(x.data(), n, d, keep.as_ref(), mu, cov, sa);

        const usize h = min<usize>(n, as<usize>(keel::ceil((1.0 - opts.outlier_fraction) * as<f64>(n))));
        Array<usize> prev_keep(sa);
        Array<Pair<f64, usize>> pairs(n, Pair<f64, usize>{0.0, 0}, sa);
        Array<usize> new_keep(h, 0, sa);

        for (i32 it = 0; it < 30; ++it) {
            if (!compute_mahal_sq(x.data(), n, d, mu.as_ref(), cov.as_ref(), md2.as_mut_ref(), sa)) {
                break;
            }
            for (usize i = 0; i < n; ++i) pairs[i] = {md2[i], i};
            if (h < n) nth_element(pairs.begin(), pairs.begin() + h, pairs.end());
            for (usize i = 0; i < h; ++i) new_keep[i] = pairs[i].second;
            sort(new_keep.begin(), new_keep.end());
            if (new_keep.size() == prev_keep.size() &&
                equal(new_keep.begin(), new_keep.end(), prev_keep.begin())) {
                break;
            }
            prev_keep.assign(new_keep.as_ref());
            mean_cov_subset(x.data(), n, d, prev_keep.as_ref(), mu, cov, sa);
        }

        const f64 h_ratio = as<f64>(h) / as<f64>(n);
        const f64 q = chi2_inv(h_ratio, as<f64>(d));
        const f64 f_dp2 = chi2_cdf(q, as<f64>(d + 2));
        const f64 scale = (f_dp2 > 0.0) ? (h_ratio / f_dp2) : 1.0;
        for (usize i = 0; i < d * d; ++i) cov[i] *= scale;
    }

    for (usize i = 0; i < d; ++i) {
        for (usize j = 0; j < d; ++j) out_sigma(i, j) = cov[i * d + j];
    }
    copy_n(mu.data(), d, out_mu.data());

    if (!out_mah.empty() || !out_outliers.empty()) {
        if (!compute_mahal_sq(x.data(), n, d, mu.as_ref(), cov.as_ref(), md2.as_mut_ref(), sa)) {
            fill(md2.begin(), md2.end(), 0.0);
        }
        const f64 thresh = chi2_inv(0.975, as<f64>(d));
        for (usize i = 0; i < n; ++i) {
            if (!out_mah.empty()) out_mah[i] = keel::sqrt(max(0.0, md2[i]));
            if (!out_outliers.empty()) out_outliers[i] = (md2[i] > thresh) ? u8{1} : u8{0};
        }
    }
    return Error::ok();
}

Error robustcov(MatRef<f64> x, MutMatRef<f64> out_sigma, MutArrayRef<f64> out_mu,
                Allocator* alloc) {
    return robustcov_ex(x, RobustCovOptions{}, out_sigma, out_mu, {}, {}, alloc);
}

// ============================================================================
// Partial Correlation (partialcorri) & Canonical Correlation (canoncorr)
// ============================================================================

namespace {

f64 centered_ss(const f64* x, usize m) noexcept {
    if (m == 0) return 0.0;
    f64 mx = 0.0;
    for (usize k = 0; k < m; ++k) mx += x[k];
    mx /= as<f64>(m);
    f64 ss = 0.0;
    for (usize k = 0; k < m; ++k) {
        const f64 d = x[k] - mx;
        ss += d * d;
    }
    return ss;
}

f64 pearson_on_residuals(const f64* a, const f64* b, usize m, f64 orig_saa, f64 orig_sbb,
                         usize p_ctrl) noexcept {
    if (m == 0) return Limits<f64>::quiet_nan();
    f64 ma = 0.0;
    f64 mb = 0.0;
    for (usize k = 0; k < m; ++k) {
        ma += a[k];
        mb += b[k];
    }
    ma /= as<f64>(m);
    mb /= as<f64>(m);
    f64 sab = 0.0;
    f64 saa = 0.0;
    f64 sbb = 0.0;
    for (usize k = 0; k < m; ++k) {
        const f64 da = a[k] - ma;
        const f64 db = b[k] - mb;
        sab += da * db;
        saa += da * da;
        sbb += db * db;
    }
    const f64 tol_rel = as<f64>(max(m, p_ctrl)) * 64.0 * Limits<f64>::kEpsilon;
    const f64 tol2 = tol_rel * tol_rel;
    if (orig_saa <= 0.0 || orig_sbb <= 0.0 || saa <= tol2 * orig_saa || sbb <= tol2 * orig_sbb) {
        return Limits<f64>::quiet_nan();
    }
    return clamp(sab / keel::sqrt(saa * sbb), -1.0, 1.0);
}

} // namespace

Error partialcorri(MatRef<f64> x, MatRef<f64> y, MatRef<f64> z, MutMatRef<f64> out_r,
                   Allocator* alloc) {
    if (x.empty() || y.empty()) {
        return out_r.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = x.rows();
    const usize px = x.cols();
    const usize py = y.cols();
    const usize pz = z.empty() ? 0u : z.cols();
    if (y.rows() != n || (!z.empty() && z.rows() != n) || out_r.rows() != px ||
        out_r.cols() != py) {
        return Error{ErrorCode::InvalidArgument};
    }
    ArenaTemp scratch = get_scratch(alloc);
    const usize p_ctrl = 1u + (px > 0 ? px - 1u : 0u) + pz;
    Array<f64> c_mat(n * p_ctrl, 0.0, scratch.allocator());
    Array<f64> mm(p_ctrl * p_ctrl, 0.0, scratch.allocator());
    Array<f64> y_res(n, 0.0, scratch.allocator());
    Array<f64> x_res(n, 0.0, scratch.allocator());

    for (usize j = 0; j < px; ++j) {
        fill(c_mat.begin(), c_mat.end(), 0.0);
        for (usize k = 0; k < n; ++k) {
            c_mat[k] = 1.0;
        }
        usize cidx = 1;
        for (usize jj = 0; jj < px; ++jj) {
            if (jj == j) {
                continue;
            }
            for (usize k = 0; k < n; ++k) {
                c_mat[cidx * n + k] = x(k, jj);
            }
            ++cidx;
        }
        for (usize jz = 0; jz < pz; ++jz) {
            for (usize k = 0; k < n; ++k) {
                c_mat[cidx * n + k] = z(k, jz);
            }
            ++cidx;
        }

        for (usize a = 0; a < p_ctrl; ++a) {
            for (usize b = 0; b < p_ctrl; ++b) {
                f64 s = 0.0;
                for (usize k = 0; k < n; ++k) {
                    s += c_mat[a * n + k] * c_mat[b * n + k];
                }
                mm[a * p_ctrl + b] = s;
            }
        }

        residualise_col(c_mat.data(), n, p_ctrl, mm.data(), x.data() + j * n, x_res.data(),
                        scratch.allocator());
        const f64 orig_sx = centered_ss(x.data() + j * n, n);
        for (usize i = 0; i < py; ++i) {
            residualise_col(c_mat.data(), n, p_ctrl, mm.data(), y.data() + i * n, y_res.data(),
                            scratch.allocator());
            const f64 orig_sy = centered_ss(y.data() + i * n, n);
            out_r(j, i) = pearson_on_residuals(x_res.data(), y_res.data(), n, orig_sx, orig_sy, p_ctrl);
        }
    }
    return Error::ok();
}

Error partialcorr_xyz(MatRef<f64> x, MatRef<f64> y, MatRef<f64> z, MutMatRef<f64> out_r,
                      Allocator* alloc) {
    const usize m = x.rows();
    const usize px = x.cols();
    const usize py = y.cols();
    const usize pz = z.empty() ? 0u : z.cols();
    if (y.rows() != m || (!z.empty() && z.rows() != m) || out_r.rows() != px ||
        out_r.cols() != py) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (px == 0 || py == 0) return Error::ok();
    if (m == 0) {
        for (usize j = 0; j < py; ++j)
            for (usize i = 0; i < px; ++i)
                out_r(i, j) = Limits<f64>::quiet_nan();
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    const usize pz1 = pz + 1u;
    Array<f64> zf(m * pz1, 0.0, sa);
    for (usize i = 0; i < m; ++i) zf[i] = 1.0;
    for (usize j = 0; j < pz; ++j) {
        for (usize i = 0; i < m; ++i) {
            zf[i + (j + 1u) * m] = z(i, j);
        }
    }

    Array<f64> mm(pz1 * pz1, 0.0, sa);
    for (usize i = 0; i < pz1; ++i) {
        for (usize j = 0; j < pz1; ++j) {
            f64 s = 0.0;
            for (usize k = 0; k < m; ++k) {
                s += zf[k + i * m] * zf[k + j * m];
            }
            mm[i + j * pz1] = s;
        }
    }

    Array<f64> x_res(m * px, 0.0, sa);
    Array<f64> y_res(m * py, 0.0, sa);
    Array<f64> orig_sx(px, 0.0, sa);
    Array<f64> orig_sy(py, 0.0, sa);
    for (usize col = 0; col < px; ++col) {
        orig_sx[col] = centered_ss(x.data() + col * m, m);
        residualise_col(zf.data(), m, pz1, mm.data(), x.data() + col * m,
                        x_res.data() + col * m, sa);
    }
    for (usize col = 0; col < py; ++col) {
        orig_sy[col] = centered_ss(y.data() + col * m, m);
        residualise_col(zf.data(), m, pz1, mm.data(), y.data() + col * m,
                        y_res.data() + col * m, sa);
    }
    for (usize j = 0; j < py; ++j) {
        for (usize i = 0; i < px; ++i) {
            out_r(i, j) = pearson_on_residuals(x_res.data() + i * m, y_res.data() + j * m, m,
                                               orig_sx[i], orig_sy[j], pz1);
        }
    }
    return Error::ok();
}

Error partialcorr_xx(MatRef<f64> x, MutMatRef<f64> out_r, Allocator* alloc) {
    const usize m = x.rows();
    const usize p = x.cols();
    if (out_r.rows() != p || out_r.cols() != p) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize j = 0; j < p; ++j) {
        for (usize i = 0; i < p; ++i) {
            out_r(i, j) = (i == j) ? 1.0 : 0.0;
        }
    }
    if (p < 2 || m < 2) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> orig_s(p, 0.0, sa);
    for (usize i = 0; i < p; ++i) orig_s[i] = centered_ss(x.data() + i * m, m);

    // Check diagonal collinearity: regress x(:,i) on intercept + all other columns.
    {
        const usize p_all = p;
        Array<f64> c_all(m * p_all, 0.0, sa);
        Array<f64> mm_all(p_all * p_all, 0.0, sa);
        Array<f64> ri_all(m, 0.0, sa);
        for (usize i = 0; i < p; ++i) {
            for (usize k = 0; k < m; ++k) c_all[k] = 1.0;
            usize cidx = 1u;
            for (usize k = 0; k < p; ++k) {
                if (k == i) continue;
                for (usize r = 0; r < m; ++r) c_all[r + cidx * m] = x(r, k);
                ++cidx;
            }
            fill(mm_all.begin(), mm_all.end(), 0.0);
            for (usize a = 0; a < p_all; ++a) {
                for (usize b = 0; b < p_all; ++b) {
                    f64 s = 0.0;
                    for (usize k = 0; k < m; ++k) s += c_all[k + a * m] * c_all[k + b * m];
                    mm_all[a + b * p_all] = s;
                }
            }
            residualise_col(c_all.data(), m, p_all, mm_all.data(), x.data() + i * m, ri_all.data(), sa);
            const f64 vdiag = pearson_on_residuals(ri_all.data(), ri_all.data(), m, orig_s[i], orig_s[i], p_all);
            out_r(i, i) = is_nan(vdiag) ? Limits<f64>::quiet_nan() : 1.0;
        }
    }

    const usize pc = p - 1u;
    Array<f64> c_mat(m * pc, 0.0, sa);
    Array<f64> mm(pc * pc, 0.0, sa);
    Array<f64> ri(m, 0.0, sa);
    Array<f64> rj(m, 0.0, sa);

    for (usize i = 0; i < p; ++i) {
        for (usize j = i + 1u; j < p; ++j) {
            fill(c_mat.begin(), c_mat.end(), 0.0);
            for (usize k = 0; k < m; ++k) c_mat[k] = 1.0;
            usize cidx = 1u;
            for (usize k = 0; k < p; ++k) {
                if (k == i || k == j) continue;
                for (usize r = 0; r < m; ++r) {
                    c_mat[r + cidx * m] = x(r, k);
                }
                ++cidx;
            }
            fill(mm.begin(), mm.end(), 0.0);
            for (usize a = 0; a < pc; ++a) {
                for (usize b = 0; b < pc; ++b) {
                    f64 s = 0.0;
                    for (usize k = 0; k < m; ++k) {
                        s += c_mat[k + a * m] * c_mat[k + b * m];
                    }
                    mm[a + b * pc] = s;
                }
            }
            residualise_col(c_mat.data(), m, pc, mm.data(), x.data() + i * m, ri.data(), sa);
            residualise_col(c_mat.data(), m, pc, mm.data(), x.data() + j * m, rj.data(), sa);
            const f64 rij = pearson_on_residuals(ri.data(), rj.data(), m, orig_s[i], orig_s[j], pc);
            out_r(i, j) = rij;
            out_r(j, i) = rij;
        }
    }
    return Error::ok();
}

usize centered_rank(MatRef<f64> z, Allocator* alloc) {
    const usize m = z.rows();
    const usize pz = z.cols();
    if (m < 2 || pz == 0) return 0u;
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> a(m * pz, 0.0, sa);
    f64 max_norm = 0.0;
    for (usize j = 0; j < pz; ++j) {
        f64 mean_v = 0.0;
        for (usize i = 0; i < m; ++i) mean_v += z(i, j);
        mean_v /= as<f64>(m);
        f64 col_norm2 = 0.0;
        for (usize i = 0; i < m; ++i) {
            const f64 d = z(i, j) - mean_v;
            a[i + j * m] = d;
            col_norm2 += d * d;
        }
        max_norm = max(max_norm, keel::sqrt(col_norm2));
    }
    if (max_norm == 0.0) return 0u;
    const f64 tol = as<f64>(max(m, pz)) * Limits<f64>::kEpsilon * max_norm;
    usize rnk = 0u;
    Array<u8> used(pz, u8{0}, sa);
    const usize limit = min(m, pz);
    for (usize step = 0; step < limit; ++step) {
        usize best_col = 0u;
        f64 best_norm = -1.0;
        for (usize j = 0; j < pz; ++j) {
            if (used[j]) continue;
            f64 s = 0.0;
            for (usize i = 0; i < m; ++i) s += a[i + j * m] * a[i + j * m];
            const f64 nrm = keel::sqrt(s);
            if (nrm > best_norm) {
                best_norm = nrm;
                best_col = j;
            }
        }
        if (best_norm <= tol) break;
        used[best_col] = 1u;
        ++rnk;
        for (usize i = 0; i < m; ++i) a[i + best_col * m] /= best_norm;
        for (usize j = 0; j < pz; ++j) {
            if (used[j]) continue;
            f64 dot = 0.0;
            for (usize i = 0; i < m; ++i) dot += a[i + best_col * m] * a[i + j * m];
            for (usize i = 0; i < m; ++i) a[i + j * m] -= dot * a[i + best_col * m];
        }
    }
    return rnk;
}

Error corr_xy_matrix(MatRef<f64> x, MatRef<f64> y, MutMatRef<f64> out_r, Allocator* alloc) {
    const usize n = x.rows();
    const usize p = x.cols();
    const usize q = y.cols();
    if (y.rows() != n || out_r.rows() != p || out_r.cols() != q) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (p == 0 || q == 0) return Error::ok();
    if (n == 0) {
        for (usize j = 0; j < q; ++j)
            for (usize i = 0; i < p; ++i)
                out_r(i, j) = Limits<f64>::quiet_nan();
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> mx(p, 0.0, sa);
    Array<f64> my(q, 0.0, sa);
    Array<f64> nrm_x(p, 0.0, sa);
    Array<f64> nrm_y(q, 0.0, sa);
    for (usize i = 0; i < p; ++i) {
        f64 s = 0.0;
        for (usize r = 0; r < n; ++r) s += x(r, i);
        mx[i] = s / as<f64>(n);
    }
    for (usize j = 0; j < q; ++j) {
        f64 s = 0.0;
        for (usize r = 0; r < n; ++r) s += y(r, j);
        my[j] = s / as<f64>(n);
    }
    for (usize i = 0; i < p; ++i) {
        f64 ss = 0.0;
        for (usize r = 0; r < n; ++r) {
            const f64 d = x(r, i) - mx[i];
            ss += d * d;
        }
        nrm_x[i] = keel::sqrt(ss);
    }
    for (usize j = 0; j < q; ++j) {
        f64 ss = 0.0;
        for (usize r = 0; r < n; ++r) {
            const f64 d = y(r, j) - my[j];
            ss += d * d;
        }
        nrm_y[j] = keel::sqrt(ss);
    }
    for (usize j = 0; j < q; ++j) {
        for (usize i = 0; i < p; ++i) {
            f64 s = 0.0;
            for (usize r = 0; r < n; ++r) {
                s += (x(r, i) - mx[i]) * (y(r, j) - my[j]);
            }
            const f64 denom = nrm_x[i] * nrm_y[j];
            out_r(i, j) = (denom > 0.0) ? (s / denom) : Limits<f64>::quiet_nan();
        }
    }
    return Error::ok();
}

Error canoncorr_ex(MatRef<f64> x, MatRef<f64> y, MutMatRef<f64> out_a, MutMatRef<f64> out_b,
                    MutArrayRef<f64> out_r, MutMatRef<f64> out_u, MutMatRef<f64> out_v,
                    CanonCorrStats* out_stats, Allocator* alloc) {
    const usize n = x.rows();
    const usize p = x.cols();
    const usize q = y.cols();
    if (p == 0 || q == 0 || y.rows() != n || n < p + q) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize k = min(p, q);
    if (out_a.rows() != p || out_a.cols() != k || out_b.rows() != q || out_b.cols() != k ||
        out_r.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_u.empty() && (out_u.rows() != n || out_u.cols() != k)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_v.empty() && (out_v.rows() != n || out_v.cols() != k)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> xc(n * p, 0.0, scratch.allocator());
    Array<f64> yc(n * q, 0.0, scratch.allocator());
    for (usize j = 0; j < p; ++j) {
        f64 m = 0.0;
        for (usize i = 0; i < n; ++i) {
            m += x(i, j);
        }
        m /= as<f64>(n);
        for (usize i = 0; i < n; ++i) {
            xc[j * n + i] = x(i, j) - m;
        }
    }
    for (usize j = 0; j < q; ++j) {
        f64 m = 0.0;
        for (usize i = 0; i < n; ++i) {
            m += y(i, j);
        }
        m /= as<f64>(n);
        for (usize i = 0; i < n; ++i) {
            yc[j * n + i] = y(i, j) - m;
        }
    }

    Array<f64> qx(n * n, 0.0, scratch.allocator());
    Array<f64> rx(n * p, 0.0, scratch.allocator());
    Array<f64> qy(n * n, 0.0, scratch.allocator());
    Array<f64> ry(n * q, 0.0, scratch.allocator());
    KEEL_TRY(linalg::qr_householder(MatRef<f64>(xc.as_ref(), n, p),
                                    MutMatRef<f64>(qx.as_mut_ref(), n, n),
                                    MutMatRef<f64>(rx.as_mut_ref(), n, p), scratch.allocator()));
    KEEL_TRY(linalg::qr_householder(MatRef<f64>(yc.as_ref(), n, q),
                                    MutMatRef<f64>(qy.as_mut_ref(), n, n),
                                    MutMatRef<f64>(ry.as_mut_ref(), n, q), scratch.allocator()));

    // M = QX(:, 0:p)' * QY(:, 0:q), size p x q col-major.
    Array<f64> m_mat(p * q, 0.0, scratch.allocator());
    for (usize a = 0; a < p; ++a) {
        for (usize b = 0; b < q; ++b) {
            f64 s = 0.0;
            for (usize i = 0; i < n; ++i) {
                s += qx[a * n + i] * qy[b * n + i];
            }
            m_mat[b * p + a] = s;
        }
    }

    Array<f64> u(p * p, 0.0, scratch.allocator());
    Array<f64> sval(k, 0.0, scratch.allocator());
    Array<f64> v(q * q, 0.0, scratch.allocator());
    KEEL_TRY(linalg::svd_full(MatRef<f64>(m_mat.as_ref(), p, q),
                              MutMatRef<f64>(u.as_mut_ref(), p, p), sval.as_mut_ref(),
                              MutMatRef<f64>(v.as_mut_ref(), q, q), scratch.allocator()));

    auto solve_upper = [](const f64* r_mat, usize r_rows, const f64* rhs, usize dim, usize cols,
                          f64* out_mat) noexcept {
        for (usize col = 0; col < cols; ++col) {
            for (usize i = dim; i-- > 0;) {
                f64 s = rhs[col * dim + i];
                for (usize j = i + 1; j < dim; ++j) {
                    s -= r_mat[j * r_rows + i] * out_mat[col * dim + j];
                }
                const f64 diag = r_mat[i * r_rows + i];
                out_mat[col * dim + i] = (keel::abs(diag) > 0.0) ? (s / diag) : 0.0;
            }
        }
    };

    solve_upper(rx.data(), n, u.data(), p, k, out_a.data());
    solve_upper(ry.data(), n, v.data(), q, k, out_b.data());
    // Scale canonical coefficients by sqrt(n - 1) so canonical variates U = Xc*A, V = Yc*B
    // have unit sample variance (cov(U) = I, cov(V) = I).
    const f64 scale = keel::sqrt(as<f64>(n - 1));
    for (usize i = 0; i < p * k; ++i) {
        out_a.data()[i] *= scale;
    }
    for (usize i = 0; i < q * k; ++i) {
        out_b.data()[i] *= scale;
    }
    for (usize i = 0; i < k; ++i) {
        out_r[i] = min(1.0, max(0.0, sval[i]));
    }
    if (!out_u.empty()) {
        for (usize col = 0; col < k; ++col) {
            for (usize row = 0; row < n; ++row) {
                f64 s = 0.0;
                for (usize j = 0; j < p; ++j) s += xc[j * n + row] * out_a(j, col);
                out_u(row, col) = s;
            }
        }
    }
    if (!out_v.empty()) {
        for (usize col = 0; col < k; ++col) {
            for (usize row = 0; row < n; ++row) {
                f64 s = 0.0;
                for (usize j = 0; j < q; ++j) s += yc[j * n + row] * out_b(j, col);
                out_v(row, col) = s;
            }
        }
    }
    if (out_stats != nullptr) {
        out_stats->wilks.resize(k);
        out_stats->df1.resize(k);
        out_stats->df2.resize(k);
        out_stats->f_stat.resize(k);
        out_stats->p_f.resize(k);
        out_stats->chisq.resize(k);
        out_stats->p_chisq.resize(k);
        out_stats->dfe.resize(k);
        out_stats->p.resize(k);

        const f64 m_base = as<f64>(n - 1u) - 0.5 * as<f64>(p + q + 1u);
        f64 lb_adj = 0.0;
        for (usize i = 0; i < k; ++i) {
            const usize pi = p - i;
            const usize qi = q - i;
            const f64 df1 = as<f64>(pi * qi);
            f64 lam = 1.0;
            for (usize j = i; j < k; ++j) {
                const f64 rj = out_r[j];
                lam *= max(0.0, 1.0 - rj * rj);
            }
            const f64 p2q2 = as<f64>(pi * pi + qi * qi);
            const f64 s_rao = (p2q2 > 5.0)
                ? keel::sqrt((as<f64>(pi * pi * qi * qi) - 4.0) / (p2q2 - 5.0))
                : 1.0;
            const f64 df2 = m_base * s_rao - 0.5 * df1 + 1.0;
            const f64 lam1s = (lam > 0.0) ? keel::pow(lam, 1.0 / s_rao) : 0.0;
            const f64 f_val = (lam1s > 0.0 && df1 > 0.0 && df2 > 0.0)
                ? (((1.0 - lam1s) / lam1s) * (df2 / df1))
                : Limits<f64>::infinity();
            const f64 pf = (df1 > 0.0 && df2 > 0.0) ? clamp(1.0 - f_cdf(f_val, df1, df2), 0.0, 1.0) : 1.0;

            const f64 m_lb = m_base + lb_adj;
            const f64 chi = (lam > 0.0) ? max(0.0, -m_lb * keel::log(lam)) : Limits<f64>::infinity();
            const f64 pc = (df1 > 0.0) ? clamp(1.0 - chi2_cdf(chi, df1), 0.0, 1.0) : 1.0;
            if (out_r[i] > 0.0) {
                lb_adj += 1.0 / (out_r[i] * out_r[i]) - 1.0;
            }

            out_stats->wilks[i] = lam;
            out_stats->df1[i] = df1;
            out_stats->df2[i] = df2;
            out_stats->f_stat[i] = f_val;
            out_stats->p_f[i] = pf;
            out_stats->chisq[i] = chi;
            out_stats->p_chisq[i] = pc;
            out_stats->dfe[i] = df1;
            out_stats->p[i] = pc;
        }
    }
    return Error::ok();
}

Error canoncorr(MatRef<f64> x, MatRef<f64> y, MutMatRef<f64> out_a, MutMatRef<f64> out_b,
                MutArrayRef<f64> out_r, Allocator* alloc) {
    return canoncorr_ex(x, y, out_a, out_b, out_r, {}, {}, nullptr, alloc);
}

// ============================================================================
// Studentized Range Distribution & Multiple Comparisons
// ============================================================================

f64 studentized_range_cdf(f64 q, usize k, f64 df) noexcept {
    if (is_nan(q) || is_nan(df) || !(df > 0.0) || k < 2) {
        return Limits<f64>::quiet_nan();
    }
    if (q <= 0.0) {
        return 0.0;
    }
    if (is_inf(q)) {
        return 1.0;
    }
    if (is_inf(df) || df > 1e5) {
        return normal_range_cdf(q, k);
    }

    const f64 half_df = 0.5 * df;
    const f64 log_const = 0.6931471805599453094172 + half_df * keel::log(half_df) - keel::lgamma(half_df);
    auto integrand = [&](f64 u) noexcept -> f64 {
        if (u <= 0.0) {
            return 0.0;
        }
        const f64 lp = log_const + (df - 1.0) * keel::log(u) - half_df * u * u;
        if (lp < -700.0) {
            return 0.0;
        }
        return keel::exp(lp) * normal_range_cdf(q * u, k);
    };
    auto quad16 = [&](f64 a, f64 b) noexcept -> f64 {
        if (b <= a) {
            return 0.0;
        }
        const f64 mid = 0.5 * (a + b);
        const f64 half = 0.5 * (b - a);
        f64 s = 0.0;
        for (i32 i = 0; i < 8; ++i) {
            const f64 dx = half * kGl16X[i];
            s += kGl16W[i] * (integrand(mid - dx) + integrand(mid + dx));
        }
        return s * half;
    };
    const f64 spread = 12.0 / keel::sqrt(max(0.5, df));
    const f64 u_min = max(1e-7, 1.0 - spread);
    const f64 u_max = 1.0 + spread;
    f64 total = 0.0;
    const i32 panels = 16;
    const f64 step_lo = (1.0 - u_min) / as<f64>(panels);
    const f64 step_hi = (u_max - 1.0) / as<f64>(panels);
    for (i32 p = 0; p < panels; ++p) {
        total += quad16(u_min + as<f64>(p) * step_lo, u_min + as<f64>(p + 1) * step_lo);
        total += quad16(1.0 + as<f64>(p) * step_hi, 1.0 + as<f64>(p + 1) * step_hi);
    }
    return min(1.0, max(0.0, total));
}

f64 studentized_range_sf(f64 q, usize k, f64 df) noexcept {
    if (is_nan(q) || is_nan(df) || !(df > 0.0) || k < 2) {
        return Limits<f64>::quiet_nan();
    }
    if (q <= 0.0) {
        return 1.0;
    }
    if (is_inf(q)) {
        return 0.0;
    }
    if (is_inf(df) || df > 1e5) {
        return normal_range_sf(q, k);
    }
    const f64 half_df = 0.5 * df;
    const f64 log_const = 0.6931471805599453094172 + half_df * keel::log(half_df) - keel::lgamma(half_df);
    auto integrand = [&](f64 u) noexcept -> f64 {
        if (u <= 0.0) {
            return 0.0;
        }
        const f64 lp = log_const + (df - 1.0) * keel::log(u) - half_df * u * u;
        if (lp < -700.0) {
            return 0.0;
        }
        return keel::exp(lp) * normal_range_sf(q * u, k);
    };
    auto quad16 = [&](f64 a, f64 b) noexcept -> f64 {
        if (b <= a) {
            return 0.0;
        }
        const f64 mid = 0.5 * (a + b);
        const f64 half = 0.5 * (b - a);
        f64 s = 0.0;
        for (i32 i = 0; i < 8; ++i) {
            const f64 dx = half * kGl16X[i];
            s += kGl16W[i] * (integrand(mid - dx) + integrand(mid + dx));
        }
        return s * half;
    };
    const f64 spread = 12.0 / keel::sqrt(max(0.5, df));
    const f64 u_min = max(1e-7, 1.0 - spread);
    const f64 u_max = 1.0 + spread;
    f64 total = 0.0;
    const i32 panels = 16;
    const f64 step_lo = (1.0 - u_min) / as<f64>(panels);
    const f64 step_hi = (u_max - 1.0) / as<f64>(panels);
    for (i32 p = 0; p < panels; ++p) {
        total += quad16(u_min + as<f64>(p) * step_lo, u_min + as<f64>(p + 1) * step_lo);
        total += quad16(1.0 + as<f64>(p) * step_hi, 1.0 + as<f64>(p + 1) * step_hi);
    }
    return min(1.0, max(0.0, total));
}

f64 studentized_range_inv(f64 p, usize k, f64 df) noexcept {
    if (is_nan(p) || p < 0.0 || p > 1.0 || is_nan(df) || !(df > 0.0) || k < 2) {
        return Limits<f64>::quiet_nan();
    }
    if (p == 0.0) {
        return 0.0;
    }
    if (p == 1.0) {
        return Limits<f64>::infinity();
    }
    f64 lo = 0.0;
    f64 hi = 4.0;
    while (studentized_range_cdf(hi, k, df) < p && hi < 1e6) {
        lo = hi;
        hi *= 2.0;
    }
    for (i32 iter = 0; iter < 80; ++iter) {
        const f64 mid = 0.5 * (lo + hi);
        if (studentized_range_cdf(mid, k, df) < p) {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo <= 1e-14 * max(1.0, mid)) {
            break;
        }
    }
    return 0.5 * (lo + hi);
}

Error multcompare(ArrayRef<f64> means, ArrayRef<f64> counts, f64 s, f64 df, f64 alpha,
                  McCorrection ctype, MutMatRef<f64> out) noexcept {
    const usize k = means.size();
    if (k < 2 || counts.size() < k || !(s >= 0.0) || !is_finite(s) || !(df > 0.0) ||
        !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < k; ++i) {
        if (!is_finite(means[i]) || !(counts[i] > 0.0) || !is_finite(counts[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    const usize n_pairs = k * (k - 1) / 2;
    if (out.rows() != n_pairs || out.cols() != 6u) {
        return Error{ErrorCode::InvalidArgument};
    }

    f64 t_crit = 0.0;
    if (ctype == McCorrection::TukeyKramer) {
        t_crit = studentized_range_inv(1.0 - alpha, k, df) * kInvSqrt2;
    } else if (ctype == McCorrection::Scheffe) {
        const f64 df1 = as<f64>(k - 1);
        t_crit = keel::sqrt(df1 * f_inv(1.0 - alpha, df1, df));
    } else {
        const f64 alpha_eff =
            (ctype == McCorrection::Bonferroni) ? (alpha / as<f64>(n_pairs)) : alpha;
        t_crit = t_inv(1.0 - 0.5 * alpha_eff, df);
    }

    usize row = 0;
    for (usize i = 0; i < k; ++i) {
        for (usize j = i + 1; j < k; ++j) {
            const f64 diff = means[i] - means[j];
            const f64 se = s * keel::sqrt(1.0 / counts[i] + 1.0 / counts[j]);
            const f64 half_ci = t_crit * se;
            const f64 t_stat = (se > 0.0) ? (diff / se) : 0.0;
            f64 p_val = 1.0;
            if (ctype == McCorrection::TukeyKramer) {
                const f64 q_stat = keel::abs(t_stat) * keel::sqrt(2.0);
                p_val = clamp(studentized_range_sf(q_stat, k, df), 0.0, 1.0);
            } else if (ctype == McCorrection::Scheffe) {
                const f64 df1 = as<f64>(k - 1);
                const f64 f_stat = (t_stat * t_stat) / df1;
                p_val = clamp(1.0 - f_cdf(f_stat, df1, df), 0.0, 1.0);
            } else {
                const f64 f_val = t_cdf(keel::abs(t_stat), df);
                p_val = min(1.0, max(0.0, 2.0 * (1.0 - f_val)));
                if (ctype == McCorrection::Bonferroni) {
                    p_val = min(1.0, p_val * as<f64>(n_pairs));
                }
            }
            out(row, 0) = as<f64>(i);
            out(row, 1) = as<f64>(j);
            out(row, 2) = diff - half_ci;
            out(row, 3) = diff;
            out(row, 4) = diff + half_ci;
            out(row, 5) = p_val;
            ++row;
        }
    }
    return Error::ok();
}

} // namespace stem::stats
