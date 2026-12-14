#include "stem/stats.h"

#include "keel/arena.h"
#include "keel/math.h"

using namespace keel;

namespace stem::stats {

namespace {

inline bool mul_overflows(usize a, usize b) noexcept {
    return a != 0u && b > Limits<usize>::kMax / a;
}

// Column-major Cholesky factorization M = L * L^T (lower-triangular L).
bool cholesky_col(const f64* M, f64* L, usize d) noexcept {
    for (usize i = 0; i < d * d; ++i) L[i] = 0.0;
    for (usize j = 0; j < d; ++j) {
        f64 s = M[j + j * d];
        for (usize k = 0; k < j; ++k) s -= L[j + k * d] * L[j + k * d];
        if (!(s > 0.0) || !is_finite(s)) return false;
        const f64 ljj = keel::sqrt(s);
        L[j + j * d] = ljj;
        for (usize i = j + 1; i < d; ++i) {
            f64 t = M[i + j * d];
            for (usize k = 0; k < j; ++k) t -= L[i + k * d] * L[j + k * d];
            L[i + j * d] = t / ljj;
        }
    }
    return true;
}

void fwd_solve_col(const f64* L, f64* z, const f64* b, usize d) noexcept {
    for (usize i = 0; i < d; ++i) {
        f64 s = b[i];
        for (usize k = 0; k < i; ++k) s -= L[i + k * d] * z[k];
        z[i] = s / L[i + i * d];
    }
}

void back_solve_col(const f64* L, f64* x, const f64* z, usize d) noexcept {
    for (usize i = d; i-- > 0;) {
        f64 s = z[i];
        for (usize k = i + 1; k < d; ++k) s -= L[k + i * d] * x[k];
        x[i] = s / L[i + i * d];
    }
}

// In-place Gaussian elimination with partial pivoting on row-major p x p M, length-p b.
bool gauss_solve_row(f64* M, f64* b, usize p) noexcept {
    for (usize k = 0; k < p; ++k) {
        usize piv = k;
        f64 pmax = keel::abs(M[k * p + k]);
        for (usize rr = k + 1; rr < p; ++rr) {
            const f64 v = keel::abs(M[rr * p + k]);
            if (v > pmax) {
                pmax = v;
                piv = rr;
            }
        }
        if (!(pmax > 0.0) || !is_finite(pmax)) return false;
        if (piv != k) {
            for (usize j = 0; j < p; ++j) keel::swap(M[k * p + j], M[piv * p + j]);
            keel::swap(b[k], b[piv]);
        }
        const f64 pv = M[k * p + k];
        for (usize rr = k + 1; rr < p; ++rr) {
            const f64 f = M[rr * p + k] / pv;
            for (usize j = k; j < p; ++j) M[rr * p + j] -= f * M[k * p + j];
            b[rr] -= f * b[k];
        }
    }
    for (usize k = p; k-- > 0;) {
        f64 s = b[k];
        for (usize j = k + 1; j < p; ++j) s -= M[k * p + j] * b[j];
        b[k] = s / M[k * p + k];
    }
    return true;
}

inline f64 sigmoid(f64 x) noexcept {
    if (x > 0.0) return 1.0 / (1.0 + keel::exp(-x));
    const f64 e = keel::exp(x);
    return e / (1.0 + e);
}

inline f64 inv_link(f64 e, GlmLink link) noexcept {
    switch (link) {
        case GlmLink::Identity:
            return e;
        case GlmLink::Logit:
            return sigmoid(e);
        case GlmLink::Log:
            return keel::exp(clamp(e, -500.0, 500.0));
        case GlmLink::Reciprocal: {
            const f64 r = (keel::abs(e) > 1e-300) ? e : ((e < 0.0) ? -1e-300 : 1e-300);
            return 1.0 / r;
        }
        case GlmLink::Probit:
            return norm_cdf(e, 0.0, 1.0);
        case GlmLink::ComplLogLog:
            return -keel::expm1(-keel::exp(clamp(e, -500.0, 500.0)));
        case GlmLink::LogLog:
            return keel::exp(-keel::exp(clamp(e, -500.0, 500.0)));
        case GlmLink::Power:
            return e;
    }
    return e;
}

inline f64 deta_dmu(f64 mu, GlmLink link) noexcept {
    return glm_deta_dmu(mu, link, 1.0);
}

template <typename InvLinkFn>
Error glmval_impl(ArrayRef<f64> beta, MatRef<f64> x, InvLinkFn&& inv_fn, const GlmValOptions& opts,
                  MatRef<f64> covb, MutArrayRef<f64> out_y, MutArrayRef<f64> out_dlo,
                  MutArrayRef<f64> out_dhi) {
    const usize rows = x.rows();
    const usize cols = x.cols();
    const usize want_coef = opts.has_constant ? (cols + 1u) : cols;
    const bool want_dlo = !out_dlo.empty();
    const bool want_dhi = !out_dhi.empty();
    const bool want_bounds = want_dlo || want_dhi;

    if (!opts.offset.empty() && opts.offset.size() != 1u && opts.offset.size() != rows) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!opts.binomial_size.empty() && opts.binomial_size.size() != 1u &&
        opts.binomial_size.size() != rows) {
        return Error{ErrorCode::InvalidArgument};
    }

    auto nv_at = [&](usize r) noexcept -> f64 {
        if (opts.binomial_size.empty()) return 1.0;
        return (opts.binomial_size.size() == 1u) ? opts.binomial_size[0] : opts.binomial_size[r];
    };
    auto off_at = [&](usize r) noexcept -> f64 {
        if (opts.offset.empty()) return 0.0;
        return (opts.offset.size() == 1u) ? opts.offset[0] : opts.offset[r];
    };

    if (beta.size() == 1u && !want_bounds && want_coef > 1u && out_y.size() == rows * want_coef) {
        if (rows == 0u) return Error::ok();
        for (usize j = 0u; j < want_coef; ++j) {
            for (usize r = 0u; r < rows; ++r) {
                const f64 xj =
                    (opts.has_constant && j == 0u) ? 1.0 : x(r, opts.has_constant ? (j - 1u) : j);
                out_y[r + j * rows] = nv_at(r) * inv_fn(beta[0] * xj + off_at(r));
            }
        }
        return Error::ok();
    }

    if (beta.size() != want_coef || out_y.size() != rows) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (want_bounds) {
        if ((want_dlo && out_dlo.size() != rows) || (want_dhi && out_dhi.size() != rows)) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (covb.rows() != want_coef || covb.cols() != want_coef) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (!(opts.confidence > 0.0 && opts.confidence < 1.0)) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    if (rows == 0u) return Error::ok();

    f64 crit = 0.0;
    if (want_bounds) {
        const f64 alpha = 1.0 - opts.confidence;
        const f64 p_df = as<f64>(want_coef);
        const bool use_t = opts.estdisp && is_finite(opts.dfe);
        if (!opts.simultaneous) {
            crit = use_t ? t_inv(1.0 - 0.5 * alpha, opts.dfe)
                         : norm_inv(1.0 - 0.5 * alpha, 0.0, 1.0);
        } else {
            crit = use_t ? keel::sqrt(p_df * f_inv(1.0 - alpha, p_df, opts.dfe))
                         : keel::sqrt(chi2_inv(1.0 - alpha, p_df));
        }
    }

    const usize coef_off = opts.has_constant ? 1u : 0u;
    for (usize r = 0u; r < rows; ++r) {
        f64 eta = (opts.has_constant ? beta[0] : 0.0) + off_at(r);
        for (usize j = 0u; j < cols; ++j) {
            eta += x(r, j) * beta[j + coef_off];
        }
        const f64 nv_r = nv_at(r);
        const f64 yh = nv_r * inv_fn(eta);
        out_y[r] = yh;

        if (want_bounds) {
            f64 var_eta = 0.0;
            for (usize j = 0u; j < want_coef; ++j) {
                const f64 xj = (opts.has_constant && j == 0u) ? 1.0 : x(r, j - coef_off);
                f64 row_acc = 0.0;
                for (usize k = 0u; k < want_coef; ++k) {
                    const f64 xk = (opts.has_constant && k == 0u) ? 1.0 : x(r, k - coef_off);
                    row_acc += covb(j, k) * xk;
                }
                var_eta += xj * row_acc;
            }
            const f64 se_eta = keel::sqrt(max(0.0, var_eta));
            const f64 y1 = nv_r * inv_fn(eta - crit * se_eta);
            const f64 y2 = nv_r * inv_fn(eta + crit * se_eta);
            if (want_dlo) out_dlo[r] = yh - min(y1, y2);
            if (want_dhi) out_dhi[r] = max(y1, y2) - yh;
        }
    }
    return Error::ok();
}

inline f64 variance_fn(f64 mu, GlmDist d) noexcept {
    switch (d) {
        case GlmDist::Normal:
            return 1.0;
        case GlmDist::Binomial: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            return m * (1.0 - m);
        }
        case GlmDist::Poisson:
            return max(mu, 1e-12);
        case GlmDist::Gamma: {
            const f64 m = max(mu, 1e-12);
            return m * m;
        }
        case GlmDist::InverseGaussian: {
            const f64 m = max(mu, 1e-12);
            return m * m * m;
        }
    }
    return 1.0;
}

inline f64 initial_mu(f64 yi, GlmDist d) noexcept {
    switch (d) {
        case GlmDist::Normal:
            return yi;
        case GlmDist::Binomial:
            return (clamp(yi, 0.0, 1.0) + 0.5) / 2.0;
        case GlmDist::Poisson:
            return max(yi + 0.1, 0.1);
        case GlmDist::Gamma:
        case GlmDist::InverseGaussian:
            return max(yi, 0.1);
    }
    return yi;
}

inline f64 dev_term(f64 y, f64 mu, GlmDist d) noexcept {
    switch (d) {
        case GlmDist::Normal: {
            const f64 r = y - mu;
            return r * r;
        }
        case GlmDist::Binomial: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            const f64 yy = clamp(y, 0.0, 1.0);
            f64 t = 0.0;
            if (yy > 0.0) t += yy * keel::log(yy / m);
            if (yy < 1.0) t += (1.0 - yy) * keel::log((1.0 - yy) / (1.0 - m));
            return 2.0 * t;
        }
        case GlmDist::Poisson: {
            const f64 m = max(mu, 1e-12);
            const f64 yy = max(y, 0.0);
            const f64 term_y = (yy > 0.0) ? (yy * keel::log(yy / m)) : 0.0;
            return 2.0 * (term_y - (yy - m));
        }
        case GlmDist::Gamma: {
            const f64 m = max(mu, 1e-12);
            const f64 yy = max(y, 1e-12);
            return 2.0 * (-keel::log(yy / m) + (yy - m) / m);
        }
        case GlmDist::InverseGaussian: {
            const f64 m = max(mu, 1e-12);
            const f64 yy = max(y, 1e-12);
            const f64 r = yy - m;
            return r * r / (yy * m * m);
        }
    }
    return 0.0;
}

inline GlmLink canonical_link(GlmDist d) noexcept {
    switch (d) {
        case GlmDist::Normal:
            return GlmLink::Identity;
        case GlmDist::Binomial:
            return GlmLink::Logit;
        case GlmDist::Poisson:
            return GlmLink::Log;
        case GlmDist::Gamma:
        case GlmDist::InverseGaussian:
            return GlmLink::Reciprocal;
    }
    return GlmLink::Identity;
}

Result<f64> lscov_impl(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> diag_weights,
                       MatRef<f64> full_cov_v, MutArrayRef<f64> out_x, MutArrayRef<f64> out_stdx,
                       MutMatRef<f64> out_s, Allocator* alloc) {
    const usize n = a.rows();
    const usize p = a.cols();
    if (n == 0 || p == 0 || mul_overflows(p, p) || b.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (out_x.size() != p || out_stdx.size() != p || out_s.rows() != p || out_s.cols() != p) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool full_cov = !full_cov_v.empty();
    const bool weighted = !diag_weights.empty();
    if (full_cov && (full_cov_v.rows() != n || full_cov_v.cols() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (weighted && diag_weights.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (weighted) {
        for (usize i = 0; i < n; ++i) {
            if (!(diag_weights[i] >= 0.0) || !is_finite(diag_weights[i])) {
                return Error{ErrorCode::InvalidArgument};
            }
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> xtwx(p * p, 0.0, sa);
    Array<f64> xtwy(p, 0.0, sa);
    Array<f64> a_tilde(sa);
    Array<f64> b_tilde(sa);

    if (full_cov) {
        if (mul_overflows(n, n)) return Error{ErrorCode::InvalidArgument};
        Array<f64> V(n * n, 0.0, sa);
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                const f64 vij = full_cov_v(i, j);
                const f64 vji = full_cov_v(j, i);
                if (!is_finite(vij) || keel::abs(vij - vji) > 1e-10 * (1.0 + keel::abs(vij))) {
                    return Error{ErrorCode::InvalidArgument};
                }
                V[i + j * n] = 0.5 * (vij + vji);
            }
        }
        Array<f64> lv(n * n, 0.0, sa);
        if (!cholesky_col(V.data(), lv.data(), n)) return Error{ErrorCode::InvalidArgument};

        a_tilde.resize(n * p, 0.0);
        b_tilde.resize(n, 0.0);
        Array<f64> col_in(n, 0.0, sa);
        for (usize j = 0; j < p; ++j) {
            for (usize i = 0; i < n; ++i) col_in[i] = a(i, j);
            fwd_solve_col(lv.data(), a_tilde.data() + j * n, col_in.data(), n);
        }
        for (usize i = 0; i < n; ++i) col_in[i] = b[i];
        fwd_solve_col(lv.data(), b_tilde.data(), col_in.data(), n);

        for (usize i = 0; i < n; ++i) {
            const f64 bi = b_tilde[i];
            for (usize j = 0; j < p; ++j) {
                const f64 xij = a_tilde[i + j * n];
                xtwy[j] += xij * bi;
                for (usize k = j; k < p; ++k) xtwx[k + j * p] += xij * a_tilde[i + k * n];
            }
        }
    } else {
        for (usize i = 0; i < n; ++i) {
            const f64 wii = weighted ? diag_weights[i] : 1.0;
            const f64 bi = b[i];
            for (usize j = 0; j < p; ++j) {
                const f64 xij = a(i, j);
                xtwy[j] += wii * xij * bi;
                for (usize k = j; k < p; ++k) xtwx[k + j * p] += wii * xij * a(i, k);
            }
        }
    }
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < j; ++k) xtwx[k + j * p] = xtwx[j + k * p];
    }

    Array<f64> L(p * p, 0.0, sa);
    if (!cholesky_col(xtwx.data(), L.data(), p)) return Error{ErrorCode::Singular};

    Array<f64> z(p, 0.0, sa);
    fwd_solve_col(L.data(), z.data(), xtwy.data(), p);
    back_solve_col(L.data(), out_x.data(), z.data(), p);

    f64 ssr_w = 0.0;
    if (full_cov) {
        for (usize i = 0; i < n; ++i) {
            f64 pred = 0.0;
            for (usize j = 0; j < p; ++j) pred += a_tilde[i + j * n] * out_x[j];
            const f64 ri = b_tilde[i] - pred;
            ssr_w += ri * ri;
        }
    } else {
        for (usize i = 0; i < n; ++i) {
            f64 pred = 0.0;
            for (usize j = 0; j < p; ++j) pred += a(i, j) * out_x[j];
            const f64 ri = b[i] - pred;
            const f64 wii = weighted ? diag_weights[i] : 1.0;
            ssr_w += wii * ri * ri;
        }
    }

    const f64 df_err = as<f64>(n) - as<f64>(p);
    const f64 out_mse = (df_err > 0.0) ? (ssr_w / df_err) : Limits<f64>::quiet_nan();

    Array<f64> ej(p, 0.0, sa);
    Array<f64> zj(p, 0.0, sa);
    Array<f64> mj(p, 0.0, sa);
    for (usize j = 0; j < p; ++j) {
        for (usize i = 0; i < p; ++i) ej[i] = 0.0;
        ej[j] = 1.0;
        fwd_solve_col(L.data(), zj.data(), ej.data(), p);
        back_solve_col(L.data(), mj.data(), zj.data(), p);
        for (usize i = 0; i < p; ++i) out_s(i, j) = out_mse * mj[i];
    }
    for (usize j = 0; j < p; ++j) {
        const f64 v = out_s(j, j);
        out_stdx[j] = is_nan(v) ? v : keel::sqrt(max(v, 0.0));
    }
    return out_mse;
}

} // namespace

Result<RegressStats> regress(MatRef<f64> x, ArrayRef<f64> y, f64 alpha, MutArrayRef<f64> out_beta,
                             MutMatRef<f64> out_bint, MutArrayRef<f64> out_r,
                             MutMatRef<f64> out_rint, Allocator* alloc) {
    const usize n = x.rows();
    const usize p = x.cols();
    if (n == 0 || p == 0 || !(alpha > 0.0 && alpha < 1.0) || mul_overflows(p, p) || y.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (out_beta.size() != p || out_bint.rows() != p || out_bint.cols() != 2 || out_r.size() != n ||
        out_rint.rows() != n || out_rint.cols() != 2) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> xtx(p * p, 0.0, sa);
    Array<f64> xty(p, 0.0, sa);
    for (usize j = 0; j < p; ++j) {
        for (usize i = 0; i < n; ++i) {
            const f64 xij = x(i, j);
            xty[j] += xij * y[i];
            for (usize k = j; k < p; ++k) {
                xtx[k + j * p] += xij * x(i, k);
            }
        }
    }
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < j; ++k) xtx[k + j * p] = xtx[j + k * p];
    }

    Array<f64> L(p * p, 0.0, sa);
    if (!cholesky_col(xtx.data(), L.data(), p)) return Error{ErrorCode::Singular};

    Array<f64> z(p, 0.0, sa);
    fwd_solve_col(L.data(), z.data(), xty.data(), p);
    back_solve_col(L.data(), out_beta.data(), z.data(), p);

    f64 ssr = 0.0;
    for (usize i = 0; i < n; ++i) {
        f64 pred = 0.0;
        for (usize j = 0; j < p; ++j) pred += x(i, j) * out_beta[j];
        const f64 ri = y[i] - pred;
        out_r[i] = ri;
        ssr += ri * ri;
    }

    const f64 nan_v = Limits<f64>::quiet_nan();
    const f64 df_err = as<f64>(n) - as<f64>(p);
    const f64 sigma2 = (df_err > 0.0) ? (ssr / df_err) : nan_v;

    Array<f64> inv_mat(p * p, 0.0, sa);
    Array<f64> inv_diag(p, 0.0, sa);
    {
        Array<f64> ej(p, 0.0, sa);
        Array<f64> zj(p, 0.0, sa);
        Array<f64> mj(p, 0.0, sa);
        for (usize j = 0; j < p; ++j) {
            for (usize i = 0; i < p; ++i) ej[i] = 0.0;
            ej[j] = 1.0;
            fwd_solve_col(L.data(), zj.data(), ej.data(), p);
            back_solve_col(L.data(), mj.data(), zj.data(), p);
            for (usize i = 0; i < p; ++i) inv_mat[i + j * p] = mj[i];
            inv_diag[j] = mj[j];
        }
    }

    const f64 tcrit = (df_err > 0.0) ? t_inv(1.0 - alpha / 2.0, df_err) : 0.0;
    for (usize j = 0; j < p; ++j) {
        const f64 se = (!is_nan(sigma2) && inv_diag[j] > 0.0) ? keel::sqrt(sigma2 * inv_diag[j]) : nan_v;
        out_bint(j, 0) = out_beta[j] - tcrit * se;
        out_bint(j, 1) = out_beta[j] + tcrit * se;
    }

    f64 y_mean = 0.0;
    for (usize i = 0; i < n; ++i) y_mean += y[i];
    y_mean /= as<f64>(n);
    f64 ss_tot = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = y[i] - y_mean;
        ss_tot += d * d;
    }
    const f64 r2 = (ss_tot > 0.0) ? (1.0 - ssr / ss_tot) : nan_v;
    const f64 df_model = as<f64>(p) - 1.0;
    f64 f_stat = nan_v;
    f64 p_f = nan_v;
    if (df_model > 0.0 && df_err > 0.0 && !is_nan(r2)) {
        if (ssr == 0.0 && ss_tot > 0.0) {
            f_stat = Limits<f64>::infinity();
            p_f = 0.0;
        } else if ((1.0 - r2) > 0.0) {
            f_stat = (r2 / df_model) / ((1.0 - r2) / df_err);
            p_f = max(0.0, 1.0 - f_cdf(f_stat, df_model, df_err));
        }
    }
    const RegressStats out_stats{r2, f_stat, p_f, sigma2};

    const f64 nu = df_err;
    const f64 rmse = (!is_nan(sigma2) && sigma2 > 0.0) ? keel::sqrt(sigma2) : 0.0;
    const f64 tcrit_r = (nu > 1.0) ? t_inv(1.0 - alpha / 2.0, nu - 1.0) : tcrit;
    constexpr f64 kEpsThresh = 1.4901161193847656e-08;
    for (usize i = 0; i < n; ++i) {
        f64 hii = 0.0;
        for (usize j = 0; j < p; ++j) {
            f64 row = 0.0;
            for (usize k = 0; k < p; ++k) row += inv_mat[j + k * p] * x(i, k);
            hii += x(i, j) * row;
        }
        const f64 one_minus_h = 1.0 - hii;
        f64 ser = 0.0;
        if (one_minus_h > kEpsThresh && is_finite(one_minus_h)) {
            if (nu > 1.0) {
                const f64 denom = (nu - 1.0) * one_minus_h;
                const f64 sigma_i =
                    keel::sqrt(max(0.0, (nu * sigma2 / (nu - 1.0)) - (out_r[i] * out_r[i]) / denom));
                ser = keel::sqrt(one_minus_h) * sigma_i;
            } else {
                ser = keel::sqrt(one_minus_h) * rmse;
            }
        }
        out_rint(i, 0) = out_r[i] - tcrit_r * ser;
        out_rint(i, 1) = out_r[i] + tcrit_r * ser;
    }

    return out_stats;
}

Result<f64> lscov(MatRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out_x,
                  MutArrayRef<f64> out_stdx, MutMatRef<f64> out_s, Allocator* alloc) {
    return lscov_impl(a, b, {}, {}, out_x, out_stdx, out_s, alloc);
}

Result<f64> lscov(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> weights, MutArrayRef<f64> out_x,
                  MutArrayRef<f64> out_stdx, MutMatRef<f64> out_s, Allocator* alloc) {
    return lscov_impl(a, b, weights, {}, out_x, out_stdx, out_s, alloc);
}

Result<f64> lscov(MatRef<f64> a, ArrayRef<f64> b, MatRef<f64> cov_v, MutArrayRef<f64> out_x,
                  MutArrayRef<f64> out_stdx, MutMatRef<f64> out_s, Allocator* alloc) {
    if (cov_v.empty()) return Error{ErrorCode::InvalidArgument};
    return lscov_impl(a, b, {}, cov_v, out_x, out_stdx, out_s, alloc);
}

Error ridge(MatRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> k_vals, bool scaled, MutMatRef<f64> out_b,
            Allocator* alloc) {
    const usize n = x.rows();
    const usize p = x.cols();
    const usize nk = k_vals.size();
    const usize out_rows = scaled ? p : (p + 1);
    if (n == 0 || p == 0 || nk == 0 || mul_overflows(p, p) || y.size() != n ||
        out_b.rows() != out_rows || out_b.cols() != nk) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < nk; ++i) {
        if (!(k_vals[i] >= 0.0) || !is_finite(k_vals[i])) return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    f64 y_mean = 0.0;
    for (usize i = 0; i < n; ++i) y_mean += y[i];
    y_mean /= as<f64>(n);
    Array<f64> yc(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) yc[i] = y[i] - y_mean;

    Array<f64> x_mean(p, 0.0, sa);
    Array<f64> x_std(p, 0.0, sa);
    Array<f64> xs(n * p, 0.0, sa);
    for (usize j = 0; j < p; ++j) {
        for (usize i = 0; i < n; ++i) x_mean[j] += x(i, j);
        x_mean[j] /= as<f64>(n);
        f64 sq = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 d = x(i, j) - x_mean[j];
            xs[i + j * n] = d;
            sq += d * d;
        }
        const f64 s = (n > 1) ? keel::sqrt(sq / as<f64>(n - 1)) : 1.0;
        x_std[j] = s;
        if (s > 0.0) {
            for (usize i = 0; i < n; ++i) xs[i + j * n] /= s;
        }
    }

    Array<f64> xtx(p * p, 0.0, sa);
    Array<f64> xty(p, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        const f64 yi = yc[i];
        for (usize j = 0; j < p; ++j) {
            const f64 xij = xs[i + j * n];
            xty[j] += xij * yi;
            for (usize kk = j; kk < p; ++kk) xtx[kk + j * p] += xij * xs[i + kk * n];
        }
    }
    for (usize j = 0; j < p; ++j) {
        for (usize kk = 0; kk < j; ++kk) xtx[kk + j * p] = xtx[j + kk * p];
    }

    Array<f64> M(p * p, 0.0, sa);
    Array<f64> L(p * p, 0.0, sa);
    Array<f64> beta(p, 0.0, sa);
    Array<f64> z(p, 0.0, sa);

    for (usize k_idx = 0; k_idx < nk; ++k_idx) {
        const f64 k = k_vals[k_idx];
        for (usize j = 0; j < p * p; ++j) M[j] = xtx[j];
        for (usize j = 0; j < p; ++j) M[j + j * p] += k;
        if (!cholesky_col(M.data(), L.data(), p)) return Error{ErrorCode::Singular};
        fwd_solve_col(L.data(), z.data(), xty.data(), p);
        back_solve_col(L.data(), beta.data(), z.data(), p);
        if (scaled) {
            for (usize j = 0; j < p; ++j) out_b(j, k_idx) = beta[j];
        } else {
            f64 intercept = y_mean;
            for (usize j = 0; j < p; ++j) {
                const f64 bj = (x_std[j] > 0.0) ? (beta[j] / x_std[j]) : 0.0;
                out_b(j + 1, k_idx) = bj;
                intercept -= bj * x_mean[j];
            }
            out_b(0, k_idx) = intercept;
        }
    }
    return Error::ok();
}

Result<GlmFitOut> glmfit_ex(MatRef<f64> x, ArrayRef<f64> y, GlmDist distr, GlmLink link,
                            const GlmFitOptions& opts, Allocator* alloc) {
    const usize n = y.size();
    const usize p_in = x.empty() ? 0u : x.cols();
    if (!x.empty() && x.rows() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!opts.binom_n.empty() && opts.binom_n.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!opts.weights.empty() && opts.weights.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!opts.offset.empty() && opts.offset.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize p = opts.add_constant ? (p_in + 1u) : p_in;
    if (n == 0 || p == 0 || mul_overflows(n, p) || mul_overflows(p, p) || n <= p) {
        return Error{ErrorCode::InvalidArgument};
    }

    if (link == GlmLink::Identity && distr != GlmDist::Normal) {
        link = canonical_link(distr);
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> y_prop(n, 0.0, sa);
    Array<f64> pw(n, 1.0, sa);
    for (usize i = 0; i < n; ++i) {
        const f64 uw = opts.weights.empty() ? 1.0 : opts.weights[i];
        if (!is_finite(uw) || uw < 0.0) return Error{ErrorCode::InvalidArgument};
        if (distr == GlmDist::Binomial && !opts.binom_n.empty()) {
            const f64 ni = opts.binom_n[i];
            if (!is_finite(ni) || ni <= 0.0 || y[i] < 0.0 || y[i] > ni) {
                return Error{ErrorCode::InvalidArgument};
            }
            y_prop[i] = y[i] / ni;
            pw[i] = uw * ni;
        } else {
            y_prop[i] = y[i];
            pw[i] = uw;
        }
    }

    Array<f64> xb(n * p, 0.0, sa);
    if (opts.add_constant) {
        for (usize i = 0; i < n; ++i) xb[i] = 1.0;
        for (usize j = 0; j < p_in; ++j) {
            for (usize i = 0; i < n; ++i) xb[(j + 1u) * n + i] = x(i, j);
        }
    } else {
        for (usize j = 0; j < p_in; ++j) {
            for (usize i = 0; i < n; ++i) xb[j * n + i] = x(i, j);
        }
    }

    auto off_at = [&](usize i) noexcept -> f64 {
        return opts.offset.empty() ? 0.0 : opts.offset[i];
    };

    Array<f64> mu(n, 0.0, sa);
    Array<f64> eta(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        mu[i] = initial_mu(y_prop[i], distr);
        switch (link) {
            case GlmLink::Identity:
                eta[i] = mu[i];
                break;
            case GlmLink::Logit: {
                const f64 m = clamp(mu[i], 1e-12, 1.0 - 1e-12);
                eta[i] = keel::log(m / (1.0 - m));
                break;
            }
            case GlmLink::Log:
                eta[i] = keel::log(max(mu[i], 1e-12));
                break;
            case GlmLink::Reciprocal:
                eta[i] = 1.0 / max(mu[i], 1e-12);
                break;
            case GlmLink::Probit: {
                const f64 m = clamp(mu[i], 1e-12, 1.0 - 1e-12);
                eta[i] = norm_inv(m, 0.0, 1.0);
                break;
            }
            case GlmLink::ComplLogLog: {
                const f64 m = clamp(mu[i], 1e-12, 1.0 - 1e-12);
                eta[i] = keel::log(-keel::log1p(-m));
                break;
            }
            case GlmLink::LogLog: {
                const f64 m = clamp(mu[i], 1e-12, 1.0 - 1e-12);
                eta[i] = keel::log(-keel::log(m));
                break;
            }
            case GlmLink::Power:
                eta[i] = mu[i];
                break;
        }
    }

    Array<f64> beta(p, 0.0, sa);
    Array<f64> beta_prev(p, 0.0, sa);
    Array<f64> z(n, 0.0, sa);
    Array<f64> w(n, 0.0, sa);
    Array<f64> M(p * p, 0.0, sa);
    Array<f64> b(p, 0.0, sa);

    constexpr i32 kMaxIter = 100;
    constexpr f64 kTol = 1e-8;
    for (i32 it = 0; it < kMaxIter; ++it) {
        for (usize i = 0; i < n; ++i) {
            const f64 de = deta_dmu(mu[i], link);
            const f64 v = variance_fn(mu[i], distr);
            w[i] = pw[i] / (v * de * de + 1e-30);
            z[i] = (eta[i] - off_at(i)) + (y_prop[i] - mu[i]) * de;
        }
        for (usize i = 0; i < p; ++i) {
            for (usize j = 0; j < p; ++j) {
                f64 s = 0.0;
                for (usize k = 0; k < n; ++k) s += xb[i * n + k] * w[k] * xb[j * n + k];
                M[i * p + j] = s;
            }
            f64 s = 0.0;
            for (usize k = 0; k < n; ++k) s += xb[i * n + k] * w[k] * z[k];
            b[i] = s;
        }
        if (!gauss_solve_row(M.data(), b.data(), p)) {
            if (it == 0) return Error{ErrorCode::Singular};
            break;
        }

        for (usize j = 0; j < p; ++j) {
            beta_prev[j] = beta[j];
            beta[j] = b[j];
        }
        for (usize i = 0; i < n; ++i) {
            f64 e = off_at(i);
            for (usize j = 0; j < p; ++j) e += xb[j * n + i] * beta[j];
            eta[i] = e;
            mu[i] = inv_link(e, link);
        }

        f64 max_step = 0.0;
        f64 max_beta = 0.0;
        for (usize j = 0; j < p; ++j) {
            max_step = max(max_step, keel::abs(beta[j] - beta_prev[j]));
            max_beta = max(max_beta, keel::abs(beta[j]));
        }
        if (it > 0 && max_step < kTol * max(max_beta, 1.0)) break;
    }

    GlmFitOut out(alloc);
    f64 dev = 0.0;
    f64 pearson_chi2 = 0.0;
    out.wts.resize(n);
    out.resid.resize(n);
    out.residp.resize(n);
    out.residd.resize(n);
    out.resida.resize(n);
    const f64 beta23 = keel::exp(2.0 * keel::lgamma(2.0 / 3.0) - keel::lgamma(4.0 / 3.0));
    for (usize i = 0; i < n; ++i) {
        const f64 di = pw[i] * dev_term(y_prop[i], mu[i], distr);
        dev += di;
        const f64 de = deta_dmu(mu[i], link);
        const f64 v = max(variance_fn(mu[i], distr), 1e-30);
        out.wts[i] = pw[i] / (v * de * de + 1e-30);
        const f64 r_prop = y_prop[i] - mu[i];
        out.resid[i] = (distr == GlmDist::Binomial && !opts.binom_n.empty())
            ? (y[i] - opts.binom_n[i] * mu[i])
            : r_prop;
        out.residp[i] = r_prop * keel::sqrt(pw[i] / v);
        out.residd[i] = ((r_prop >= 0.0) ? 1.0 : -1.0) * keel::sqrt(max(0.0, di));
        pearson_chi2 += pw[i] * (r_prop * r_prop) / v;

        switch (distr) {
            case GlmDist::Normal:
                out.resida[i] = r_prop * keel::sqrt(pw[i]);
                break;
            case GlmDist::Poisson: {
                const f64 yp = max(y_prop[i], 0.0);
                const f64 mp = max(mu[i], 1e-12);
                const f64 y23 = (yp > 0.0) ? keel::pow(yp, 2.0 / 3.0) : 0.0;
                const f64 m23 = keel::pow(mp, 2.0 / 3.0);
                out.resida[i] = 1.5 * keel::sqrt(pw[i]) * (y23 - m23) / keel::pow(mp, 1.0 / 6.0);
                break;
            }
            case GlmDist::Binomial: {
                const f64 mp = clamp(mu[i], 1e-12, 1.0 - 1e-12);
                const f64 yp = clamp(y_prop[i], 0.0, 1.0);
                const f64 denom = keel::pow(mp * (1.0 - mp), 1.0 / 6.0);
                out.resida[i] = keel::sqrt(pw[i]) * beta23 *
                    (beta_cdf(yp, 2.0 / 3.0, 2.0 / 3.0) - beta_cdf(mp, 2.0 / 3.0, 2.0 / 3.0)) /
                    denom;
                break;
            }
            case GlmDist::Gamma: {
                const f64 yp = max(y_prop[i], 1e-12);
                const f64 mp = max(mu[i], 1e-12);
                out.resida[i] = 3.0 * keel::sqrt(pw[i]) * (keel::pow(yp / mp, 1.0 / 3.0) - 1.0);
                break;
            }
            case GlmDist::InverseGaussian: {
                const f64 yp = max(y_prop[i], 1e-12);
                const f64 mp = max(mu[i], 1e-12);
                out.resida[i] = keel::sqrt(pw[i]) * (keel::log(yp) - keel::log(mp)) / keel::sqrt(mp);
                break;
            }
        }
    }

    const f64 dfe = as<f64>(n - p);
    const f64 sfit = keel::sqrt(max(0.0, dev) / dfe);
    const bool estdisp = opts.has_estdisp
        ? opts.estdisp_val
        : (distr == GlmDist::Normal || distr == GlmDist::Gamma ||
           distr == GlmDist::InverseGaussian);
    const f64 s_disp =
        !estdisp ? 1.0 : ((distr == GlmDist::Normal) ? sfit : keel::sqrt(pearson_chi2 / dfe));

    Array<f64> J(p * p, 0.0, sa);
    for (usize i = 0; i < p; ++i) {
        for (usize j = 0; j < p; ++j) {
            f64 acc = 0.0;
            for (usize k = 0; k < n; ++k) acc += xb[i * n + k] * out.wts[k] * xb[j * n + k];
            J[i * p + j] = acc;
        }
    }

    out.beta.resize(p);
    for (usize j = 0; j < p; ++j) out.beta[j] = beta[j];
    out.deviance = dev;
    out.dfe = dfe;
    out.sfit = sfit;
    out.s = s_disp;
    out.estdisp = estdisp;

    out.covb.resize(p * p, 0.0);
    Array<f64> rhs(p, 0.0, sa);
    for (usize col = 0; col < p; ++col) {
        for (usize i = 0; i < p * p; ++i) M[i] = J[i];
        for (usize i = 0; i < p; ++i) rhs[i] = 0.0;
        rhs[col] = 1.0;
        if (gauss_solve_row(M.data(), rhs.data(), p)) {
            for (usize row = 0; row < p; ++row) {
                out.covb[row + col * p] = (s_disp * s_disp) * rhs[row];
            }
        }
    }

    out.se.resize(p);
    out.t_stat.resize(p);
    out.p_val.resize(p);
    for (usize j = 0; j < p; ++j) {
        const f64 sej = keel::sqrt(max(0.0, out.covb[j + j * p]));
        out.se[j] = sej;
        const f64 tj = (sej > 0.0) ? (beta[j] / sej) : 0.0;
        out.t_stat[j] = tj;
        out.p_val[j] = estdisp ? (2.0 * t_cdf(-keel::abs(tj), dfe))
                               : (2.0 * norm_cdf(-keel::abs(tj), 0.0, 1.0));
    }

    out.coeffcorr.resize(p * p);
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < p; ++k) {
            const f64 sej = out.se[j];
            const f64 sek = out.se[k];
            out.coeffcorr[j + k * p] =
                (sej > 0.0 && sek > 0.0) ? (out.covb[j + k * p] / (sej * sek)) : (j == k ? 1.0 : 0.0);
        }
    }
    return out;
}

Result<GlmFitOut> glmfit(MatRef<f64> x, ArrayRef<f64> y, GlmDist distr, GlmLink link,
                         Allocator* alloc) {
    return glmfit_ex(x, y, distr, link, GlmFitOptions{}, alloc);
}

f64 glm_link(f64 mu, GlmLink link, f64 power) noexcept {
    switch (link) {
        case GlmLink::Identity:
            return mu;
        case GlmLink::Logit:
            return keel::log(mu / (1.0 - mu));
        case GlmLink::Log:
            return keel::log(mu);
        case GlmLink::Reciprocal:
            return 1.0 / mu;
        case GlmLink::Probit:
            return norm_inv(mu, 0.0, 1.0);
        case GlmLink::ComplLogLog:
            return keel::log(-keel::log1p(-mu));
        case GlmLink::LogLog:
            return keel::log(-keel::log(mu));
        case GlmLink::Power:
            return (power == 0.0) ? keel::log(mu) : keel::pow(mu, power);
    }
    return mu;
}

f64 glm_inv_link(f64 eta, GlmLink link, f64 power) noexcept {
    switch (link) {
        case GlmLink::Identity:
            return eta;
        case GlmLink::Logit:
            return sigmoid(eta);
        case GlmLink::Log:
            return keel::exp(eta);
        case GlmLink::Reciprocal:
            return 1.0 / eta;
        case GlmLink::Probit:
            return norm_cdf(eta, 0.0, 1.0);
        case GlmLink::ComplLogLog:
            return -keel::expm1(-keel::exp(eta));
        case GlmLink::LogLog:
            return keel::exp(-keel::exp(eta));
        case GlmLink::Power:
            return (power == 0.0) ? keel::exp(eta) : keel::pow(eta, 1.0 / power);
    }
    return eta;
}

f64 glm_deta_dmu(f64 mu, GlmLink link, f64 power) noexcept {
    switch (link) {
        case GlmLink::Identity:
            return 1.0;
        case GlmLink::Logit: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            return 1.0 / (m * (1.0 - m));
        }
        case GlmLink::Log:
            return 1.0 / max(mu, 1e-12);
        case GlmLink::Reciprocal: {
            const f64 m = (keel::abs(mu) > 1e-300) ? mu : 1e-300;
            return -1.0 / (m * m);
        }
        case GlmLink::Probit: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            const f64 z = norm_inv(m, 0.0, 1.0);
            const f64 phi = norm_pdf(z, 0.0, 1.0);
            return (phi > 1e-300) ? (1.0 / phi) : 1e300;
        }
        case GlmLink::ComplLogLog: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            return -1.0 / ((1.0 - m) * keel::log1p(-m));
        }
        case GlmLink::LogLog: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            return 1.0 / (m * keel::log(m));
        }
        case GlmLink::Power: {
            if (power == 0.0) return 1.0 / max(mu, 1e-12);
            if (power == 1.0) return 1.0;
            const f64 m = max(mu, 1e-12);
            return power * keel::pow(m, power - 1.0);
        }
    }
    return 1.0;
}

f64 glm_dmu_deta(f64 eta, GlmLink link, f64 power) noexcept {
    switch (link) {
        case GlmLink::Identity:
            return 1.0;
        case GlmLink::Logit: {
            const f64 m = sigmoid(eta);
            return m * (1.0 - m);
        }
        case GlmLink::Log:
            return keel::exp(eta);
        case GlmLink::Reciprocal:
            return -1.0 / (eta * eta);
        case GlmLink::Probit:
            return norm_pdf(eta, 0.0, 1.0);
        case GlmLink::ComplLogLog: {
            if (eta > 709.0) return 0.0;
            const f64 e = keel::exp(eta);
            return e * keel::exp(-e);
        }
        case GlmLink::LogLog: {
            if (eta > 709.0) return 0.0;
            const f64 e = keel::exp(eta);
            return -e * keel::exp(-e);
        }
        case GlmLink::Power: {
            if (power == 0.0) return keel::exp(eta);
            if (power == 1.0) return 1.0;
            return (1.0 / power) * keel::pow(eta, 1.0 / power - 1.0);
        }
    }
    return 1.0;
}

Error glm_covb_from_se(ArrayRef<f64> se, MatRef<f64> coeffcorr, MutMatRef<f64> out_covb) noexcept {
    const usize p = se.size();
    if (out_covb.rows() != p || out_covb.cols() != p) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool has_corr = !coeffcorr.empty();
    if (has_corr && (coeffcorr.rows() != p || coeffcorr.cols() != p)) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize k = 0u; k < p; ++k) {
        for (usize j = 0u; j < p; ++j) {
            const f64 c = has_corr ? coeffcorr(j, k) : ((j == k) ? 1.0 : 0.0);
            out_covb(j, k) = se[j] * se[k] * c;
        }
    }
    return Error::ok();
}

Error glmval(ArrayRef<f64> beta, MatRef<f64> x, GlmLink link, MutArrayRef<f64> out_y) noexcept {
    if (x.empty()) {
        if (beta.size() != 1u) return Error{ErrorCode::InvalidArgument};
        const f64 val = glm_inv_link(beta[0], link, 1.0);
        for (usize i = 0; i < out_y.size(); ++i) out_y[i] = val;
        return Error::ok();
    }
    const GlmValOptions opts{};
    return glmval(beta, x, link, opts, {}, out_y);
}

Error glmval(ArrayRef<f64> beta, MatRef<f64> x, GlmLink link, const GlmValOptions& opts,
             MatRef<f64> covb, MutArrayRef<f64> out_y, MutArrayRef<f64> out_dlo,
             MutArrayRef<f64> out_dhi) noexcept {
    const f64 power = opts.link_power;
    return glmval_impl(
        beta, x, [link, power](f64 eta) noexcept { return glm_inv_link(eta, link, power); }, opts,
        covb, out_y, out_dlo, out_dhi);
}

Error glmval_custom(ArrayRef<f64> beta, MatRef<f64> x, FunctionRef<f64(f64)> inv_link_fn,
                    const GlmValOptions& opts, MatRef<f64> covb, MutArrayRef<f64> out_y,
                    MutArrayRef<f64> out_dlo, MutArrayRef<f64> out_dhi) {
    if (!inv_link_fn) return Error{ErrorCode::InvalidArgument};
    return glmval_impl(beta, x, inv_link_fn, opts, covb, out_y, out_dlo, out_dhi);
}

} // namespace stem::stats
