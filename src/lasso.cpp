#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::stats {

namespace {

inline f64 soft_threshold(f64 z, f64 g) noexcept {
    if (z > g) return z - g;
    if (z < -g) return z + g;
    return 0.0;
}

void standardise_cols(MutArrayRef<f64> x, usize n, usize p, ArrayRef<f64> w, bool do_std,
                      MutArrayRef<f64> mu, MutArrayRef<f64> sd) noexcept {
    for (usize j = 0; j < p; ++j) {
        f64 s = 0.0;
        for (usize i = 0; i < n; ++i) s += w[i] * x[j * n + i];
        mu[j] = s;
        if (do_std) {
            f64 s2 = 0.0;
            for (usize i = 0; i < n; ++i) {
                const f64 d = x[j * n + i] - mu[j];
                s2 += w[i] * d * d;
            }
            const f64 v = keel::sqrt(s2);
            sd[j] = (v > 1e-12) ? v : 1.0;
            for (usize i = 0; i < n; ++i) {
                x[j * n + i] = (x[j * n + i] - mu[j]) / sd[j];
            }
        } else {
            sd[j] = 1.0;
            for (usize i = 0; i < n; ++i) {
                x[j * n + i] -= mu[j];
            }
        }
    }
}

bool normalize_obs_weights(ArrayRef<f64> in_w, usize n, MutArrayRef<f64> out_w) noexcept {
    if (in_w.empty()) {
        const f64 inv_n = 1.0 / as<f64>(n);
        for (usize i = 0; i < n; ++i) out_w[i] = inv_n;
        return true;
    }
    if (in_w.size() != n) return false;
    f64 wsum = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!is_finite(in_w[i]) || in_w[i] < 0.0) return false;
        wsum += in_w[i];
    }
    if (!(wsum > 0.0)) return false;
    const f64 inv = 1.0 / wsum;
    for (usize i = 0; i < n; ++i) out_w[i] = in_w[i] * inv;
    return true;
}

bool coord_descent_sweep(ArrayRef<f64> xs, usize n, usize p, ArrayRef<f64> w, MutArrayRef<f64> r,
                         MutArrayRef<f64> beta, ArrayRef<f64> xj_norm_sq, f64 lambda_eff,
                         f64 lambda_l2, f64 tol) noexcept {
    f64 max_diff = 0.0;
    f64 max_beta = 0.0;
    for (usize j = 0; j < p; ++j) {
        const f64 denom = xj_norm_sq[j] + lambda_l2;
        if (!(denom > 0.0) || xj_norm_sq[j] == 0.0) {
            const f64 old_b = beta[j];
            if (old_b != 0.0) {
                for (usize i = 0; i < n; ++i) r[i] += old_b * xs[j * n + i];
                beta[j] = 0.0;
                max_diff = max(max_diff, keel::abs(old_b));
            }
            continue;
        }
        const f64 old_b = beta[j];
        f64 xr = 0.0;
        for (usize i = 0; i < n; ++i) xr += w[i] * xs[j * n + i] * r[i];
        const f64 z = xr + xj_norm_sq[j] * old_b;
        const f64 new_b = soft_threshold(z, lambda_eff) / denom;
        beta[j] = new_b;
        const f64 delta = new_b - old_b;
        if (delta != 0.0) {
            for (usize i = 0; i < n; ++i) r[i] -= delta * xs[j * n + i];
            max_diff = max(max_diff, keel::abs(delta));
        }
        max_beta = max(max_beta, keel::abs(new_b));
    }
    return max_diff < tol * max(1.0, max_beta);
}

inline f64 inv_link(f64 e, GlmFamily fam) noexcept {
    switch (fam) {
        case GlmFamily::Normal:
            return e;
        case GlmFamily::Binomial: {
            if (e > 0.0) return 1.0 / (1.0 + keel::exp(-e));
            const f64 ex = keel::exp(e);
            return ex / (1.0 + ex);
        }
        case GlmFamily::Poisson:
            return keel::exp(clamp(e, -500.0, 500.0));
    }
    return e;
}

inline f64 d_eta(f64 mu, GlmFamily fam) noexcept {
    switch (fam) {
        case GlmFamily::Normal:
            return 1.0;
        case GlmFamily::Binomial: {
            const f64 m = keel::min(keel::max(mu, 1e-12), 1.0 - 1e-12);
            return 1.0 / (m * (1.0 - m));
        }
        case GlmFamily::Poisson:
            return 1.0 / keel::max(mu, 1e-12);
    }
    return 1.0;
}

inline f64 var_glm(f64 mu, GlmFamily fam) noexcept {
    switch (fam) {
        case GlmFamily::Normal:
            return 1.0;
        case GlmFamily::Binomial: {
            const f64 m = keel::min(keel::max(mu, 1e-12), 1.0 - 1e-12);
            return m * (1.0 - m);
        }
        case GlmFamily::Poisson:
            return keel::max(mu, 1e-12);
    }
    return 1.0;
}

} // namespace

Error lasso_ex(MatRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> lambdas, const LassoOptions& opts,
               MutMatRef<f64> out_b, MutArrayRef<f64> out_intercept, MutArrayRef<f64> out_mse,
               MutArrayRef<usize> out_df, Allocator* alloc) {
    const usize n = x.rows();
    const usize p = x.cols();
    const usize nl = lambdas.size();
    if (!(opts.alpha >= 0.0 && opts.alpha <= 1.0) || !(opts.rel_tol > 0.0) ||
        !is_finite(opts.rel_tol) || n == 0u || p == 0u || nl == 0u || y.size() != n ||
        out_b.rows() != p || out_b.cols() != nl || out_intercept.size() < nl) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_mse.empty() && out_mse.size() < nl) return Error{ErrorCode::InvalidArgument};
    if (!out_df.empty() && out_df.size() < nl) return Error{ErrorCode::InvalidArgument};
    for (usize i = 0; i < nl; ++i) {
        if (!(lambdas[i] >= 0.0) || !is_finite(lambdas[i])) return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> w(n, 0.0, sa);
    if (!normalize_obs_weights(opts.weights, n, w.as_mut_ref())) {
        return Error{ErrorCode::InvalidArgument};
    }

    Array<f64> xs = Array<f64>::from(x.flat(), sa);
    Array<f64> mu_x(p, 0.0, sa);
    Array<f64> sd_x(p, 1.0, sa);
    standardise_cols(xs.as_mut_ref(), n, p, w.as_ref(), opts.standardize,
                     mu_x.as_mut_ref(), sd_x.as_mut_ref());

    Array<f64> yc(n, 0.0, sa);
    f64 y_mean = 0.0;
    for (usize i = 0; i < n; ++i) y_mean += w[i] * y[i];
    for (usize i = 0; i < n; ++i) yc[i] = y[i] - y_mean;

    Array<f64> xj_norm_sq(p, 0.0, sa);
    for (usize j = 0; j < p; ++j) {
        f64 s = 0.0;
        for (usize i = 0; i < n; ++i) s += w[i] * xs[j * n + i] * xs[j * n + i];
        xj_norm_sq[j] = s;
    }

    Array<usize> idx(nl, 0u, sa);
    for (usize i = 0; i < nl; ++i) idx[i] = i;
    keel::sort(idx.as_mut_ref(), [&](usize a, usize b) noexcept { return lambdas[a] > lambdas[b]; });

    Array<f64> beta(p, 0.0, sa);
    Array<f64> r = Array<f64>::from(yc.as_ref(), sa);
    constexpr i32 kMaxIter = 5000;

    for (usize ii = 0; ii < nl; ++ii) {
        const usize k = idx[ii];
        const f64 lambda = lambdas[k];
        const f64 lambda_eff = opts.alpha * lambda;
        const f64 lambda_l2 = (1.0 - opts.alpha) * lambda;
        for (i32 it = 0; it < kMaxIter; ++it) {
            if (coord_descent_sweep(xs.as_ref(), n, p, w.as_ref(), r.as_mut_ref(),
                                    beta.as_mut_ref(), xj_norm_sq.as_ref(), lambda_eff,
                                    lambda_l2, opts.rel_tol)) {
                break;
            }
        }
        f64 interc = y_mean;
        usize df = 0u;
        for (usize j = 0; j < p; ++j) {
            const f64 b_orig = beta[j] / sd_x[j];
            out_b(j, k) = b_orig;
            interc -= b_orig * mu_x[j];
            if (b_orig != 0.0) ++df;
        }
        out_intercept[k] = interc;
        if (!out_df.empty()) out_df[k] = df;
        if (!out_mse.empty()) {
            f64 mse = 0.0;
            for (usize i = 0; i < n; ++i) {
                f64 pred = interc;
                for (usize j = 0; j < p; ++j) pred += x(i, j) * out_b(j, k);
                const f64 e = y[i] - pred;
                mse += w[i] * e * e;
            }
            out_mse[k] = mse;
        }
    }
    return Error::ok();
}

Error lasso(MatRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> lambdas, f64 alpha, MutMatRef<f64> out_b,
            MutArrayRef<f64> out_intercept, Allocator* alloc) {
    LassoOptions opts;
    opts.alpha = alpha;
    opts.rel_tol = 1e-7;
    return lasso_ex(x, y, lambdas, opts, out_b, out_intercept, {}, {}, alloc);
}

Error lassoglm_ex(MatRef<f64> x, ArrayRef<f64> y, GlmFamily family, ArrayRef<f64> lambdas,
                  const LassoOptions& opts, MutMatRef<f64> out_b, MutArrayRef<f64> out_intercept,
                  MutArrayRef<f64> out_deviance, MutArrayRef<usize> out_df, Allocator* alloc) {
    const usize n = x.rows();
    const usize p = x.cols();
    const usize nl = lambdas.size();
    if (!(opts.alpha >= 0.0 && opts.alpha <= 1.0) || !(opts.rel_tol > 0.0) ||
        !is_finite(opts.rel_tol) || n == 0u || p == 0u || nl == 0u || y.size() != n ||
        out_b.rows() != p || out_b.cols() != nl || out_intercept.size() < nl) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_deviance.empty() && out_deviance.size() < nl) return Error{ErrorCode::InvalidArgument};
    if (!out_df.empty() && out_df.size() < nl) return Error{ErrorCode::InvalidArgument};
    for (usize i = 0; i < nl; ++i) {
        if (!(lambdas[i] >= 0.0) || !is_finite(lambdas[i])) return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> prior_w(n, 0.0, sa);
    if (!normalize_obs_weights(opts.weights, n, prior_w.as_mut_ref())) {
        return Error{ErrorCode::InvalidArgument};
    }

    Array<f64> xs = Array<f64>::from(x.flat(), sa);
    Array<f64> mu_x(p, 0.0, sa);
    Array<f64> sd_x(p, 1.0, sa);
    standardise_cols(xs.as_mut_ref(), n, p, prior_w.as_ref(), opts.standardize,
                     mu_x.as_mut_ref(), sd_x.as_mut_ref());

    Array<usize> idx(nl, 0u, sa);
    for (usize i = 0; i < nl; ++i) idx[i] = i;
    keel::sort(idx.as_mut_ref(), [&](usize a, usize b) noexcept { return lambdas[a] > lambdas[b]; });

    f64 y_mean = 0.0;
    for (usize i = 0; i < n; ++i) y_mean += prior_w[i] * y[i];

    f64 b0 = y_mean;
    if (family == GlmFamily::Poisson) {
        b0 = keel::log(max(y_mean, 1e-12));
    } else if (family == GlmFamily::Binomial) {
        const f64 mc = clamp(y_mean, 1e-12, 1.0 - 1e-12);
        b0 = keel::log(mc / (1.0 - mc));
    }

    Array<f64> beta(p, 0.0, sa);
    Array<f64> beta_outer(p, 0.0, sa);
    Array<f64> mu(n, 0.0, sa);
    Array<f64> eta(n, 0.0, sa);
    Array<f64> z(n, 0.0, sa);
    Array<f64> w(n, 0.0, sa);
    Array<f64> xj_norm(p, 0.0, sa);
    Array<f64> r(n, 0.0, sa);

    for (usize ii = 0; ii < nl; ++ii) {
        const usize k = idx[ii];
        const f64 lambda = lambdas[k];
        const f64 lambda_eff = opts.alpha * lambda;
        const f64 lambda_l2 = (1.0 - opts.alpha) * lambda;

        constexpr i32 kOuterIter = 200;
        for (i32 outer = 0; outer < kOuterIter; ++outer) {
            const f64 b0_outer = b0;
            for (usize j = 0; j < p; ++j) beta_outer[j] = beta[j];

            for (usize i = 0; i < n; ++i) {
                f64 e = b0;
                for (usize j = 0; j < p; ++j) e += beta[j] * xs[j * n + i];
                eta[i] = e;
                mu[i] = inv_link(e, family);
            }
            for (usize i = 0; i < n; ++i) {
                const f64 de = d_eta(mu[i], family);
                const f64 v = var_glm(mu[i], family);
                w[i] = prior_w[i] / (v * de * de + 1e-30);
                z[i] = eta[i] + (y[i] - mu[i]) * de;
            }
            f64 wsum = 0.0;
            for (usize i = 0; i < n; ++i) wsum += w[i];
            if (!(wsum > 0.0)) break;

            for (usize j = 0; j < p; ++j) {
                f64 s = 0.0;
                for (usize i = 0; i < n; ++i) s += w[i] * xs[j * n + i] * xs[j * n + i];
                xj_norm[j] = s;
            }
            for (usize i = 0; i < n; ++i) {
                f64 pred = b0;
                for (usize j = 0; j < p; ++j) pred += beta[j] * xs[j * n + i];
                r[i] = z[i] - pred;
            }

            constexpr i32 kInnerIter = 2000;
            for (i32 inner = 0; inner < kInnerIter; ++inner) {
                const f64 b0_prev = b0;
                f64 wr = 0.0;
                for (usize i = 0; i < n; ++i) wr += w[i] * r[i];
                const f64 db0 = wr / wsum;
                b0 += db0;
                for (usize i = 0; i < n; ++i) r[i] -= db0;
                const bool b_done = coord_descent_sweep(
                    xs.as_ref(), n, p, w.as_ref(), r.as_mut_ref(), beta.as_mut_ref(),
                    xj_norm.as_ref(), lambda_eff, lambda_l2, opts.rel_tol);
                f64 max_b = keel::abs(b0);
                for (usize j = 0; j < p; ++j) max_b = max(max_b, keel::abs(beta[j]));
                if (b_done && keel::abs(b0 - b0_prev) < opts.rel_tol * max(1.0, max_b)) {
                    break;
                }
            }

            f64 max_step = keel::abs(b0 - b0_outer);
            f64 max_coef = keel::abs(b0);
            for (usize j = 0; j < p; ++j) {
                max_step = max(max_step, keel::abs(beta[j] - beta_outer[j]));
                max_coef = max(max_coef, keel::abs(beta[j]));
            }
            if (max_step < opts.rel_tol * max(1.0, max_coef)) break;
        }

        f64 interc = b0;
        usize df = 0u;
        for (usize j = 0; j < p; ++j) {
            const f64 b_orig = beta[j] / sd_x[j];
            out_b(j, k) = b_orig;
            interc -= b_orig * mu_x[j];
            if (b_orig != 0.0) ++df;
        }
        out_intercept[k] = interc;
        if (!out_df.empty()) out_df[k] = df;
        if (!out_deviance.empty()) {
            f64 dev = 0.0;
            const f64 scale_n = opts.weights.empty() ? 1.0 : as<f64>(n);
            for (usize i = 0; i < n; ++i) {
                f64 ei = interc;
                for (usize j = 0; j < p; ++j) ei += x(i, j) * out_b(j, k);
                const f64 mi = inv_link(ei, family);
                const f64 wi = opts.weights.empty() ? 1.0 : (prior_w[i] * scale_n);
                if (family == GlmFamily::Normal) {
                    const f64 d = y[i] - mi;
                    dev += wi * d * d;
                } else if (family == GlmFamily::Binomial) {
                    const f64 mc = clamp(mi, 1e-12, 1.0 - 1e-12);
                    f64 dt = 0.0;
                    if (y[i] > 0.0) dt += y[i] * keel::log(y[i] / mc);
                    if (y[i] < 1.0) dt += (1.0 - y[i]) * keel::log((1.0 - y[i]) / (1.0 - mc));
                    dev += 2.0 * wi * dt;
                } else {
                    const f64 mc = max(mi, 1e-12);
                    const f64 term_y = (y[i] > 0.0) ? (y[i] * keel::log(y[i] / mc)) : 0.0;
                    dev += 2.0 * wi * (term_y - (y[i] - mc));
                }
            }
            out_deviance[k] = dev;
        }
    }
    return Error::ok();
}

Error lassoglm(MatRef<f64> x, ArrayRef<f64> y, GlmFamily family, ArrayRef<f64> lambdas, f64 alpha,
               MutMatRef<f64> out_b, MutArrayRef<f64> out_intercept, Allocator* alloc) {
    LassoOptions opts;
    opts.alpha = alpha;
    opts.rel_tol = 1e-6;
    return lassoglm_ex(x, y, family, lambdas, opts, out_b, out_intercept, {}, {}, alloc);
}

} // namespace stem::stats
