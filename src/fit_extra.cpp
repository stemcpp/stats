// stemcpp/stats/src/fit_extra.cpp
// Pure zero-STL closed-form/censored MLE fitters & negative log-likelihoods:
//   normfit, expfit, poissfit, unifit, binofit_scalar, raylfit,
//   normlike, explike, lognlike, gamlike, betalike, wbllike, evlike, gevlike, gplike.

#include "stem/stats.h"

#include "keel/math.h"
#include "stem/specfun.h"

using namespace keel;

namespace stem::stats {

namespace {

constexpr f64 kLog2Pi = 1.8378770664093454835606594728112352;
constexpr f64 kSqrt2OverPi = 0.7978845608028653558798921198687637;

// Inverse Mills ratio lambda(a) = phi(a) / Phi(-a) for right-censored normal MLE.
// Uses erfcx(a / sqrt(2)) for a >= 0 so extreme right tails never underflow to 0/0.
inline f64 inv_mills(f64 a) noexcept {
    if (a >= 0.0) {
        const f64 ex = stem::specfun::erfcx(a * kInvSqrt2);
        return (ex > 0.0) ? (kSqrt2OverPi / ex) : (a + 1.0 / a);
    }
    const f64 pdf = kInvSqrt2Pi * keel::exp(-0.5 * a * a);
    const f64 surv = 0.5 * stem::specfun::erfc(a * kInvSqrt2);
    return (surv > 0.0) ? (pdf / surv) : 0.0;
}

// -log(Phi(-z)) = -log(0.5 * erfc(z / sqrt(2))) without underflow in the right tail.
inline f64 neg_log_norm_surv(f64 z) noexcept {
    if (z <= 0.0) {
        return -keel::log(0.5 * stem::specfun::erfc(z * kInvSqrt2));
    }
    const f64 ex = stem::specfun::erfcx(z * kInvSqrt2);
    return 0.5 * z * z - keel::log(0.5 * ex);
}

inline f64 z_norm_crit(f64 alpha) noexcept {
    return -norm_inv(0.5 * alpha, 0.0, 1.0);
}

inline f64 trigamma_exact(f64 x) noexcept {
    f64 s = 0.0;
    while (x < 10.0) {
        s += 1.0 / (x * x);
        x += 1.0;
    }
    const f64 inv = 1.0 / x;
    const f64 inv2 = inv * inv;
    return s + inv + 0.5 * inv2 +
           (inv2 * inv) *
               (1.0 / 6.0 -
                inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 * (1.0 / 30.0 - inv2 * (5.0 / 66.0)))));
}

inline bool invert_sym_2x2(f64 h00, f64 h01, f64 h11, f64 out[4]) noexcept {
    const f64 det = h00 * h11 - h01 * h01;
    if (keel::abs(det) <= 1e-300 || !is_finite(det)) {
        return false;
    }
    const f64 inv = 1.0 / det;
    if (!is_finite(inv)) {
        return false;
    }
    out[0] = h11 * inv;
    out[1] = -h01 * inv;
    out[2] = -h01 * inv;
    out[3] = h00 * inv;
    return true;
}

inline bool invert_sym_3x3(const f64 h[3][3], f64 out[9]) noexcept {
    const f64 c00 = h[1][1] * h[2][2] - h[1][2] * h[2][1];
    const f64 c01 = -(h[1][0] * h[2][2] - h[1][2] * h[2][0]);
    const f64 c02 = h[1][0] * h[2][1] - h[1][1] * h[2][0];
    const f64 det = h[0][0] * c00 + h[0][1] * c01 + h[0][2] * c02;
    if (keel::abs(det) <= 1e-300 || !is_finite(det)) {
        return false;
    }
    const f64 inv = 1.0 / det;
    if (!is_finite(inv)) {
        return false;
    }
    out[0] = c00 * inv;
    out[1] = c01 * inv;
    out[2] = c02 * inv;
    out[3] = c01 * inv;
    out[4] = (h[0][0] * h[2][2] - h[0][2] * h[2][0]) * inv;
    out[5] = -(h[0][0] * h[2][1] - h[0][1] * h[2][0]) * inv;
    out[6] = c02 * inv;
    out[7] = out[5];
    out[8] = (h[0][0] * h[1][1] - h[0][1] * h[1][0]) * inv;
    return true;
}

inline bool gam_cens_moments(f64 a, f64 z, f64& r, f64& m1, f64& m2) noexcept {
    const f64 s = max(1.0, keel::sqrt(a));
    const f64 t_ref = max(z, a - 1.0);
    const f64 log_ref = (a - 1.0) * keel::log(t_ref) - t_ref;
    constexpr f64 kH = 0.04;
    f64 i0 = 0.0;
    f64 i1 = 0.0;
    f64 i2 = 0.0;
    for (i32 k = -90; k <= 90; ++k) {
        const f64 tau = as<f64>(k) * kH;
        const f64 arg = 0.5 * keel::kPi * keel::sinh(tau);
        if (keel::abs(arg) > 18.0) {
            continue;
        }
        const f64 e2 = keel::exp(2.0 * arg);
        const f64 t = z + s * e2;
        if (!is_finite(t) || !(t > 0.0)) {
            continue;
        }
        const f64 lt = keel::log(t);
        const f64 log_f = (a - 1.0) * lt - t - log_ref;
        if (log_f < -700.0) {
            continue;
        }
        const f64 dt = s * e2 * keel::kPi * keel::cosh(tau) * kH;
        const f64 w = keel::exp(log_f) * dt;
        i0 += w;
        i1 += w * lt;
        i2 += w * lt * lt;
    }
    if (!(i0 > 0.0) || !is_finite(i0)) {
        return false;
    }
    r = keel::exp((a - 1.0) * keel::log(z) - z - log_ref) / i0;
    m1 = i1 / i0;
    m2 = i2 / i0;
    return is_finite(r) && is_finite(m1) && is_finite(m2);
}

f64 explike_impl(f64 mu, ArrayRef<f64> x, ArrayRef<u8> cens, ArrayRef<f64> freq) noexcept {
    const f64 nanv = keel::kNaN;
    const usize n = x.size();
    if (n == 0) {
        return 0.0;
    }
    if (!(mu > 0.0)) {
        return nanv;
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return nanv;
    }
    const f64 inv_mu = 1.0 / mu;
    const f64 log_mu = keel::log(mu);

    f64 nl = 0.0;
    bool any = false;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (!(xi >= 0.0)) {
            return nanv;
        }
        any = true;
        const bool is_cens = use_c && (cens[i] != 0u);
        if (is_cens) {
            nl += w * (xi * inv_mu);
        } else {
            nl += w * (log_mu + xi * inv_mu);
        }
    }
    return any ? nl : 0.0;
}

} // namespace

// ============================================================================
// Distribution MLE Fitters
// ============================================================================

Result<Fit2Result> normfit(ArrayRef<f64> x, ArrayRef<u8> cens, ArrayRef<f64> freq,
                           f64 alpha) noexcept {
    const f64 nanv = keel::kNaN;
    Fit2Result out{nanv, nanv, nanv, nanv, nanv, nanv};
    const usize n = x.size();
    if (n == 0 || !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!cens.empty() && cens.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!freq.empty() && freq.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        if (!is_finite(x[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (!freq.empty() && (!(freq[i] >= 0.0) || !is_finite(freq[i]))) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    if (n == 1) {
        out.p1 = x[0];
        out.p2 = 0.0;
        return out;
    }
    const bool has_c = !cens.empty();
    const bool has_f = !freq.empty();

    f64 sumf = 0.0;
    usize nuncens = 0;
    for (usize i = 0; i < n; ++i) {
        const f64 fi = has_f ? freq[i] : 1.0;
        sumf += fi;
        if (!(has_c && cens[i] != 0) && fi > 0.0) {
            ++nuncens;
        }
    }
    if (sumf < 2.0 || nuncens < 1) {
        return Error{ErrorCode::InvalidArgument};
    }

    bool any_cens = false;
    if (has_c) {
        for (usize i = 0; i < n; ++i) {
            const f64 fi = has_f ? freq[i] : 1.0;
            if (cens[i] != 0 && fi > 0.0) {
                any_cens = true;
                break;
            }
        }
    }
    if (!any_cens) {
        f64 s = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 fi = has_f ? freq[i] : 1.0;
            s += fi * x[i];
        }
        const f64 mu = s / sumf;
        f64 sq = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 fi = has_f ? freq[i] : 1.0;
            const f64 d = x[i] - mu;
            sq += fi * d * d;
        }
        const f64 dof = sumf - 1.0;
        const f64 sd = keel::sqrt(sq / dof);
        const f64 t = t_inv(1.0 - 0.5 * alpha, dof);
        const f64 sem = sd / keel::sqrt(sumf);
        const f64 chi_u = chi2_inv(1.0 - 0.5 * alpha, dof);
        const f64 chi_l = chi2_inv(0.5 * alpha, dof);
        out.p1 = mu;
        out.p2 = sd;
        out.ci1_lo = mu - t * sem;
        out.ci1_hi = mu + t * sem;
        out.ci2_lo = keel::sqrt(dof * sd * sd / chi_u);
        out.ci2_hi = keel::sqrt(dof * sd * sd / chi_l);
        return out;
    }

    // Censored MLE via EM on truncated-normal moments.
    f64 s_un = 0.0;
    f64 w_un = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!cens[i]) {
            const f64 fi = has_f ? freq[i] : 1.0;
            s_un += fi * x[i];
            w_un += fi;
        }
    }
    f64 mu = s_un / w_un;
    f64 sq_un = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!cens[i]) {
            const f64 fi = has_f ? freq[i] : 1.0;
            const f64 d = x[i] - mu;
            sq_un += fi * d * d;
        }
    }
    f64 sd = keel::sqrt(max(sq_un / max(w_un - 1.0, 1.0), 1e-12));

    for (i32 it = 0; it < 200; ++it) {
        f64 sumfy = 0.0;
        f64 sumfy2 = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 yi = x[i];
            const f64 fi = has_f ? freq[i] : 1.0;
            if (!cens[i]) {
                sumfy += fi * yi;
                sumfy2 += fi * yi * yi;
            } else {
                const f64 a = (yi - mu) / sd;
                const f64 lam = inv_mills(a);
                const f64 ey = mu + sd * lam;
                const f64 eym2 = sd * sd * (1.0 + a * lam);
                const f64 ey2 = eym2 + 2.0 * mu * sd * lam + mu * mu;
                sumfy += fi * ey;
                sumfy2 += fi * ey2;
            }
        }
        const f64 mu_new = sumfy / sumf;
        const f64 var_new = max(sumfy2 / sumf - mu_new * mu_new, 1e-300);
        const f64 sd_new = keel::sqrt(var_new);
        const f64 delta = keel::abs(mu_new - mu) + keel::abs(sd_new - sd);
        mu = mu_new;
        sd = sd_new;
        if (delta < 1e-10) {
            break;
        }
    }

    // Analytic observed Fisher information at MLE.
    f64 imm = 0.0;
    f64 ims = 0.0;
    f64 iss = 0.0;
    const f64 sd2 = sd * sd;
    const f64 sd3 = sd2 * sd;
    const f64 sd4 = sd2 * sd2;
    for (usize i = 0; i < n; ++i) {
        const f64 fi = has_f ? freq[i] : 1.0;
        const f64 d = x[i] - mu;
        const f64 a = d / sd;
        if (!cens[i]) {
            imm += fi / sd2;
            ims += 2.0 * fi * d / sd3;
            iss += -fi / sd2 + 3.0 * fi * d * d / sd4;
        } else {
            const f64 m = inv_mills(a);
            const f64 mp = m * (m - a);
            imm += fi * mp / sd2;
            ims += fi * (a * mp + m) / sd2;
            iss += fi * a * (a * mp + 2.0 * m) / sd2;
        }
    }
    const f64 det = imm * iss - ims * ims;
    f64 se_mu = nanv;
    f64 se_sigma = nanv;
    if (det > 0.0) {
        se_mu = keel::sqrt(iss / det);
        se_sigma = keel::sqrt(imm / det);
    }
    const f64 z = z_norm_crit(alpha);
    const f64 se_logs = (sd > 0.0) ? (se_sigma / sd) : nanv;

    out.p1 = mu;
    out.p2 = sd;
    out.ci1_lo = mu - z * se_mu;
    out.ci1_hi = mu + z * se_mu;
    out.ci2_lo = sd * keel::exp(-z * se_logs);
    out.ci2_hi = sd * keel::exp(z * se_logs);
    return out;
}

Result<Fit1Result> expfit(ArrayRef<f64> x, ArrayRef<u8> cens, ArrayRef<f64> freq,
                          f64 alpha) noexcept {
    const usize n = x.size();
    if (n == 0 || !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!cens.empty() && cens.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!freq.empty() && freq.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool has_c = !cens.empty();
    const bool has_f = !freq.empty();
    f64 total_t = 0.0;
    f64 events_d = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!(x[i] >= 0.0) || !is_finite(x[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
        const f64 fi = has_f ? freq[i] : 1.0;
        if (!(fi >= 0.0) || !is_finite(fi)) {
            return Error{ErrorCode::InvalidArgument};
        }
        const f64 ci = (has_c && cens[i] != 0u) ? 1.0 : 0.0;
        total_t += fi * x[i];
        events_d += fi * (1.0 - ci);
    }
    if (!(events_d > 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 mu = total_t / events_d;
    const f64 dof = 2.0 * events_d;
    const f64 chi_u = chi2_inv(1.0 - 0.5 * alpha, dof);
    const f64 chi_l = chi2_inv(0.5 * alpha, dof);
    return Fit1Result{mu, 2.0 * total_t / chi_u, 2.0 * total_t / chi_l};
}

Result<Fit1Result> poissfit(ArrayRef<f64> x, f64 alpha) noexcept {
    const usize n = x.size();
    if (n == 0 || !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    f64 s = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!(x[i] >= 0.0) || !is_finite(x[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
        s += x[i];
    }
    const f64 nd = as<f64>(n);
    const f64 p1 = s / nd;
    const f64 ci_lo = (s == 0.0) ? 0.0 : (chi2_inv(0.5 * alpha, 2.0 * s) / (2.0 * nd));
    const f64 ci_hi = chi2_inv(1.0 - 0.5 * alpha, 2.0 * (s + 1.0)) / (2.0 * nd);
    return Fit1Result{p1, ci_lo, ci_hi};
}

Result<Fit2Result> unifit(ArrayRef<f64> x, f64 alpha) noexcept {
    const usize n = x.size();
    if (n == 0 || !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!is_finite(x[0])) {
        return Error{ErrorCode::InvalidArgument};
    }
    f64 mn = x[0];
    f64 mx = mn;
    for (usize i = 1; i < n; ++i) {
        if (!is_finite(x[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (x[i] < mn) {
            mn = x[i];
        }
        if (x[i] > mx) {
            mx = x[i];
        }
    }
    const f64 delta = (mx - mn) * (keel::pow(alpha, -1.0 / as<f64>(n)) - 1.0);
    return Fit2Result{mn, mx, mn - delta, mn, mx, mx + delta};
}

Result<Fit1Result> binofit_scalar(f64 k, f64 n, f64 alpha) noexcept {
    if (!(n > 0.0) || !is_finite(n) || keel::floor(n) != n || !(k >= 0.0 && k <= n) ||
        !is_finite(k) || keel::floor(k) != k || !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 p1 = k / n;
    const f64 ci_lo = (k == 0.0) ? 0.0 : beta_inv(0.5 * alpha, k, n - k + 1.0);
    const f64 ci_hi = (k == n) ? 1.0 : beta_inv(1.0 - 0.5 * alpha, k + 1.0, n - k);
    return Fit1Result{p1, ci_lo, ci_hi};
}

Result<Fit1Result> raylfit(ArrayRef<f64> x, f64 alpha) noexcept {
    const usize n = x.size();
    if (n == 0 || !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    f64 s2 = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!(x[i] >= 0.0) || !is_finite(x[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
        s2 += x[i] * x[i];
    }
    const f64 two_n = 2.0 * as<f64>(n);
    const f64 sigma = keel::sqrt(s2 / two_n);
    const f64 chi_u = chi2_inv(1.0 - 0.5 * alpha, two_n);
    const f64 chi_l = chi2_inv(0.5 * alpha, two_n);
    return Fit1Result{sigma, sigma * keel::sqrt(two_n / chi_u), sigma * keel::sqrt(two_n / chi_l)};
}

// ============================================================================
// Negative Log-Likelihoods
// ============================================================================

f64 normlike(f64 mu, f64 sigma, ArrayRef<f64> x, ArrayRef<u8> cens, ArrayRef<f64> freq) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return 0.0;
    }
    if (!(sigma > 0.0) || is_nan(mu)) {
        return keel::kNaN;
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return keel::kNaN;
    }
    const f64 inv_s = 1.0 / sigma;
    const f64 inv_2s2 = 0.5 * inv_s * inv_s;
    const f64 log_s = keel::log(sigma);
    const f64 half_log2pi = 0.5 * kLog2Pi;
    f64 nl = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (is_nan(xi)) {
            return keel::kNaN;
        }
        const f64 d = xi - mu;
        const bool is_cens = use_c && (cens[i] != 0u);
        if (is_cens) {
            nl += w * neg_log_norm_surv(d * inv_s);
        } else {
            nl += w * (log_s + half_log2pi + d * d * inv_2s2);
        }
    }
    return nl;
}

f64 explike(f64 mu, ArrayRef<f64> x, ArrayRef<u8> cens, ArrayRef<f64> freq) noexcept {
    return explike_impl(mu, x, cens, freq);
}

Result<ExplikeResult> explike_with_avar(f64 mu, ArrayRef<f64> x, ArrayRef<u8> cens,
                                        ArrayRef<f64> freq) noexcept {
    const usize n = x.size();
    if (n == 0 || !(mu > 0.0) || !is_finite(mu)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 inv_mu = 1.0 / mu;
    const f64 inv_mu2 = inv_mu * inv_mu;
    const f64 inv_mu3 = inv_mu2 * inv_mu;
    const f64 log_mu = keel::log(mu);

    f64 nl = 0.0;
    f64 info = 0.0;
    bool any = false;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (!(w >= 0.0) || !is_finite(w)) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (!(xi >= 0.0) || !is_finite(xi)) {
            return Error{ErrorCode::InvalidArgument};
        }
        any = true;
        const bool is_cens = use_c && (cens[i] != 0u);
        if (is_cens) {
            nl += w * (xi * inv_mu);
            info += w * (2.0 * xi * inv_mu3);
        } else {
            nl += w * (log_mu + xi * inv_mu);
            info += w * (-inv_mu2 + 2.0 * xi * inv_mu3);
        }
    }
    if (!any) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!(info > 0.0) || !is_finite(info)) {
        return Error{ErrorCode::Singular};
    }
    return ExplikeResult{nl, 1.0 / info};
}

f64 lognlike(f64 mu, f64 sigma, ArrayRef<f64> x, ArrayRef<u8> cens, ArrayRef<f64> freq) noexcept {
    const f64 nanv = keel::kNaN;
    const usize n = x.size();
    if (n == 0) {
        return 0.0;
    }
    if (!(sigma > 0.0) || is_nan(mu)) {
        return nanv;
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return nanv;
    }

    const f64 inv_s = 1.0 / sigma;
    const f64 inv_2s2 = 0.5 * inv_s * inv_s;
    const f64 log_s = keel::log(sigma);
    const f64 half_l2pi = 0.5 * kLog2Pi;

    f64 nl = 0.0;
    bool any = false;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (!(xi > 0.0)) {
            return nanv;
        }
        any = true;
        const f64 lx = keel::log(xi);
        const f64 d = lx - mu;
        const bool is_cens = use_c && (cens[i] != 0u);
        if (!is_cens) {
            nl += w * (lx + log_s + half_l2pi + d * d * inv_2s2);
        } else {
            nl += w * neg_log_norm_surv(d * inv_s);
        }
    }
    return any ? nl : 0.0;
}

Result<LognlikeResult> lognlike_with_avar(f64 mu, f64 sigma, ArrayRef<f64> x, ArrayRef<u8> cens,
                                          ArrayRef<f64> freq) noexcept {
    const usize n = x.size();
    if (n == 0 || !(sigma > 0.0) || !is_finite(sigma) || !is_finite(mu)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }

    const f64 inv_s = 1.0 / sigma;
    const f64 inv_s2 = inv_s * inv_s;
    const f64 inv_s3 = inv_s2 * inv_s;
    const f64 inv_s4 = inv_s2 * inv_s2;
    const f64 inv_2s2 = 0.5 * inv_s2;
    const f64 log_s = keel::log(sigma);
    const f64 half_l2pi = 0.5 * kLog2Pi;

    f64 nl = 0.0;
    f64 i00 = 0.0;
    f64 i01 = 0.0;
    f64 i11 = 0.0;
    bool any = false;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (!(w >= 0.0) || !is_finite(w)) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (!(xi > 0.0) || !is_finite(xi)) {
            return Error{ErrorCode::InvalidArgument};
        }
        any = true;
        const f64 lx = keel::log(xi);
        const f64 d = lx - mu;
        const f64 z = d * inv_s;
        const bool is_cens = use_c && (cens[i] != 0u);
        if (!is_cens) {
            nl += w * (lx + log_s + half_l2pi + d * d * inv_2s2);
            i00 += w * inv_s2;
            i11 += w * (-inv_s2 + 3.0 * d * d * inv_s4);
            i01 += w * 2.0 * d * inv_s3;
        } else {
            nl += w * neg_log_norm_surv(z);
            const f64 h = inv_mills(z);
            const f64 hp = h * (h - z);
            i00 += w * hp * inv_s2;
            i11 += w * (2.0 * z * h + z * z * hp) * inv_s2;
            i01 += w * (z * hp + h) * inv_s2;
        }
    }
    if (!any) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 det = i00 * i11 - i01 * i01;
    if (det == 0.0 || !is_finite(det)) {
        return Error{ErrorCode::Singular};
    }
    const f64 inv = 1.0 / det;
    if (!is_finite(inv)) {
        return Error{ErrorCode::Singular};
    }
    LognlikeResult res{};
    res.nll = nl;
    res.avar[0] = i11 * inv;
    res.avar[1] = -i01 * inv;
    res.avar[2] = -i01 * inv;
    res.avar[3] = i00 * inv;
    return res;
}

f64 gamlike(f64 a, f64 b, ArrayRef<f64> x, ArrayRef<u8> cens, ArrayRef<f64> freq) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return keel::kInf;
    }
    if (!(a > 0.0) || !(b > 0.0) || !is_finite(a) || !is_finite(b)) {
        return keel::kNaN;
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return keel::kNaN;
    }
    const f64 lg_a = stem::specfun::gammaln(a);
    const f64 a_lb = a * keel::log(b);
    f64 nl = 0.0;
    bool any = false;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (!(w >= 0.0) || !is_finite(w)) {
            return keel::kNaN;
        }
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (is_nan(xi)) {
            return keel::kNaN;
        }
        if (xi <= 0.0) {
            return keel::kInf;
        }
        any = true;
        const bool is_cens = use_c && (cens[i] != 0u);
        if (!is_cens) {
            nl += w * (-(a - 1.0) * keel::log(xi) + xi / b + a_lb + lg_a);
        } else {
            const f64 q = stem::specfun::gammainc_upper(xi / b, a);
            if (!(q > 0.0)) {
                return keel::kInf;
            }
            nl -= w * keel::log(q);
        }
    }
    return any ? nl : 0.0;
}

Result<Like2Result> gamlike_with_avar(f64 a, f64 b, ArrayRef<f64> x, ArrayRef<u8> cens,
                                      ArrayRef<f64> freq) noexcept {
    const usize n = x.size();
    if (n == 0 || !(a > 0.0) || !(b > 0.0) || !is_finite(a) || !is_finite(b)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 lg_a = stem::specfun::gammaln(a);
    const f64 a_lb = a * keel::log(b);
    const f64 tri_a = trigamma_exact(a);
    const f64 inv_b = 1.0 / b;
    const f64 inv_b2 = inv_b * inv_b;
    const f64 inv_b3 = inv_b2 * inv_b;
    f64 nl = 0.0;
    f64 h00 = 0.0;
    f64 h01 = 0.0;
    f64 h11 = 0.0;
    bool any = false;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (!(w >= 0.0) || !is_finite(w)) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (!(xi > 0.0) || !is_finite(xi)) {
            return Error{ErrorCode::InvalidArgument};
        }
        any = true;
        const bool is_cens = use_c && (cens[i] != 0u);
        if (!is_cens) {
            nl += w * (-(a - 1.0) * keel::log(xi) + xi * inv_b + a_lb + lg_a);
            h00 += w * tri_a;
            h01 += w * inv_b;
            h11 += w * (-a * inv_b2 + 2.0 * xi * inv_b3);
        } else {
            const f64 z = xi * inv_b;
            const f64 q = stem::specfun::gammainc_upper(z, a);
            if (!(q > 0.0)) {
                return Error{ErrorCode::InvalidArgument};
            }
            nl -= w * keel::log(q);
            f64 r = 0.0, m1 = 0.0, m2 = 0.0;
            if (!gam_cens_moments(a, z, r, m1, m2)) {
                return Error{ErrorCode::Singular};
            }
            h00 += w * (tri_a - (m2 - m1 * m1));
            h01 += w * (-(z * inv_b) * r * (keel::log(z) - m1));
            h11 += w * ((r * z * inv_b2) * (a + 1.0 - z + z * r));
        }
    }
    if (!any || !is_finite(nl)) {
        return Error{ErrorCode::InvalidArgument};
    }
    Like2Result res{};
    res.nll = nl;
    if (!invert_sym_2x2(h00, h01, h11, res.avar)) {
        return Error{ErrorCode::Singular};
    }
    return res;
}

f64 betalike(f64 a, f64 b, ArrayRef<f64> x) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return keel::kInf;
    }
    if (!(a > 0.0) || !(b > 0.0)) {
        return keel::kNaN;
    }
    f64 sum_log = 0.0;
    f64 sum_log1m = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!(x[i] > 0.0 && x[i] < 1.0)) {
            return keel::kNaN;
        }
        sum_log += keel::log(x[i]);
        sum_log1m += keel::log1p(-x[i]);
    }
    const f64 log_beta = stem::specfun::betaln(a, b);
    return -(a - 1.0) * sum_log - (b - 1.0) * sum_log1m + as<f64>(n) * log_beta;
}

Result<Like2Result> betalike_with_avar(f64 a, f64 b, ArrayRef<f64> x) noexcept {
    const f64 nl = betalike(a, b, x);
    if (!is_finite(nl) || x.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 psi_ab = stem::specfun::psi(a + b);
    const f64 d0 = stem::specfun::psi(a) - psi_ab;
    const f64 d1 = stem::specfun::psi(b) - psi_ab;
    f64 i00 = 0.0;
    f64 i01 = 0.0;
    f64 i11 = 0.0;
    for (usize i = 0; i < x.size(); ++i) {
        const f64 g0 = d0 - keel::log(x[i]);
        const f64 g1 = d1 - keel::log1p(-x[i]);
        i00 += g0 * g0;
        i01 += g0 * g1;
        i11 += g1 * g1;
    }
    Like2Result res{};
    res.nll = nl;
    if (!invert_sym_2x2(i00, i01, i11, res.avar)) {
        return Error{ErrorCode::Singular};
    }
    return res;
}

f64 wbllike(f64 scale, f64 shape, ArrayRef<f64> x, ArrayRef<u8> cens,
            ArrayRef<f64> freq) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return 0.0;
    }
    if (!(scale > 0.0) || !(shape > 0.0)) {
        return keel::kNaN;
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return keel::kNaN;
    }
    const f64 log_a = keel::log(scale);
    const f64 log_k = keel::log(shape);
    f64 nl = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (!(xi > 0.0)) {
            return keel::kNaN;
        }
        const f64 pow_term = keel::pow(xi / scale, shape);
        const bool is_cens = use_c && (cens[i] != 0u);
        if (is_cens) {
            nl += w * pow_term;
        } else {
            nl += w * (-log_k + shape * log_a - (shape - 1.0) * keel::log(xi) + pow_term);
        }
    }
    return nl;
}

Result<Like2Result> wbllike_with_avar(f64 scale, f64 shape, ArrayRef<f64> x, ArrayRef<u8> cens,
                                      ArrayRef<f64> freq) noexcept {
    const usize n = x.size();
    if (n == 0 || !(scale > 0.0) || !(shape > 0.0) || !is_finite(scale) || !is_finite(shape)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 inv_a = 1.0 / scale;
    const f64 inv_a2 = inv_a * inv_a;
    const f64 inv_b2 = 1.0 / (shape * shape);
    const f64 log_a = keel::log(scale);
    const f64 log_b = keel::log(shape);
    f64 nl = 0.0;
    f64 h00 = 0.0;
    f64 h01 = 0.0;
    f64 h11 = 0.0;
    bool any = false;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (!(w >= 0.0) || !is_finite(w)) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (!(xi > 0.0) || !is_finite(xi)) {
            return Error{ErrorCode::InvalidArgument};
        }
        any = true;
        const f64 lx = keel::log(xi);
        const f64 lt = lx - log_a;
        const f64 t = keel::exp(shape * lt);
        const f64 u = (use_c && cens[i] != 0u) ? 0.0 : 1.0;
        nl += w * (u * (-log_b + shape * log_a - (shape - 1.0) * lx) + t);
        h00 += w * (-u * shape * inv_a2 + shape * (shape + 1.0) * inv_a2 * t);
        h11 += w * (u * inv_b2 + t * lt * lt);
        h01 += w * (u * inv_a - (1.0 + shape * lt) * inv_a * t);
    }
    if (!any || !is_finite(nl)) {
        return Error{ErrorCode::InvalidArgument};
    }
    Like2Result res{};
    res.nll = nl;
    if (!invert_sym_2x2(h00, h01, h11, res.avar)) {
        return Error{ErrorCode::Singular};
    }
    return res;
}

f64 evlike(f64 mu, f64 sigma, ArrayRef<f64> x, ArrayRef<u8> cens, ArrayRef<f64> freq) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return 0.0;
    }
    if (!(sigma > 0.0) || is_nan(mu)) {
        return keel::kNaN;
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return keel::kNaN;
    }
    const f64 inv_s = 1.0 / sigma;
    const f64 log_s = keel::log(sigma);
    f64 nl = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (is_nan(xi)) {
            return keel::kNaN;
        }
        const f64 z = (xi - mu) * inv_s;
        const f64 ez = keel::exp(z);
        const bool is_cens = use_c && (cens[i] != 0u);
        if (is_cens) {
            nl += w * ez;
        } else {
            nl += w * (log_s - z + ez);
        }
    }
    return nl;
}

Result<Like2Result> evlike_with_avar(f64 mu, f64 sigma, ArrayRef<f64> x, ArrayRef<u8> cens,
                                     ArrayRef<f64> freq) noexcept {
    const usize n = x.size();
    if (n == 0 || !(sigma > 0.0) || !is_finite(sigma) || !is_finite(mu)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool use_c = !cens.empty();
    const bool use_f = !freq.empty();
    if ((use_c && cens.size() != n) || (use_f && freq.size() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 inv_s = 1.0 / sigma;
    const f64 inv_s2 = inv_s * inv_s;
    const f64 log_s = keel::log(sigma);
    f64 nl = 0.0;
    f64 h00 = 0.0;
    f64 h01 = 0.0;
    f64 h11 = 0.0;
    bool any = false;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_f ? freq[i] : 1.0;
        if (!(w >= 0.0) || !is_finite(w)) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (!is_finite(xi)) {
            return Error{ErrorCode::InvalidArgument};
        }
        any = true;
        const f64 z = (xi - mu) * inv_s;
        const f64 ez = keel::exp(z);
        const f64 u = (use_c && cens[i] != 0u) ? 0.0 : 1.0;
        nl += w * (u * (log_s - z) + ez);
        h00 += w * ez * inv_s2;
        h01 += w * (-u + (z + 1.0) * ez) * inv_s2;
        h11 += w * (-u - 2.0 * u * z + z * (z + 2.0) * ez) * inv_s2;
    }
    if (!any || !is_finite(nl)) {
        return Error{ErrorCode::InvalidArgument};
    }
    Like2Result res{};
    res.nll = nl;
    if (!invert_sym_2x2(h00, h01, h11, res.avar)) {
        return Error{ErrorCode::Singular};
    }
    return res;
}

f64 gevlike(f64 k, f64 sigma, f64 mu, ArrayRef<f64> x) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return keel::kInf;
    }
    if (!(sigma > 0.0) || is_nan(k) || is_nan(mu)) {
        return keel::kNaN;
    }
    if (k == 0.0) {
        f64 sz = 0.0;
        f64 sexp = 0.0;
        for (usize i = 0; i < n; ++i) {
            if (is_nan(x[i])) {
                return keel::kNaN;
            }
            const f64 z = (x[i] - mu) / sigma;
            sz += z;
            sexp += keel::exp(-z);
        }
        return as<f64>(n) * keel::log(sigma) + sz + sexp;
    }
    f64 slog_t = 0.0;
    f64 st_invk = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (is_nan(x[i])) {
            return keel::kNaN;
        }
        const f64 z = (x[i] - mu) / sigma;
        const f64 kz = k * z;
        if (kz <= -1.0) {
            return keel::kNaN;
        }
        const f64 lt = keel::log1p(kz);
        slog_t += lt;
        st_invk += keel::exp(-lt / k);
    }
    return as<f64>(n) * keel::log(sigma) + (1.0 / k + 1.0) * slog_t + st_invk;
}

Result<Like3Result> gevlike_with_avar(f64 k, f64 sigma, f64 mu, ArrayRef<f64> x) noexcept {
    const f64 nl = gevlike(k, sigma, mu, x);
    if (!is_finite(nl) || x.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    Like3Result res{};
    res.nll = nl;
    if (keel::abs(k) < 1e-6) {
        fill_fd_avar3(res.avar, k, sigma, mu, nl,
                      [&](f64 pk, f64 ps, f64 pm) noexcept { return gevlike(pk, ps, pm, x); });
        return res;
    }
    const usize n = x.size();
    const f64 inv_s = 1.0 / sigma;
    const f64 inv_s2 = inv_s * inv_s;
    const f64 inv_k = 1.0 / k;
    const f64 inv_k2 = inv_k * inv_k;
    const f64 inv_k3 = inv_k2 * inv_k;
    f64 h[3][3]{};
    h[1][1] = -as<f64>(n) * inv_s2;
    for (usize i = 0; i < n; ++i) {
        const f64 z = (x[i] - mu) * inv_s;
        const f64 kz = k * z;
        const f64 t = 1.0 + kz;
        const f64 lt = keel::log1p(kz);
        const f64 u = z / t;
        const f64 inv_t = 1.0 / t;
        const f64 w = keel::exp(-lt * inv_k);
        const f64 pk = lt * inv_k2 - u * inv_k;
        const f64 ps = u * inv_s;
        const f64 pm = inv_s * inv_t;
        const f64 pkk = -2.0 * lt * inv_k3 + 2.0 * u * inv_k2 + u * u * inv_k;
        const f64 pss = -u * (1.0 + inv_t) * inv_s2;
        const f64 pmm = k * inv_s2 * inv_t * inv_t;
        const f64 pks = -u * u * inv_s;
        const f64 pkm = -u * inv_s * inv_t;
        const f64 psm = -inv_s2 * inv_t * inv_t;
        h[0][0] += 2.0 * lt * inv_k3 - 2.0 * u * inv_k2 - (1.0 + inv_k) * u * u + w * (pkk + pk * pk);
        h[1][1] += (k + 1.0) * u * (1.0 + inv_t) * inv_s2 + w * (pss + ps * ps);
        h[2][2] += -(k + 1.0) * k * inv_s2 * inv_t * inv_t + w * (pmm + pm * pm);
        h[0][1] += (-u + (k + 1.0) * u * u) * inv_s + w * (pks + pk * ps);
        h[0][2] += (-1.0 + (k + 1.0) * u) * inv_s * inv_t + w * (pkm + pk * pm);
        h[1][2] += (k + 1.0) * inv_s2 * inv_t * inv_t + w * (psm + ps * pm);
    }
    h[1][0] = h[0][1];
    h[2][0] = h[0][2];
    h[2][1] = h[1][2];
    if (!invert_sym_3x3(h, res.avar)) {
        return Error{ErrorCode::Singular};
    }
    return res;
}

f64 gplike(f64 k, f64 sigma, ArrayRef<f64> x) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return keel::kInf;
    }
    if (sigma == 0.0 || is_nan(sigma) || is_nan(k)) {
        return keel::kNaN;
    }
    if (sigma < 0.0) {
        return -keel::kInf;
    }
    if (k == 0.0) {
        f64 sx = 0.0;
        for (usize i = 0; i < n; ++i) {
            if (is_nan(x[i])) {
                return keel::kNaN;
            }
            sx += x[i];
        }
        return as<f64>(n) * keel::log(sigma) + sx / sigma;
    }
    f64 slog_t = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (is_nan(x[i])) {
            return keel::kNaN;
        }
        const f64 kz = k * x[i] / sigma;
        if (kz <= -1.0) {
            return keel::kInf;
        }
        slog_t += keel::log1p(kz);
    }
    return as<f64>(n) * keel::log(sigma) + (1.0 / k + 1.0) * slog_t;
}

Result<Like2Result> gplike_with_avar(f64 k, f64 sigma, ArrayRef<f64> x) noexcept {
    const f64 nl = gplike(k, sigma, x);
    if (!is_finite(nl) || x.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = x.size();
    const f64 inv_s = 1.0 / sigma;
    const f64 inv_s2 = inv_s * inv_s;
    f64 h00 = 0.0;
    f64 h01 = 0.0;
    f64 h11 = -as<f64>(n) * inv_s2;
    if (keel::abs(k) < 1e-7) {
        for (usize i = 0; i < n; ++i) {
            const f64 z = x[i] * inv_s;
            const f64 z2 = z * z;
            h00 += (2.0 / 3.0) * z2 * z - z2;
            h01 += (-z + z2) * inv_s;
            h11 += 2.0 * z * inv_s2;
        }
    } else {
        const f64 inv_k = 1.0 / k;
        const f64 inv_k2 = inv_k * inv_k;
        const f64 inv_k3 = inv_k2 * inv_k;
        for (usize i = 0; i < n; ++i) {
            const f64 z = x[i] * inv_s;
            const f64 kz = k * z;
            const f64 t = 1.0 + kz;
            const f64 lt = keel::log1p(kz);
            const f64 u = z / t;
            h00 += 2.0 * lt * inv_k3 - 2.0 * u * inv_k2 - (1.0 + inv_k) * u * u;
            h01 += (-u + (k + 1.0) * u * u) * inv_s;
            h11 += (k + 1.0) * u * (1.0 + 1.0 / t) * inv_s2;
        }
    }
    Like2Result res{};
    res.nll = nl;
    if (!invert_sym_2x2(h00, h01, h11, res.avar)) {
        return Error{ErrorCode::Singular};
    }
    return res;
}

} // namespace stem::stats
