#include "stem/stats.h"

#include "keel/math.h"
#include "stats_constants.h"
#include "stem/specfun.h"

using namespace keel;

namespace stem::stats {

// ============================================================================
// 1. Normal
// ============================================================================

f64 norm_pdf(f64 x, f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(mu)) return keel::kNaN;
    if (is_inf(x) && is_finite(mu)) return 0.0;
    const f64 d = (x - mu) / sigma;
    return keel::exp(-0.5 * d * d) / (sigma * keel::kSqrt2Pi);
}

f64 norm_cdf(f64 x, f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(mu)) return keel::kNaN;
    if (is_inf(x) && is_finite(mu)) return (x > 0.0) ? 1.0 : 0.0;
    return 0.5 * stem::specfun::erfc(-(x - mu) / (sigma * keel::kSqrt2));
}

f64 norm_inv(f64 p, f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(mu) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (p == 0.0) return -keel::kInf;
    if (p == 1.0) return keel::kInf;
    return mu + sigma * keel::kSqrt2 * stem::specfun::erfinv(2.0 * p - 1.0);
}

Moments norm_stat(f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(mu)) return {keel::kNaN, keel::kNaN};
    return {mu, sigma * sigma};
}

// ============================================================================
// 2. Student's t
// ============================================================================

f64 t_pdf(f64 x, f64 nu) noexcept {
    if (!(nu > 0.0) || is_nan(x)) return keel::kNaN;
    if (is_inf(nu)) return norm_pdf(x, 0.0, 1.0);
    if (is_inf(x)) return 0.0;
    f64 log_norm = 0.0;
    if (nu >= 1e7) {
        // Asymptotic expansion of log(Gamma((nu+1)/2) / (sqrt(nu*pi) * Gamma(nu/2)))
        // avoids catastrophic cancellation in gammaln for huge nu.
        const f64 inv_nu = 1.0 / nu;
        log_norm = -stem::stats::detail::kHalfLog2Pi - 0.25 * inv_nu + (1.0 / 24.0) * inv_nu * inv_nu * inv_nu;
    } else {
        log_norm =
            stem::specfun::gammaln(0.5 * (nu + 1.0)) - stem::specfun::gammaln(0.5 * nu) - 0.5 * keel::log(nu * keel::kPi);
    }
    const f64 exponent = -0.5 * (nu + 1.0);
    const f64 r = x / keel::sqrt(nu);
    return keel::exp(log_norm + exponent * keel::log1p(r * r));
}

f64 t_cdf(f64 x, f64 nu) noexcept {
    if (!(nu > 0.0) || is_nan(x)) return keel::kNaN;
    if (is_inf(nu)) return norm_cdf(x, 0.0, 1.0);
    if (is_inf(x)) return (x > 0.0) ? 1.0 : 0.0;
    const f64 r = x / keel::sqrt(nu);
    const f64 z = 1.0 / (1.0 + r * r);
    const f64 iz = stem::specfun::betainc(z, 0.5 * nu, 0.5);
    return (x >= 0.0) ? (1.0 - 0.5 * iz) : (0.5 * iz);
}

f64 t_inv(f64 p, f64 nu) noexcept {
    if (!(nu > 0.0) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (p == 0.0) return -keel::kInf;
    if (p == 1.0) return keel::kInf;
    if (is_inf(nu)) return norm_inv(p, 0.0, 1.0);
    const f64 q = (p >= 0.5) ? (2.0 * (1.0 - p)) : (2.0 * p);
    const f64 z = stem::specfun::betaincinv(q, 0.5 * nu, 0.5);
    if (z <= 0.0) return (p >= 0.5) ? keel::kInf : -keel::kInf;
    const f64 mag = keel::sqrt(nu * (1.0 / z - 1.0));
    return (p >= 0.5) ? mag : -mag;
}

Moments t_stat(f64 nu) noexcept {
    if (!(nu > 0.0)) return {keel::kNaN, keel::kNaN};
    const f64 m = (nu > 1.0) ? 0.0 : keel::kNaN;
    const f64 v = (nu > 2.0) ? (is_inf(nu) ? 1.0 : (nu / (nu - 2.0))) : keel::kNaN;
    return {m, v};
}

// ============================================================================
// 3. Chi-squared
// ============================================================================

f64 chi2_pdf(f64 x, f64 k) noexcept {
    if (is_nan(x) || is_nan(k) || k < 0.0) return keel::kNaN;
    if (k == 0.0) return (x == 0.0) ? keel::kInf : 0.0;
    if (x < 0.0 || is_inf(x)) return 0.0;
    if (x == 0.0) {
        if (k == 2.0) return 0.5;
        return (k > 2.0) ? 0.0 : keel::kInf;
    }
    const f64 half_k = 0.5 * k;
    const f64 log_norm = -half_k * keel::log(2.0) - stem::specfun::gammaln(half_k);
    return keel::exp(log_norm + (half_k - 1.0) * keel::log(x) - 0.5 * x);
}

f64 chi2_cdf(f64 x, f64 k) noexcept {
    if (is_nan(k) || k < 0.0 || is_nan(x)) return keel::kNaN;
    if (k == 0.0) return (x >= 0.0) ? 1.0 : 0.0;
    if (x <= 0.0) return 0.0;
    if (is_inf(x)) return 1.0;
    return stem::specfun::gammainc(0.5 * x, 0.5 * k);
}

f64 chi2_inv(f64 p, f64 k) noexcept {
    if (is_nan(k) || k < 0.0 || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (k == 0.0) return 0.0;
    return 2.0 * stem::specfun::gammaincinv(p, 0.5 * k);
}

Moments chi2_stat(f64 k) noexcept {
    if (!(k > 0.0)) return {keel::kNaN, keel::kNaN};
    return {k, 2.0 * k};
}

// ============================================================================
// 4. Fisher F
// ============================================================================

f64 f_pdf(f64 x, f64 v1, f64 v2) noexcept {
    if (!(v1 > 0.0) || !(v2 > 0.0) || is_nan(x)) return keel::kNaN;
    if (x < 0.0 || is_inf(x)) return 0.0;
    if (x == 0.0) {
        if (v1 < 2.0) return keel::kInf;
        if (v1 == 2.0) return 1.0;
        return 0.0;
    }
    const f64 a = 0.5 * v1;
    const f64 b = 0.5 * v2;
    const f64 lb = stem::specfun::betaln(a, b);
    const f64 lv1 = keel::log(v1);
    const f64 lv2 = keel::log(v2);
    const f64 lp = a * lv1 + b * lv2 + (a - 1.0) * keel::log(x) - (a + b) * keel::log(v2 + v1 * x) - lb;
    return keel::exp(lp);
}

f64 f_cdf(f64 x, f64 v1, f64 v2) noexcept {
    if (!(v1 > 0.0) || !(v2 > 0.0) || is_nan(x)) return keel::kNaN;
    if (x <= 0.0) return 0.0;
    if (is_inf(x)) return 1.0;
    const f64 z = (v1 * x) / (v1 * x + v2);
    return stem::specfun::betainc(z, 0.5 * v1, 0.5 * v2);
}

f64 f_inv(f64 p, f64 v1, f64 v2) noexcept {
    if (!(v1 > 0.0) || !(v2 > 0.0) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (p == 0.0) return 0.0;
    if (p == 1.0) return keel::kInf;
    const f64 z = stem::specfun::betaincinv(p, 0.5 * v1, 0.5 * v2);
    if (z <= 0.0) return 0.0;
    if (z >= 1.0) return keel::kInf;
    return (v2 / v1) * z / (1.0 - z);
}

Moments f_stat(f64 v1, f64 v2) noexcept {
    if (!(v1 > 0.0) || !(v2 > 0.0)) return {keel::kNaN, keel::kNaN};
    const f64 m = (v2 > 2.0) ? (v2 / (v2 - 2.0)) : keel::kNaN;
    f64 v = keel::kNaN;
    if (v2 > 4.0) {
        const f64 num = 2.0 * v2 * v2 * (v1 + v2 - 2.0);
        const f64 den = v1 * (v2 - 2.0) * (v2 - 2.0) * (v2 - 4.0);
        v = num / den;
    }
    return {m, v};
}

// ============================================================================
// 5. Gamma (shape a, scale b)
// ============================================================================

f64 gam_pdf(f64 x, f64 a, f64 b) noexcept {
    if (is_nan(x) || is_nan(a) || !(b > 0.0) || a < 0.0) return keel::kNaN;
    if (a == 0.0) return (x == 0.0) ? keel::kInf : 0.0;
    if (x < 0.0 || is_inf(x)) return 0.0;
    const f64 log_b = keel::log(b);
    const f64 lga = stem::specfun::gammaln(a);
    if (x == 0.0) {
        if (a < 1.0) return keel::kInf;
        if (a > 1.0) return 0.0;
        return keel::exp(-lga - log_b);
    }
    return keel::exp((a - 1.0) * keel::log(x) - x / b - a * log_b - lga);
}

f64 gam_cdf(f64 x, f64 a, f64 b) noexcept {
    if (is_nan(a) || a < 0.0 || !(b > 0.0) || is_nan(x)) return keel::kNaN;
    if (a == 0.0) return (x >= 0.0) ? 1.0 : 0.0;
    if (x <= 0.0) return 0.0;
    if (is_inf(x)) return 1.0;
    return stem::specfun::gammainc(x / b, a);
}

f64 gam_inv(f64 p, f64 a, f64 b) noexcept {
    if (is_nan(a) || a < 0.0 || !(b > 0.0) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (a == 0.0) return 0.0;
    return b * stem::specfun::gammaincinv(p, a);
}

Moments gam_stat(f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !(b > 0.0)) return {keel::kNaN, keel::kNaN};
    return {a * b, a * b * b};
}

// ============================================================================
// 6. Beta
// ============================================================================

f64 beta_pdf(f64 x, f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || is_nan(x)) return keel::kNaN;
    if (x < 0.0 || x > 1.0) return 0.0;
    const f64 lb = stem::specfun::betaln(a, b);
    if (x == 0.0) {
        if (a == 1.0) return keel::exp(-lb);
        return (a > 1.0) ? 0.0 : keel::kInf;
    }
    if (x == 1.0) {
        if (b == 1.0) return keel::exp(-lb);
        return (b > 1.0) ? 0.0 : keel::kInf;
    }
    return keel::exp((a - 1.0) * keel::log(x) + (b - 1.0) * keel::log1p(-x) - lb);
}

f64 beta_cdf(f64 x, f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || is_nan(x)) return keel::kNaN;
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    return stem::specfun::betainc(x, a, b);
}

f64 beta_inv(f64 p, f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    return stem::specfun::betaincinv(p, a, b);
}

Moments beta_stat(f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !(b > 0.0)) return {keel::kNaN, keel::kNaN};
    const f64 s = a + b;
    return {a / s, (a * b) / (s * s * (s + 1.0))};
}

// ============================================================================
// 7. Exponential (mean mu)
// ============================================================================

f64 exp_pdf(f64 x, f64 mu) noexcept {
    if (!(mu > 0.0) || is_nan(x)) return keel::kNaN;
    if (x < 0.0 || is_inf(x)) return 0.0;
    const f64 inv_mu = 1.0 / mu;
    return inv_mu * keel::exp(-x * inv_mu);
}

f64 exp_cdf(f64 x, f64 mu) noexcept {
    if (!(mu > 0.0) || is_nan(x)) return keel::kNaN;
    if (x <= 0.0) return 0.0;
    if (is_inf(x)) return 1.0;
    return -keel::expm1(-x / mu);
}

f64 exp_inv(f64 p, f64 mu) noexcept {
    if (!(mu > 0.0) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (p == 0.0) return 0.0;
    if (p >= 1.0) return keel::kInf;
    return -mu * keel::log1p(-p);
}

Moments exp_stat(f64 mu) noexcept {
    if (!(mu > 0.0)) return {keel::kNaN, keel::kNaN};
    return {mu, mu * mu};
}

// ============================================================================
// 8. Weibull (scale a, shape b)
// ============================================================================

f64 wbl_pdf(f64 x, f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || is_nan(x)) return keel::kNaN;
    if (x < 0.0 || is_inf(x)) return 0.0;
    if (x == 0.0) {
        if (b < 1.0) return keel::kInf;
        if (b > 1.0) return 0.0;
        return 1.0 / a;
    }
    const f64 r = x / a;
    const f64 lr = keel::log(r);
    const f64 rb = keel::exp(b * lr);
    if (!is_finite(rb)) return 0.0;
    return keel::exp(keel::log(b) - keel::log(a) + (b - 1.0) * lr - rb);
}

f64 wbl_cdf(f64 x, f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || is_nan(x)) return keel::kNaN;
    if (x <= 0.0) return 0.0;
    if (is_inf(x)) return 1.0;
    return -keel::expm1(-keel::pow(x / a, b));
}

f64 wbl_inv(f64 p, f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (p == 0.0) return 0.0;
    if (p >= 1.0) return keel::kInf;
    return a * keel::pow(-keel::log1p(-p), 1.0 / b);
}

Moments wbl_stat(f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !(b > 0.0)) return {keel::kNaN, keel::kNaN};
    const f64 g1 = stem::specfun::gamma(1.0 + 1.0 / b);
    const f64 g2 = stem::specfun::gamma(1.0 + 2.0 / b);
    return {a * g1, a * a * (g2 - g1 * g1)};
}

// ============================================================================
// 9. Lognormal
// ============================================================================

f64 logn_pdf(f64 x, f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(mu)) return keel::kNaN;
    if (x <= 0.0 || is_inf(x)) return 0.0;
    const f64 z = (keel::log(x) - mu) / sigma;
    return keel::exp(-0.5 * z * z) / (x * sigma * keel::kSqrt2Pi);
}

f64 logn_cdf(f64 x, f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(mu)) return keel::kNaN;
    if (x <= 0.0) return 0.0;
    if (is_inf(x)) return 1.0;
    return norm_cdf((keel::log(x) - mu) / sigma, 0.0, 1.0);
}

f64 logn_inv(f64 p, f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(mu) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (p == 0.0) return 0.0;
    if (p == 1.0) return keel::kInf;
    return keel::exp(mu + sigma * norm_inv(p, 0.0, 1.0));
}

Moments logn_stat(f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(mu)) return {keel::kNaN, keel::kNaN};
    const f64 s2 = sigma * sigma;
    return {keel::exp(mu + 0.5 * s2), keel::expm1(s2) * keel::exp(2.0 * mu + s2)};
}

// ============================================================================
// 10. Continuous Uniform
// ============================================================================

f64 unif_pdf(f64 x, f64 a, f64 b) noexcept {
    if (!(a < b) || is_nan(x)) return keel::kNaN;
    return (x >= a && x <= b) ? (1.0 / (b - a)) : 0.0;
}

f64 unif_cdf(f64 x, f64 a, f64 b) noexcept {
    if (!(a < b) || is_nan(x)) return keel::kNaN;
    if (x < a) return 0.0;
    if (x >= b) return 1.0;
    return (x - a) / (b - a);
}

f64 unif_inv(f64 p, f64 a, f64 b) noexcept {
    if (!(a < b) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    return a + p * (b - a);
}

Moments unif_stat(f64 a, f64 b) noexcept {
    if (!(a < b)) return {keel::kNaN, keel::kNaN};
    const f64 d = b - a;
    return {0.5 * (a + b), (d * d) / 12.0};
}

// ============================================================================
// 11. Rayleigh
// ============================================================================

f64 rayl_pdf(f64 x, f64 b) noexcept {
    if (!(b > 0.0) || is_nan(x)) return keel::kNaN;
    if (x < 0.0 || is_inf(x)) return 0.0;
    const f64 r = x / b;
    return (r / b) * keel::exp(-0.5 * r * r);
}

f64 rayl_cdf(f64 x, f64 b) noexcept {
    if (!(b > 0.0) || is_nan(x)) return keel::kNaN;
    if (x <= 0.0) return 0.0;
    if (is_inf(x)) return 1.0;
    const f64 r = x / b;
    return -keel::expm1(-0.5 * r * r);
}

f64 rayl_inv(f64 p, f64 b) noexcept {
    if (!(b > 0.0) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (p == 0.0) return 0.0;
    if (p >= 1.0) return keel::kInf;
    return b * keel::sqrt(-2.0 * keel::log1p(-p));
}

Moments rayl_stat(f64 b) noexcept {
    if (!(b > 0.0)) return {keel::kNaN, keel::kNaN};
    return {b * keel::sqrt(0.5 * keel::kPi), (2.0 - 0.5 * keel::kPi) * b * b};
}

// ============================================================================
// 12. Generalized Extreme Value (GEV)
// ============================================================================

f64 gev_pdf(f64 x, f64 k, f64 sigma, f64 mu) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(k) || is_nan(mu)) return keel::kNaN;
    if (is_inf(x)) return 0.0;
    const f64 inv_s = 1.0 / sigma;
    const f64 z = (x - mu) * inv_s;
    if (k == 0.0) {
        if (z < -709.0) return 0.0;
        return inv_s * keel::exp(-z - keel::exp(-z));
    }
    const f64 kz = k * z;
    if (kz <= -1.0) return 0.0;
    const f64 log_t = keel::log1p(kz);
    const f64 log_tinvk = -log_t / k;
    if (log_tinvk > 709.0) return 0.0;
    return inv_s * keel::exp(-(1.0 / k + 1.0) * log_t - keel::exp(log_tinvk));
}

f64 gev_cdf(f64 x, f64 k, f64 sigma, f64 mu) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(k) || is_nan(mu)) return keel::kNaN;
    if (is_inf(x)) return (x > 0.0) ? 1.0 : 0.0;
    const f64 z = (x - mu) / sigma;
    if (k == 0.0) return keel::exp(-keel::exp(-z));
    const f64 kz = k * z;
    if (kz <= -1.0) return (k > 0.0) ? 0.0 : 1.0;
    return keel::exp(-keel::exp(-keel::log1p(kz) / k));
}

f64 gev_inv(f64 p, f64 k, f64 sigma, f64 mu) noexcept {
    if (!(sigma > 0.0) || is_nan(k) || is_nan(mu) || is_nan(p) || p < 0.0 || p > 1.0) return keel::kNaN;
    if (p == 0.0) return (k > 0.0) ? (mu - sigma / k) : -keel::kInf;
    if (p == 1.0) return (k < 0.0) ? (mu - sigma / k) : keel::kInf;
    const f64 lnlp = keel::log(-keel::log(p));
    if (k == 0.0) return mu - sigma * lnlp;
    return mu + sigma * keel::expm1(-k * lnlp) / k;
}

Moments gev_stat(f64 k, f64 sigma, f64 mu) noexcept {
    if (!(sigma > 0.0) || is_nan(k) || is_nan(mu)) return {keel::kNaN, keel::kNaN};
    if (k == 0.0) return {mu + sigma * keel::kEulerGamma, sigma * sigma * stem::stats::detail::kPi2Over6};
    if (!(k < 1.0)) return {keel::kInf, keel::kInf};
    const f64 g1 = stem::specfun::gamma(1.0 - k);
    const f64 m = mu + sigma * (g1 - 1.0) / k;
    if (!(k < 0.5)) return {m, keel::kInf};
    const f64 g2 = stem::specfun::gamma(1.0 - 2.0 * k);
    return {m, (sigma * sigma / (k * k)) * (g2 - g1 * g1)};
}

// ============================================================================
// 13. Poisson
// ============================================================================

f64 poiss_pdf(f64 k, f64 lambda) noexcept {
    if (is_nan(lambda) || lambda < 0.0 || is_nan(k)) return keel::kNaN;
    if (k < 0.0 || !is_finite(k) || keel::floor(k) != k) return 0.0;
    if (lambda == 0.0) return (k == 0.0) ? 1.0 : 0.0;
    return keel::exp(k * keel::log(lambda) - lambda - stem::specfun::gammaln(k + 1.0));
}

f64 poiss_cdf(f64 k, f64 lambda) noexcept {
    if (is_nan(lambda) || lambda < 0.0 || is_nan(k)) return keel::kNaN;
    if (k < 0.0) return 0.0;
    if (lambda == 0.0) return 1.0;
    if (is_inf(k)) return 1.0;
    return stem::specfun::gammainc_upper(lambda, keel::floor(k) + 1.0);
}

f64 poiss_inv(f64 p, f64 lambda) noexcept {
    if (is_nan(lambda) || lambda < 0.0 || !is_finite(lambda) || is_nan(p) || p < 0.0 || p > 1.0) {
        return keel::kNaN;
    }
    if (p == 0.0) return 0.0;
    if (p >= 1.0) return keel::kInf;
    if (lambda == 0.0) return 0.0;

    const f64 tol = max(1e-13, p * 1e-13);
    const f64 target = p - tol;
    if (poiss_cdf(0.0, lambda) >= target) return 0.0;

    // Bracket [lo, hi] where poiss_cdf(lo) < target <= poiss_cdf(hi) using normal approximation.
    const f64 z = norm_inv(p, 0.0, 1.0);
    f64 guess = keel::floor(lambda + keel::sqrt(lambda) * z);
    if (guess < 1.0 || !is_finite(guess)) guess = 1.0;

    f64 lo = 0.0;
    f64 hi = guess;
    if (poiss_cdf(hi, lambda) >= target) {
        // Walk down a small step to bracket lo tightly.
        f64 step = max(1.0, keel::floor(keel::sqrt(lambda)));
        lo = max(0.0, hi - step);
        while (lo > 0.0 && poiss_cdf(lo, lambda) >= target) {
            hi = lo;
            step *= 2.0;
            lo = max(0.0, hi - step);
        }
    } else {
        lo = hi;
        f64 step = max(1.0, keel::floor(keel::sqrt(lambda)));
        hi = lo + step;
        while (poiss_cdf(hi, lambda) < target && hi < 1e15) {
            lo = hi;
            step *= 2.0;
            hi = lo + step;
        }
        if (poiss_cdf(hi, lambda) < target) return hi;
    }

    // Exact integer bisection on [lo, hi] (at most 53 iterations).
    for (i32 it = 0; it < 64 && hi - lo > 1.0; ++it) {
        const f64 mid = keel::floor(lo + 0.5 * (hi - lo));
        if (mid <= lo || mid >= hi) break;
        if (poiss_cdf(mid, lambda) >= target) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

Moments poiss_stat(f64 lambda) noexcept {
    if (!(lambda > 0.0)) return {keel::kNaN, keel::kNaN};
    return {lambda, lambda};
}

// ============================================================================
// 14. Binomial
// ============================================================================

f64 bino_pdf(f64 k, f64 n, f64 p) noexcept {
    if (is_nan(n) || !is_finite(n) || n < 0.0 || keel::floor(n) != n || is_nan(p) || p < 0.0 || p > 1.0 ||
        is_nan(k)) {
        return keel::kNaN;
    }
    if (k < 0.0 || k > n || !is_finite(k) || keel::floor(k) != k) return 0.0;
    if (p == 0.0) return (k == 0.0) ? 1.0 : 0.0;
    if (p == 1.0) return (k == n) ? 1.0 : 0.0;
    const f64 lc =
        stem::specfun::gammaln(n + 1.0) - stem::specfun::gammaln(k + 1.0) - stem::specfun::gammaln(n - k + 1.0);
    return keel::exp(lc + k * keel::log(p) + (n - k) * keel::log1p(-p));
}

f64 bino_cdf(f64 k, f64 n, f64 p) noexcept {
    if (is_nan(n) || !is_finite(n) || n < 0.0 || keel::floor(n) != n || is_nan(p) || p < 0.0 || p > 1.0 ||
        is_nan(k)) {
        return keel::kNaN;
    }
    if (k < 0.0) return 0.0;
    if (k >= n) return 1.0;
    if (p == 0.0) return 1.0;
    if (p == 1.0) return 0.0;
    const f64 kf = keel::floor(k);
    return stem::specfun::betainc(1.0 - p, n - kf, kf + 1.0);
}

f64 bino_inv(f64 q, f64 n, f64 p) noexcept {
    if (is_nan(n) || !is_finite(n) || n < 0.0 || keel::floor(n) != n || is_nan(p) || p < 0.0 || p > 1.0 ||
        is_nan(q) || q < 0.0 || q > 1.0) {
        return keel::kNaN;
    }
    if (q == 0.0) return 0.0;
    if (q >= 1.0) return n;
    if (n == 0.0) return 0.0;
    if (p == 0.0) return 0.0;
    if (p == 1.0) return n;

    const f64 tol = max(1e-13, q * 1e-13);
    const f64 target = q - tol;
    if (bino_cdf(0.0, n, p) >= target) return 0.0;

    // Exact integer binary search on [0, n] using bino_cdf (O(log n), zero underflow).
    f64 lo = 0.0;
    f64 hi = n;
    for (i32 it = 0; it < 64 && hi - lo > 1.0; ++it) {
        const f64 mid = keel::floor(lo + 0.5 * (hi - lo));
        if (mid <= lo || mid >= hi) break;
        if (bino_cdf(mid, n, p) >= target) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

Moments bino_stat(f64 n, f64 p) noexcept {
    if (is_nan(n) || !is_finite(n) || n < 0.0 || keel::floor(n) != n || is_nan(p) || p < 0.0 || p > 1.0) {
        return {keel::kNaN, keel::kNaN};
    }
    return {n * p, n * p * (1.0 - p)};
}

} // namespace stem::stats
