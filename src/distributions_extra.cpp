// stemcpp/stats/src/distributions_extra.cpp
// Pure zero-STL scalar PDF/PMF, CDF, ICDF, and Moments for:
//   GP, EV (Gumbel-min), Rician, Noncentral Chi-squared, Nakagami,
//   Geometric, Discrete Uniform, Negative Binomial, Hypergeometric.

#include "stem/stats.h"

#include "keel/math.h"
#include "stats_constants.h"
#include "stem/specfun.h"

using namespace keel;

namespace stem::stats {

namespace {

inline f64 log_choose(f64 a, f64 b) noexcept {
    if (b < 0.0 || b > a) {
        return -keel::kInf;
    }
    return stem::specfun::gammaln(a + 1.0) - stem::specfun::gammaln(b + 1.0) - stem::specfun::gammaln(a - b + 1.0);
}

inline bool hyge_params_ok(f64 m, f64 big_k, f64 n) noexcept {
    return is_finite(m) && is_finite(big_k) && is_finite(n) && m >= 0.0 && big_k >= 0.0 &&
           n >= 0.0 && keel::floor(m) == m && keel::floor(big_k) == big_k && keel::floor(n) == n && big_k <= m &&
           n <= m;
}

// Exponentially scaled modified Bessel function exp(-x) * I_nu(x) for x >= 0.
// Uses direct besseli for moderate x and Hankel's asymptotic series for large x
// to avoid Inf * 0 = NaN overflow in Rician and Noncentral Chi-squared densities.
f64 besseli_scaled(f64 nu, f64 x) noexcept {
    if (x < 0.0 || is_nan(x) || is_nan(nu)) {
        return keel::kNaN;
    }
    if (x == 0.0) {
        return (nu == 0.0) ? 1.0 : 0.0;
    }
    if (is_inf(x)) {
        return 0.0;
    }
    if (x < 650.0) {
        const f64 iv = stem::specfun::besseli(nu, x);
        if (is_finite(iv)) {
            return keel::exp(-x) * iv;
        }
    }
    // Hankel asymptotic expansion: exp(-x)*I_nu(x) ~ (1/sqrt(2*pi*x)) * sum (-1)^k a_k(nu) / x^k
    const f64 mu4 = 4.0 * nu * nu;
    f64 sum = 1.0;
    f64 term = 1.0;
    for (i32 k = 1; k <= 20; ++k) {
        const f64 odd = as<f64>(2 * k - 1);
        const f64 next_term = -term * (mu4 - odd * odd) / (8.0 * as<f64>(k) * x);
        if (keel::abs(next_term) > keel::abs(term) && k > 2) {
            break;
        }
        term = next_term;
        sum += term;
        if (keel::abs(term) <= 1e-16 * keel::abs(sum)) {
            break;
        }
    }
    return sum / keel::sqrt(2.0 * keel::kPi * x);
}

} // namespace

// ============================================================================
// Generalized Pareto GP(k, sigma, theta)
// ============================================================================

f64 gp_pdf(f64 x, f64 k, f64 sigma, f64 theta) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(k) || is_nan(theta)) {
        return keel::kNaN;
    }
    if (is_inf(x)) {
        return 0.0;
    }
    const f64 inv_s = 1.0 / sigma;
    const f64 z = (x - theta) * inv_s;
    if (z < 0.0) {
        return 0.0;
    }
    if (k == 0.0) {
        return inv_s * keel::exp(-z);
    }
    const f64 kz = k * z;
    if (kz <= -1.0) {
        return 0.0;
    }
    return inv_s * keel::exp((-1.0 / k - 1.0) * keel::log1p(kz));
}

f64 gp_cdf(f64 x, f64 k, f64 sigma, f64 theta) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(k) || is_nan(theta)) {
        return keel::kNaN;
    }
    if (is_inf(x)) {
        return (x > 0.0) ? 1.0 : 0.0;
    }
    const f64 z = (x - theta) / sigma;
    if (z <= 0.0) {
        return 0.0;
    }
    if (k == 0.0) {
        return -keel::expm1(-z);
    }
    const f64 kz = k * z;
    if (kz <= -1.0) {
        return (k > 0.0) ? 0.0 : 1.0;
    }
    return -keel::expm1(-keel::log1p(kz) / k);
}

f64 gp_inv(f64 p, f64 k, f64 sigma, f64 theta) noexcept {
    if (!(sigma > 0.0) || !(p >= 0.0 && p <= 1.0) || is_nan(k) || is_nan(theta)) {
        return keel::kNaN;
    }
    if (p == 0.0) {
        return theta;
    }
    if (p == 1.0) {
        return (k < 0.0) ? (theta - sigma / k) : keel::kInf;
    }
    const f64 ln1mp = keel::log1p(-p);
    if (k == 0.0) {
        return theta - sigma * ln1mp;
    }
    return theta + sigma * keel::expm1(-k * ln1mp) / k;
}

Moments gp_stat(f64 k, f64 sigma, f64 theta) noexcept {
    if (!(sigma > 0.0) || is_nan(k) || is_nan(theta)) {
        return {keel::kNaN, keel::kNaN};
    }
    if (!(k < 1.0)) {
        return {keel::kInf, keel::kInf};
    }
    const f64 m = theta + sigma / (1.0 - k);
    if (!(k < 0.5)) {
        return {m, keel::kInf};
    }
    const f64 v = sigma * sigma / ((1.0 - k) * (1.0 - k) * (1.0 - 2.0 * k));
    return {m, v};
}

// ============================================================================
// Type-I Extreme Value (Gumbel minimum) EV(mu, sigma)
// ============================================================================

f64 ev_pdf(f64 x, f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(mu)) {
        return keel::kNaN;
    }
    if (is_inf(x)) {
        return 0.0;
    }
    const f64 inv_s = 1.0 / sigma;
    const f64 t = (x - mu) * inv_s;
    if (t > 709.0) {
        return 0.0;
    }
    return inv_s * keel::exp(t - keel::exp(t));
}

f64 ev_cdf(f64 x, f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(x) || is_nan(mu)) {
        return keel::kNaN;
    }
    if (is_inf(x)) {
        return (x > 0.0) ? 1.0 : 0.0;
    }
    const f64 t = (x - mu) / sigma;
    return -keel::expm1(-keel::exp(t));
}

f64 ev_inv(f64 p, f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || !(p >= 0.0 && p <= 1.0) || is_nan(mu)) {
        return keel::kNaN;
    }
    if (p == 0.0) {
        return -keel::kInf;
    }
    if (p == 1.0) {
        return keel::kInf;
    }
    return mu + sigma * keel::log(-keel::log1p(-p));
}

Moments ev_stat(f64 mu, f64 sigma) noexcept {
    if (!(sigma > 0.0) || is_nan(mu)) {
        return {keel::kNaN, keel::kNaN};
    }
    return {mu - sigma * keel::kEulerGamma, sigma * sigma * stem::stats::detail::kPi2Over6};
}

// ============================================================================
// Rician(s, sigma)
// ============================================================================

f64 rice_pdf(f64 x, f64 s, f64 sigma) noexcept {
    if (!(sigma > 0.0) || !(s >= 0.0) || is_nan(x)) {
        return keel::kNaN;
    }
    if (x <= 0.0 || is_inf(x)) {
        return 0.0;
    }
    const f64 xs = x / sigma;
    const f64 ss = s / sigma;
    const f64 diff = xs - ss;
    const f64 i0_scaled = besseli_scaled(0.0, xs * ss);
    return (xs / sigma) * keel::exp(-0.5 * diff * diff) * i0_scaled;
}

f64 rice_cdf(f64 x, f64 s, f64 sigma) noexcept {
    if (!(sigma > 0.0) || !(s >= 0.0) || is_nan(x)) {
        return keel::kNaN;
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (is_inf(x)) {
        return 1.0;
    }
    return 1.0 - stem::specfun::marcumq(s / sigma, x / sigma, 1);
}

f64 rice_inv(f64 p, f64 s, f64 sigma) noexcept {
    if (!(sigma > 0.0) || !(s >= 0.0) || !(p >= 0.0 && p <= 1.0)) {
        return keel::kNaN;
    }
    if (p == 0.0) {
        return 0.0;
    }
    if (p == 1.0) {
        return keel::kInf;
    }
    const f64 a = s / sigma;
    f64 lo = 0.0;
    f64 hi = s + 8.0 * sigma;
    for (i32 iter = 0; iter < 50; ++iter) {
        if (1.0 - stem::specfun::marcumq(a, hi / sigma, 1) >= p) {
            break;
        }
        hi *= 2.0;
    }
    for (i32 iter = 0; iter < 80; ++iter) {
        const f64 mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) {
            return mid;
        }
        const f64 fval = 1.0 - stem::specfun::marcumq(a, mid / sigma, 1);
        if (fval < p) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

Moments rice_stat(f64 s, f64 sigma) noexcept {
    if (!(sigma > 0.0) || !(s >= 0.0)) {
        return {keel::kNaN, keel::kNaN};
    }
    if (s == 0.0) {
        return {sigma * keel::sqrt(keel::kPi / 2.0), sigma * sigma * (2.0 - keel::kPi / 2.0)};
    }
    const f64 ratio = s / sigma;
    const f64 sg2 = sigma * sigma;
    if (ratio > 1e4) {
        // Asymptotic expansion avoids catastrophic cancellation in 2*sg2 + s^2 - m^2.
        const f64 inv_r2 = 1.0 / (ratio * ratio);
        const f64 m = s * (1.0 + 0.5 * inv_r2 + 0.125 * inv_r2 * inv_r2);
        const f64 v = sg2 * (1.0 - 0.5 * inv_r2);
        return {m, v};
    }
    const f64 half = 0.25 * ratio * ratio;
    const f64 z = -2.0 * half;
    const f64 i0e = besseli_scaled(0.0, half);
    const f64 i1e = besseli_scaled(1.0, half);
    const f64 lag = (1.0 - z) * i0e - z * i1e;
    const f64 m = sigma * keel::sqrt(keel::kPi / 2.0) * lag;
    const f64 v = max(0.0, 2.0 * sg2 + s * s - m * m);
    return {m, v};
}

// ============================================================================
// Noncentral Chi-squared(k, lambda)
// ============================================================================

f64 ncx2_pdf(f64 x, f64 k, f64 lambda) noexcept {
    if (!(k > 0.0) || !(lambda >= 0.0) || is_nan(x)) {
        return keel::kNaN;
    }
    if (x < 0.0 || is_inf(x)) {
        return 0.0;
    }
    if (lambda == 0.0) {
        return chi2_pdf(x, k);
    }
    if (x == 0.0) {
        if (k < 2.0) {
            return keel::kInf;
        }
        if (k == 2.0) {
            return 0.5 * keel::exp(-0.5 * lambda);
        }
        return 0.0;
    }
    const f64 nu = 0.5 * (k - 2.0);
    const f64 sq_x = keel::sqrt(x);
    const f64 sq_l = keel::sqrt(lambda);
    const f64 arg = sq_l * sq_x;
    const f64 iv_scaled = besseli_scaled(nu, arg);
    const f64 diff = sq_x - sq_l;
    const f64 log_pref = -0.5 * diff * diff + 0.25 * (k - 2.0) * (keel::log(x) - keel::log(lambda));
    return 0.5 * keel::exp(log_pref) * iv_scaled;
}

f64 ncx2_cdf(f64 x, f64 k, f64 lambda) noexcept {
    if (!(k > 0.0) || !(lambda >= 0.0) || is_nan(x)) {
        return keel::kNaN;
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (is_inf(x)) {
        return 1.0;
    }
    if (lambda == 0.0) {
        return stem::specfun::gammainc(0.5 * x, 0.5 * k);
    }
    const f64 half_l = 0.5 * lambda;
    const f64 half_x = 0.5 * x;

    // Start from the Poisson mode j0 = floor(lambda / 2) and sum both upward and downward
    // so exp(-lambda / 2) never underflows for large lambda.
    const i64 j0 = as<i64>(keel::floor(half_l));
    const f64 dj0 = as<f64>(j0);
    const f64 p0 =
        (j0 == 0) ? keel::exp(-half_l) : keel::exp(dj0 * keel::log(half_l) - half_l - stem::specfun::gammaln(dj0 + 1.0));

    f64 sum = p0 * stem::specfun::gammainc(half_x, 0.5 * k + dj0);

    // Upward summation from j0 + 1.
    f64 pj = p0;
    for (i64 step = 1; step < 50000; ++step) {
        const i64 j = j0 + step;
        pj *= half_l / as<f64>(j);
        if (pj == 0.0) {
            break;
        }
        const f64 contrib = pj * stem::specfun::gammainc(half_x, 0.5 * k + as<f64>(j));
        sum += contrib;
        if (step > 5 && contrib < 1e-16 * (sum + 1e-300)) {
            break;
        }
    }

    // Downward summation from j0 - 1 to 0.
    pj = p0;
    for (i64 j = j0; j > 0; --j) {
        pj *= as<f64>(j) / half_l;
        if (pj == 0.0) {
            break;
        }
        const f64 contrib = pj * stem::specfun::gammainc(half_x, 0.5 * k + as<f64>(j - 1));
        sum += contrib;
        if (j0 - j > 5 && contrib < 1e-16 * (sum + 1e-300)) {
            break;
        }
    }

    return min(1.0, max(0.0, sum));
}

f64 ncx2_inv(f64 p, f64 k, f64 lambda) noexcept {
    if (!(k > 0.0) || !(lambda >= 0.0) || !(p >= 0.0 && p <= 1.0)) {
        return keel::kNaN;
    }
    if (p == 0.0) {
        return 0.0;
    }
    if (p == 1.0) {
        return keel::kInf;
    }
    if (lambda == 0.0) {
        return chi2_inv(p, k);
    }
    const f64 m = k + lambda;
    const f64 v = 2.0 * (k + 2.0 * lambda);
    f64 lo = 0.0;
    f64 hi = m + 10.0 * keel::sqrt(v) + 1.0;
    for (i32 iter = 0; iter < 50; ++iter) {
        if (ncx2_cdf(hi, k, lambda) >= p) {
            break;
        }
        hi *= 2.0;
    }
    for (i32 iter = 0; iter < 80; ++iter) {
        const f64 mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) {
            return mid;
        }
        if (ncx2_cdf(mid, k, lambda) < p) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

Moments ncx2_stat(f64 k, f64 lambda) noexcept {
    if (!(k > 0.0) || !(lambda >= 0.0)) {
        return {keel::kNaN, keel::kNaN};
    }
    return {k + lambda, 2.0 * (k + 2.0 * lambda)};
}

// ============================================================================
// Nakagami(mu, omega)
// ============================================================================

f64 naka_pdf(f64 x, f64 mu, f64 omega) noexcept {
    if (!(mu > 0.0) || !(omega > 0.0) || is_nan(x)) {
        return keel::kNaN;
    }
    if (x < 0.0 || is_inf(x)) {
        return 0.0;
    }
    const f64 log_c = keel::log(2.0) + mu * keel::log(mu / omega) - stem::specfun::gammaln(mu);
    if (x == 0.0) {
        if (mu < 0.5) {
            return keel::kInf;
        }
        return (mu == 0.5) ? keel::exp(log_c) : 0.0;
    }
    return keel::exp(log_c + (2.0 * mu - 1.0) * keel::log(x) - (mu / omega) * x * x);
}

f64 naka_cdf(f64 x, f64 mu, f64 omega) noexcept {
    if (!(mu > 0.0) || !(omega > 0.0) || is_nan(x)) {
        return keel::kNaN;
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (is_inf(x)) {
        return 1.0;
    }
    return stem::specfun::gammainc((mu / omega) * x * x, mu);
}

f64 naka_inv(f64 p, f64 mu, f64 omega) noexcept {
    if (!(mu > 0.0) || !(omega > 0.0) || !(p >= 0.0 && p <= 1.0)) {
        return keel::kNaN;
    }
    if (p == 0.0) {
        return 0.0;
    }
    if (p == 1.0) {
        return keel::kInf;
    }
    const f64 q = stem::specfun::gammaincinv(p, mu);
    return keel::sqrt((omega / mu) * q);
}

Moments naka_stat(f64 mu, f64 omega) noexcept {
    if (!(mu > 0.0) || !(omega > 0.0)) {
        return {keel::kNaN, keel::kNaN};
    }
    if (mu >= 1e6) {
        // Asymptotic expansion: (Gamma(mu+1/2)/Gamma(mu))^2 / mu = 1 - 1/(4*mu) + 1/(32*mu^2) + ...
        const f64 inv_m = 1.0 / mu;
        const f64 r_over_sqrtm = 1.0 - 0.125 * inv_m + (1.0 / 128.0) * inv_m * inv_m;
        const f64 m = keel::sqrt(omega) * r_over_sqrtm;
        const f64 v = omega * (0.25 * inv_m - (1.0 / 32.0) * inv_m * inv_m);
        return {m, v};
    }
    const f64 log_r = stem::specfun::gammaln(mu + 0.5) - stem::specfun::gammaln(mu);
    const f64 r = keel::exp(log_r);
    const f64 m = keel::sqrt(omega / mu) * r;
    const f64 v = omega * max(0.0, 1.0 - keel::exp(2.0 * log_r - keel::log(mu)));
    return {m, v};
}

// ============================================================================
// Geometric(p)
// ============================================================================

f64 geo_pdf(f64 k, f64 p) noexcept {
    if (!(p > 0.0 && p <= 1.0) || is_nan(k)) {
        return keel::kNaN;
    }
    if (k < 0.0 || !is_finite(k) || keel::floor(k) != k) {
        return 0.0;
    }
    if (p == 1.0) {
        return (k == 0.0) ? 1.0 : 0.0;
    }
    return keel::exp(k * keel::log1p(-p)) * p;
}

f64 geo_cdf(f64 k, f64 p) noexcept {
    if (!(p > 0.0 && p <= 1.0) || is_nan(k)) {
        return keel::kNaN;
    }
    if (k < 0.0) {
        return 0.0;
    }
    if (p == 1.0 || is_inf(k)) {
        return 1.0;
    }
    return -keel::expm1((keel::floor(k) + 1.0) * keel::log1p(-p));
}

f64 geo_inv(f64 q, f64 p) noexcept {
    if (!(p > 0.0 && p <= 1.0) || !(q >= 0.0 && q <= 1.0)) {
        return keel::kNaN;
    }
    if (q == 0.0) {
        return 0.0;
    }
    if (q == 1.0) {
        return keel::kInf;
    }
    if (p == 1.0) {
        return 0.0;
    }
    const f64 lp = keel::log1p(-p);
    const f64 v = keel::log1p(-q) / lp - 1.0;
    f64 k = keel::ceil(v);
    if (k < 0.0) {
        k = 0.0;
    }
    if (k > 0.0) {
        const f64 cdf_prev = -keel::expm1(k * lp);
        const f64 tol = max(1e-13, q * 1e-13);
        if (cdf_prev >= q - tol) {
            k -= 1.0;
        }
    }
    return k;
}

Moments geo_stat(f64 p) noexcept {
    if (!(p > 0.0 && p <= 1.0)) {
        return {keel::kNaN, keel::kNaN};
    }
    const f64 q = 1.0 - p;
    return {q / p, q / (p * p)};
}

// ============================================================================
// Discrete Uniform(n) on {1, ..., n}
// ============================================================================

f64 unid_pdf(f64 k, f64 n) noexcept {
    if (!(n >= 1.0) || !is_finite(n) || keel::floor(n) != n) {
        return keel::kNaN;
    }
    if (k < 1.0 || k > n || !is_finite(k) || keel::floor(k) != k) {
        return 0.0;
    }
    return 1.0 / n;
}

f64 unid_cdf(f64 k, f64 n) noexcept {
    if (!(n >= 1.0) || !is_finite(n) || keel::floor(n) != n || is_nan(k)) {
        return keel::kNaN;
    }
    if (k < 1.0) {
        return 0.0;
    }
    if (k >= n) {
        return 1.0;
    }
    return keel::floor(k) / n;
}

f64 unid_inv(f64 p, f64 n) noexcept {
    if (!(n >= 1.0) || !is_finite(n) || keel::floor(n) != n || is_nan(p) || p <= 0.0 || p > 1.0) {
        return keel::kNaN;
    }
    const f64 r = keel::ceil(p * n);
    if (r < 1.0) {
        return 1.0;
    }
    return (r > n) ? n : r;
}

Moments unid_stat(f64 n) noexcept {
    if (!(n >= 1.0) || !is_finite(n) || keel::floor(n) != n) {
        return {keel::kNaN, keel::kNaN};
    }
    return {0.5 * (n + 1.0), (n * n - 1.0) / 12.0};
}

// ============================================================================
// Negative Binomial(r, p)
// ============================================================================

f64 nbin_pdf(f64 k, f64 r, f64 p) noexcept {
    if (!(r > 0.0 && p > 0.0 && p <= 1.0) || is_nan(k)) {
        return keel::kNaN;
    }
    if (k < 0.0 || !is_finite(k) || keel::floor(k) != k) {
        return 0.0;
    }
    if (p == 1.0) {
        return (k == 0.0) ? 1.0 : 0.0;
    }
    const f64 lc = stem::specfun::gammaln(k + r) - stem::specfun::gammaln(k + 1.0) - stem::specfun::gammaln(r);
    return keel::exp(lc + r * keel::log(p) + k * keel::log1p(-p));
}

f64 nbin_cdf(f64 k, f64 r, f64 p) noexcept {
    if (!(r > 0.0 && p > 0.0 && p <= 1.0) || is_nan(k)) {
        return keel::kNaN;
    }
    if (k < 0.0) {
        return 0.0;
    }
    if (p == 1.0 || is_inf(k)) {
        return 1.0;
    }
    return stem::specfun::betainc(p, r, keel::floor(k) + 1.0);
}

f64 nbin_inv(f64 q, f64 r, f64 p) noexcept {
    if (!(r > 0.0 && is_finite(r) && p > 0.0 && p <= 1.0) || !(q >= 0.0 && q <= 1.0)) {
        return keel::kNaN;
    }
    if (q == 0.0) {
        return 0.0;
    }
    if (q == 1.0) {
        return keel::kInf;
    }
    if (p == 1.0) {
        return 0.0;
    }
    const f64 tol = max(1e-13, q * 1e-13);
    const f64 target = q - tol;
    if (nbin_cdf(0.0, r, p) >= target) {
        return 0.0;
    }

    // Bracket [lo, hi] via mean + std estimate, then exact integer binary search using nbin_cdf.
    const f64 mean_v = r * (1.0 - p) / p;
    const f64 sd_v = keel::sqrt(mean_v / p);
    const f64 z = norm_inv(q, 0.0, 1.0);
    f64 guess = keel::floor(mean_v + sd_v * z);
    if (guess < 1.0 || !is_finite(guess)) {
        guess = 1.0;
    }

    f64 lo = 0.0;
    f64 hi = guess;
    if (nbin_cdf(hi, r, p) >= target) {
        f64 step = max(1.0, keel::floor(sd_v));
        lo = max(0.0, hi - step);
        while (lo > 0.0 && nbin_cdf(lo, r, p) >= target) {
            hi = lo;
            step *= 2.0;
            lo = max(0.0, hi - step);
        }
    } else {
        lo = hi;
        f64 step = max(1.0, keel::floor(sd_v));
        hi = lo + step;
        while (nbin_cdf(hi, r, p) < target && hi < 1e15) {
            lo = hi;
            step *= 2.0;
            hi = lo + step;
        }
        if (nbin_cdf(hi, r, p) < target) {
            return hi;
        }
    }

    for (i32 it = 0; it < 64 && hi - lo > 1.0; ++it) {
        const f64 mid = keel::floor(lo + 0.5 * (hi - lo));
        if (mid <= lo || mid >= hi) {
            break;
        }
        if (nbin_cdf(mid, r, p) >= target) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

Moments nbin_stat(f64 r, f64 p) noexcept {
    if (!(r > 0.0 && p > 0.0 && p <= 1.0)) {
        return {keel::kNaN, keel::kNaN};
    }
    const f64 m = r * (1.0 - p) / p;
    return {m, m / p};
}

// ============================================================================
// Hypergeometric(m, big_k, n)
// ============================================================================

f64 hyge_pdf(f64 k, f64 m, f64 big_k, f64 n) noexcept {
    if (!hyge_params_ok(m, big_k, n) || is_nan(k)) {
        return keel::kNaN;
    }
    const f64 k_min = max(0.0, n - (m - big_k));
    const f64 k_max = min(n, big_k);
    if (k < k_min || k > k_max || !is_finite(k) || keel::floor(k) != k) {
        return 0.0;
    }
    return keel::exp(log_choose(big_k, k) + log_choose(m - big_k, n - k) - log_choose(m, n));
}

f64 hyge_cdf(f64 k, f64 m, f64 big_k, f64 n) noexcept {
    if (!hyge_params_ok(m, big_k, n) || is_nan(k)) {
        return keel::kNaN;
    }
    if (k < 0.0) {
        return 0.0;
    }
    const f64 k_max = min(n, big_k);
    if (k >= k_max) {
        return 1.0;
    }
    const f64 k_min = max(0.0, n - (m - big_k));
    if (k < k_min) {
        return 0.0;
    }
    const f64 kf = keel::floor(k);
    const f64 mode = keel::floor((n + 1.0) * (big_k + 1.0) / (m + 2.0));
    // Sum from kf downward (when kf <= mode) or complement from kf+1 upward (when kf > mode).
    // Because terms decrease away from the mode, this never suffers k_min underflow!
    if (kf <= mode) {
        f64 f = hyge_pdf(kf, m, big_k, n);
        f64 s = f;
        for (f64 j = kf; j > k_min; j -= 1.0) {
            const f64 num = j * (m - big_k - n + j);
            const f64 den = (big_k - j + 1.0) * (n - j + 1.0);
            f = (den == 0.0) ? 0.0 : (f * num / den);
            s += f;
            if (f <= 1e-17 * s) {
                break;
            }
        }
        return min(1.0, max(0.0, s));
    }
    const f64 k_start = kf + 1.0;
    f64 f = hyge_pdf(k_start, m, big_k, n);
    f64 s = f;
    for (f64 j = k_start; j < k_max; j += 1.0) {
        const f64 num = (big_k - j) * (n - j);
        const f64 den = (j + 1.0) * (m - big_k - n + j + 1.0);
        f = (den == 0.0) ? 0.0 : (f * num / den);
        s += f;
        if (f <= 1e-17 * s) {
            break;
        }
    }
    return min(1.0, max(0.0, 1.0 - s));
}

f64 hyge_inv(f64 q, f64 m, f64 big_k, f64 n) noexcept {
    if (!hyge_params_ok(m, big_k, n) || !(q >= 0.0 && q <= 1.0)) {
        return keel::kNaN;
    }
    const f64 k_min = max(0.0, n - (m - big_k));
    const f64 k_max = min(n, big_k);
    if (q == 0.0) {
        return k_min;
    }
    if (q >= 1.0) {
        return k_max;
    }
    const f64 tol = max(1e-13, q * 1e-13);
    const f64 target = q - tol;
    if (hyge_cdf(k_min, m, big_k, n) >= target) {
        return k_min;
    }
    f64 lo = k_min;
    f64 hi = k_max;
    for (i32 it = 0; it < 64 && hi - lo > 1.0; ++it) {
        const f64 mid = keel::floor(lo + 0.5 * (hi - lo));
        if (mid <= lo || mid >= hi) {
            break;
        }
        if (hyge_cdf(mid, m, big_k, n) >= target) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

Moments hyge_stat(f64 m, f64 big_k, f64 n) noexcept {
    if (!hyge_params_ok(m, big_k, n) || m < 1.0) {
        return {keel::kNaN, keel::kNaN};
    }
    const f64 mean_v = n * big_k / m;
    if (m < 2.0) {
        return {mean_v, keel::kNaN};
    }
    const f64 var_v = n * big_k * (m - big_k) * (m - n) / (m * m * (m - 1.0));
    return {mean_v, var_v};
}

// ============================================================================
// Noncentral Student's t(nu, delta) & Noncentral Fisher F(nu1, nu2, delta)
// ============================================================================

f64 nct_pdf(f64 x, f64 nu, f64 delta) noexcept {
    if (!(nu > 0.0) || is_nan(x) || is_nan(delta)) {
        return keel::kNaN;
    }
    if (delta == 0.0) {
        return t_pdf(x, nu);
    }
    if (x == 0.0) {
        const f64 log_v = keel::lgamma(0.5 * (nu + 1.0)) - 0.5 * keel::log(nu * keel::kPi) -
                          keel::lgamma(0.5 * nu) - 0.5 * delta * delta;
        return keel::exp(log_v);
    }
    const f64 npx2 = nu + x * x;
    const f64 log_pref = 0.5 * nu * keel::log(nu) - 0.5 * delta * delta - 0.5 * keel::log(keel::kPi) -
                         keel::lgamma(0.5 * nu) - 0.5 * (nu + 1.0) * keel::log(npx2);
    const f64 xd = x * delta;
    const i32 sign_factor = (xd >= 0.0) ? 1 : -1;
    const f64 log_t = keel::log(keel::abs(xd) * keel::sqrt(2.0));
    const f64 half_log_npx2 = 0.5 * keel::log(npx2);

    f64 sum = 0.0;
    f64 abs_sum = 0.0;
    i32 sign_k = 1;
    constexpr i32 kMaxTerms = 2000;
    for (i32 k = 0; k < kMaxTerms; ++k) {
        const f64 kf = as<f64>(k);
        const f64 log_termk = keel::lgamma(0.5 * (nu + kf + 1.0)) + kf * log_t -
                              kf * half_log_npx2 - keel::lgamma(kf + 1.0);
        const f64 abs_term = keel::exp(log_termk);
        sum += as<f64>(sign_k) * abs_term;
        abs_sum += abs_term;
        if (k > 10 && abs_term < 1e-16 * abs_sum) {
            break;
        }
        sign_k *= sign_factor;
    }
    f64 v = keel::exp(log_pref) * sum;
    if (!is_finite(v) || v < 0.0) {
        v = max(v, 0.0);
    }
    return v;
}

f64 nct_cdf(f64 x, f64 nu, f64 delta) noexcept {
    if (!(nu > 0.0) || is_nan(x) || is_nan(delta)) {
        return keel::kNaN;
    }
    if (is_inf(x)) {
        return (x > 0.0) ? 1.0 : 0.0;
    }
    if (delta == 0.0) {
        return t_cdf(x, nu);
    }
    if (x < 0.0) {
        return 1.0 - nct_cdf(-x, nu, -delta);
    }
    const f64 phi_neg_d = norm_cdf(-delta);
    if (x == 0.0) {
        return phi_neg_d;
    }

    const f64 y = (x * x) / (x * x + nu);
    const f64 z = 0.5 * delta * delta;
    const f64 e_neg_z = keel::exp(-z);
    f64 alpha = e_neg_z;
    f64 beta = (2.0 / keel::sqrt(keel::kPi)) * e_neg_z;

    f64 sum1 = 0.0;
    f64 sum2 = 0.0;
    constexpr i32 kMaxTerms = 2000;
    for (i32 k = 0; k < kMaxTerms; ++k) {
        const f64 kf = as<f64>(k);
        const f64 i1 = stem::specfun::betainc(y, kf + 0.5, 0.5 * nu);
        const f64 i2 = stem::specfun::betainc(y, kf + 1.0, 0.5 * nu);
        const f64 t1 = alpha * i1;
        const f64 t2 = beta * i2;
        sum1 += t1;
        sum2 += t2;
        if (k > 10 && t1 < 1e-16 * (sum1 + 1e-300) && t2 < 1e-16 * (sum2 + 1e-300)) {
            break;
        }
        alpha *= z / (kf + 1.0);
        beta *= z / (kf + 1.5);
    }

    const f64 cdf = phi_neg_d + 0.5 * sum1 + (delta / (2.0 * keel::sqrt(2.0))) * sum2;
    return min(1.0, max(0.0, cdf));
}

f64 nct_inv(f64 p, f64 nu, f64 delta) noexcept {
    if (!(nu > 0.0) || is_nan(p) || is_nan(delta) || p < 0.0 || p > 1.0) {
        return keel::kNaN;
    }
    if (p == 0.0) {
        return -keel::kInf;
    }
    if (p == 1.0) {
        return keel::kInf;
    }
    if (delta == 0.0) {
        return t_inv(p, nu);
    }

    f64 x = t_inv(p, nu) + delta;
    if (!is_finite(x)) {
        x = delta;
    }

    f64 lo = min(x - 1.0, delta - 50.0);
    f64 hi = max(x + 1.0, delta + 50.0);
    while (nct_cdf(lo, nu, delta) > p) {
        lo -= max(1.0, keel::abs(lo));
        if (!is_finite(lo)) {
            break;
        }
    }
    while (nct_cdf(hi, nu, delta) < p) {
        hi += max(1.0, keel::abs(hi));
        if (!is_finite(hi)) {
            break;
        }
    }

    for (i32 it = 0; it < 60; ++it) {
        const f64 cdf = nct_cdf(x, nu, delta);
        const f64 pdf = nct_pdf(x, nu, delta);
        const f64 err = cdf - p;
        if (keel::abs(err) < 1e-14) {
            return x;
        }
        if (err > 0.0) {
            hi = x;
        } else {
            lo = x;
        }
        f64 x_new = (pdf > 1e-300) ? (x - err / pdf) : (0.5 * (lo + hi));
        if (!is_finite(x_new) || x_new <= lo || x_new >= hi) {
            x_new = 0.5 * (lo + hi);
        }
        if (keel::abs(x_new - x) < 1e-14 * max(1.0, keel::abs(x_new))) {
            return x_new;
        }
        x = x_new;
    }
    return x;
}

Moments nct_stat(f64 nu, f64 delta) noexcept {
    if (!(nu > 0.0) || is_nan(delta)) {
        return {keel::kNaN, keel::kNaN};
    }
    if (is_inf(nu)) {
        return {delta, 1.0};
    }
    f64 m = keel::kNaN;
    f64 v = keel::kNaN;
    if (nu > 1.0) {
        if (delta == 0.0) {
            m = 0.0;
        } else if (nu >= 1e7) {
            const f64 inv_nu = 1.0 / nu;
            const f64 c = 1.0 + 0.75 * inv_nu + (25.0 / 32.0) * inv_nu * inv_nu +
                          (105.0 / 128.0) * inv_nu * inv_nu * inv_nu;
            m = delta * c;
        } else {
            const f64 log_ratio =
                stem::specfun::gammaln(0.5 * (nu - 1.0)) - stem::specfun::gammaln(0.5 * nu);
            m = delta * keel::sqrt(0.5 * nu) * keel::exp(log_ratio);
        }
    }
    if (nu > 2.0) {
        if (nu >= 1e7 && is_finite(delta)) {
            const f64 inv_nu = 1.0 / nu;
            v = nu / (nu - 2.0) + delta * delta * (0.5 * inv_nu + (15.0 / 8.0) * inv_nu * inv_nu);
        } else {
            v = nu * (1.0 + delta * delta) / (nu - 2.0) - m * m;
        }
    }
    return {m, v};
}

f64 ncf_pdf(f64 x, f64 nu1, f64 nu2, f64 delta) noexcept {
    if (!(nu1 > 0.0) || !(nu2 > 0.0) || !(delta >= 0.0) || is_nan(x)) {
        return keel::kNaN;
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (delta == 0.0) {
        return f_pdf(x, nu1, nu2);
    }

    const f64 half_d = 0.5 * delta;
    const f64 log_half_d = keel::log(half_d);
    const f64 log_r = keel::log(nu1 / nu2);
    const f64 log_x = keel::log(x);
    const f64 log_one_plus_rx = keel::log1p(nu1 * x / nu2);

    f64 sum = 0.0;
    f64 abs_sum = 0.0;
    constexpr i32 kMaxTerms = 2000;
    for (i32 k = 0; k < kMaxTerms; ++k) {
        const f64 kf = as<f64>(k);
        const f64 a = 0.5 * nu1 + kf;
        const f64 b = 0.5 * nu2;
        const f64 log_beta = keel::lgamma(a) + keel::lgamma(b) - keel::lgamma(a + b);
        const f64 log_term = -half_d + kf * log_half_d - keel::lgamma(kf + 1.0) +
                             a * log_r + (a - 1.0) * log_x - (a + b) * log_one_plus_rx - log_beta;
        const f64 t = keel::exp(log_term);
        sum += t;
        abs_sum += t;
        if (k > 10 && t < 1e-16 * abs_sum) {
            break;
        }
    }
    return max(0.0, sum);
}

f64 ncf_cdf(f64 x, f64 nu1, f64 nu2, f64 delta) noexcept {
    if (!(nu1 > 0.0) || !(nu2 > 0.0) || !(delta >= 0.0) || is_nan(x)) {
        return keel::kNaN;
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (is_inf(x)) {
        return 1.0;
    }
    if (delta == 0.0) {
        return f_cdf(x, nu1, nu2);
    }

    const f64 y = (nu1 * x) / (nu1 * x + nu2);
    const f64 half_d = 0.5 * delta;
    f64 weight = keel::exp(-half_d);
    f64 sum = 0.0;
    constexpr i32 kMaxTerms = 2000;
    for (i32 k = 0; k < kMaxTerms; ++k) {
        const f64 kf = as<f64>(k);
        const f64 reg_beta = stem::specfun::betainc(y, 0.5 * nu1 + kf, 0.5 * nu2);
        const f64 t = weight * reg_beta;
        sum += t;
        if (k > 5 && t < 1e-16 * (sum + 1e-300)) {
            break;
        }
        weight *= half_d / (kf + 1.0);
    }
    return min(1.0, max(0.0, sum));
}

f64 ncf_inv(f64 p, f64 nu1, f64 nu2, f64 delta) noexcept {
    if (!(nu1 > 0.0) || !(nu2 > 0.0) || !(delta >= 0.0) || is_nan(p) || p < 0.0 || p > 1.0) {
        return keel::kNaN;
    }
    if (p == 0.0) {
        return 0.0;
    }
    if (p == 1.0) {
        return keel::kInf;
    }
    if (delta == 0.0) {
        return f_inv(p, nu1, nu2);
    }

    f64 x = f_inv(p, nu1, nu2);
    if (!(x > 0.0) || !is_finite(x)) {
        x = 1.0;
    }
    x *= (1.0 + delta / nu1);

    f64 lo = 0.0;
    f64 hi = max(x + 1.0, 50.0 * x + 50.0);
    while (ncf_cdf(hi, nu1, nu2, delta) < p) {
        hi *= 2.0;
        if (!is_finite(hi)) {
            break;
        }
    }

    for (i32 it = 0; it < 80; ++it) {
        const f64 cdf = ncf_cdf(x, nu1, nu2, delta);
        const f64 pdf = ncf_pdf(x, nu1, nu2, delta);
        const f64 err = cdf - p;
        if (keel::abs(err) < 1e-14) {
            return x;
        }
        if (err > 0.0) {
            hi = x;
        } else {
            lo = x;
        }
        f64 x_new = (pdf > 1e-300) ? (x - err / pdf) : (0.5 * (lo + hi));
        if (!is_finite(x_new) || x_new <= lo || x_new >= hi) {
            x_new = 0.5 * (lo + hi);
        }
        if (keel::abs(x_new - x) < 1e-14 * max(1.0, keel::abs(x_new))) {
            return x_new;
        }
        x = x_new;
    }
    return x;
}

Moments ncf_stat(f64 nu1, f64 nu2, f64 delta) noexcept {
    if (!(nu1 > 0.0) || !(nu2 > 0.0) || is_nan(delta)) {
        return {keel::kNaN, keel::kNaN};
    }
    if (is_inf(nu2)) {
        if (is_inf(nu1)) {
            return is_finite(delta) ? Moments{1.0, 0.0} : Moments{keel::kNaN, keel::kNaN};
        }
        return {1.0 + delta / nu1, 2.0 * (nu1 + 2.0 * delta) / (nu1 * nu1)};
    }
    if (is_inf(nu1)) {
        const f64 m = (nu2 > 2.0) ? (nu2 / (nu2 - 2.0)) : keel::kNaN;
        const f64 v = (nu2 > 4.0)
                          ? (2.0 * nu2 * nu2 / ((nu2 - 2.0) * (nu2 - 2.0) * (nu2 - 4.0)))
                          : keel::kNaN;
        return {m, v};
    }
    f64 m = keel::kNaN;
    f64 v = keel::kNaN;
    if (nu2 > 2.0) {
        m = nu2 * (nu1 + delta) / (nu1 * (nu2 - 2.0));
    }
    if (nu2 > 4.0) {
        const f64 ratio = nu2 / nu1;
        const f64 num = (nu1 + delta) * (nu1 + delta) + (nu1 + 2.0 * delta) * (nu2 - 2.0);
        const f64 den = (nu2 - 2.0) * (nu2 - 2.0) * (nu2 - 4.0);
        v = 2.0 * ratio * ratio * num / den;
    }
    return {m, v};
}

namespace {

inline DistCiBounds nan_bounds(f64 val) noexcept {
    return {val, keel::kNaN, keel::kNaN};
}

inline DistCiBounds apply_upper_ci(DistCiBounds r, bool upper) noexcept {
    if (!upper) return r;
    return {1.0 - r.val, 1.0 - r.up, 1.0 - r.lo};
}

inline f64 gam_cdf_da(f64 z, f64 a) noexcept {
    const f64 h = min(1e-5 * max(1.0, a), 0.25 * a);
    const f64 h2 = 0.5 * h;
    const f64 d1 = (gam_cdf(z, a + h2, 1.0) - gam_cdf(z, a - h2, 1.0)) / h;
    const f64 d2 = (gam_cdf(z, a + h, 1.0) - gam_cdf(z, a - h, 1.0)) / (2.0 * h);
    return (4.0 * d1 - d2) / 3.0;
}

} // namespace

DistCiBounds norm_cdf_ci(f64 x, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept {
    if (!(sigma > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(x) || is_nan(mu)) {
        return nan_bounds(keel::kNaN);
    }
    const f64 z = (x - mu) / sigma;
    const f64 p = norm_cdf(z, 0.0, 1.0);
    if (is_nan(v11) || is_nan(v12) || is_nan(v22)) return apply_upper_ci(nan_bounds(p), upper);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 vz = (v11 + (2.0 * v12 + v22 * z) * z) / (sigma * sigma);
    if (vz < 0.0 || !is_finite(vz)) {
        if (is_inf(x)) return apply_upper_ci({p, p, p}, upper);
        return apply_upper_ci(nan_bounds(p), upper);
    }
    const f64 hw = zcrit * keel::sqrt(vz);
    return apply_upper_ci({p, norm_cdf(z - hw, 0.0, 1.0), norm_cdf(z + hw, 0.0, 1.0)}, upper);
}

DistCiBounds norm_inv_ci(f64 p, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept {
    if (!(sigma > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(p) || is_nan(mu) || p < 0.0 || p > 1.0) {
        return nan_bounds(keel::kNaN);
    }
    const f64 z = norm_inv(p, 0.0, 1.0);
    const f64 x = mu + sigma * z;
    if (!is_finite(z) || is_nan(v11) || is_nan(v12) || is_nan(v22)) return nan_bounds(x);
    const f64 vx = v11 + (2.0 * v12 + v22 * z) * z;
    if (vx < 0.0 || !is_finite(vx)) return nan_bounds(x);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 hw = zcrit * keel::sqrt(vx);
    return {x, x - hw, x + hw};
}

DistCiBounds logn_cdf_ci(f64 x, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept {
    if (!(sigma > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(x) || is_nan(mu)) {
        return nan_bounds(keel::kNaN);
    }
    if (x <= 0.0) return apply_upper_ci({0.0, 0.0, 0.0}, upper);
    if (is_inf(x)) return apply_upper_ci({1.0, 1.0, 1.0}, upper);
    return norm_cdf_ci(keel::log(x), mu, sigma, v11, v12, v22, alpha, upper);
}

DistCiBounds logn_inv_ci(f64 p, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept {
    const DistCiBounds nr = norm_inv_ci(p, mu, sigma, v11, v12, v22, alpha);
    if (is_nan(nr.val)) return nan_bounds(keel::kNaN);
    return {keel::exp(nr.val), is_nan(nr.lo) ? keel::kNaN : keel::exp(nr.lo),
            is_nan(nr.up) ? keel::kNaN : keel::exp(nr.up)};
}

DistCiBounds exp_cdf_ci(f64 x, f64 mu, f64 v11, f64 alpha, bool upper) noexcept {
    if (!(mu > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(x)) {
        return nan_bounds(keel::kNaN);
    }
    if (x <= 0.0) return apply_upper_ci({0.0, 0.0, 0.0}, upper);
    if (is_inf(x)) return apply_upper_ci({1.0, 1.0, 1.0}, upper);
    const f64 z = x / mu;
    const f64 p = -keel::expm1(-z);
    if (v11 < 0.0 || !is_finite(v11)) return apply_upper_ci(nan_bounds(p), upper);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 hw = zcrit * (keel::sqrt(v11) / mu);
    const f64 lo = -keel::expm1(-z * keel::exp(-hw));
    const f64 up = -keel::expm1(-z * keel::exp(hw));
    return apply_upper_ci({p, lo, up}, upper);
}

DistCiBounds exp_inv_ci(f64 p, f64 mu, f64 v11, f64 alpha) noexcept {
    if (!(mu > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(p) || p < 0.0 || p > 1.0) {
        return nan_bounds(keel::kNaN);
    }
    if (p == 0.0) return {0.0, 0.0, 0.0};
    if (p == 1.0) return {keel::kInf, keel::kInf, keel::kInf};
    const f64 x = -mu * keel::log1p(-p);
    if (v11 < 0.0 || !is_finite(v11)) return nan_bounds(x);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 hw = zcrit * (keel::sqrt(v11) / mu);
    return {x, x * keel::exp(-hw), x * keel::exp(hw)};
}

DistCiBounds wbl_cdf_ci(f64 x, f64 a, f64 b, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(x)) {
        return nan_bounds(keel::kNaN);
    }
    if (x <= 0.0) return apply_upper_ci({0.0, 0.0, 0.0}, upper);
    if (is_inf(x)) return apply_upper_ci({1.0, 1.0, 1.0}, upper);
    const f64 lxa = keel::log(x / a);
    const f64 lz = b * lxa;
    const f64 p = -keel::expm1(-keel::exp(lz));
    if (is_nan(v11) || is_nan(v12) || is_nan(v22)) return apply_upper_ci(nan_bounds(p), upper);
    const f64 g0 = -b / a;
    const f64 g1 = lxa;
    const f64 var_lz = v11 * g0 * g0 + 2.0 * v12 * g0 * g1 + v22 * g1 * g1;
    if (var_lz < 0.0 || !is_finite(var_lz)) return apply_upper_ci(nan_bounds(p), upper);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 hw = zcrit * keel::sqrt(var_lz);
    const f64 lo = -keel::expm1(-keel::exp(lz - hw));
    const f64 up = -keel::expm1(-keel::exp(lz + hw));
    return apply_upper_ci({p, lo, up}, upper);
}

DistCiBounds wbl_inv_ci(f64 p, f64 a, f64 b, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(p) || p < 0.0 || p > 1.0) {
        return nan_bounds(keel::kNaN);
    }
    if (p == 0.0) return {0.0, 0.0, 0.0};
    if (p == 1.0) return {keel::kInf, keel::kInf, keel::kInf};
    const f64 q = keel::log(-keel::log1p(-p));
    const f64 lx = keel::log(a) + q / b;
    const f64 x = keel::exp(lx);
    if (is_nan(v11) || is_nan(v12) || is_nan(v22)) return nan_bounds(x);
    const f64 g0 = 1.0 / a;
    const f64 g1 = -q / (b * b);
    const f64 vlx = v11 * g0 * g0 + 2.0 * v12 * g0 * g1 + v22 * g1 * g1;
    if (vlx < 0.0 || !is_finite(vlx)) return nan_bounds(x);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 hw = zcrit * keel::sqrt(vlx);
    return {x, keel::exp(lx - hw), keel::exp(lx + hw)};
}

DistCiBounds ev_cdf_ci(f64 x, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept {
    if (!(sigma > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(x) || is_nan(mu)) {
        return nan_bounds(keel::kNaN);
    }
    if (x == -keel::kInf) return apply_upper_ci({0.0, 0.0, 0.0}, upper);
    if (x == keel::kInf) return apply_upper_ci({1.0, 1.0, 1.0}, upper);
    const f64 z = (x - mu) / sigma;
    const f64 p = -keel::expm1(-keel::exp(z));
    if (is_nan(v11) || is_nan(v12) || is_nan(v22)) return apply_upper_ci(nan_bounds(p), upper);
    const f64 vz = (v11 + (2.0 * v12 + v22 * z) * z) / (sigma * sigma);
    if (vz < 0.0 || !is_finite(vz)) return apply_upper_ci(nan_bounds(p), upper);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 hw = zcrit * keel::sqrt(vz);
    return apply_upper_ci({p, -keel::expm1(-keel::exp(z - hw)), -keel::expm1(-keel::exp(z + hw))}, upper);
}

DistCiBounds ev_inv_ci(f64 p, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept {
    if (!(sigma > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(p) || is_nan(mu) || p < 0.0 || p > 1.0) {
        return nan_bounds(keel::kNaN);
    }
    if (p == 0.0) return {-keel::kInf, -keel::kInf, -keel::kInf};
    if (p == 1.0) return {keel::kInf, keel::kInf, keel::kInf};
    const f64 q = keel::log(-keel::log1p(-p));
    const f64 x = mu + sigma * q;
    if (is_nan(v11) || is_nan(v12) || is_nan(v22)) return nan_bounds(x);
    const f64 vx = v11 + (2.0 * v12 + v22 * q) * q;
    if (vx < 0.0 || !is_finite(vx)) return nan_bounds(x);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 hw = zcrit * keel::sqrt(vx);
    return {x, x - hw, x + hw};
}

DistCiBounds gam_cdf_ci(f64 x, f64 a, f64 b, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(x)) {
        return nan_bounds(keel::kNaN);
    }
    if (x <= 0.0) return apply_upper_ci({0.0, 0.0, 0.0}, upper);
    if (is_inf(x)) return apply_upper_ci({1.0, 1.0, 1.0}, upper);
    const f64 z = x / b;
    const f64 p = gam_cdf(z, a, 1.0);
    if (p <= 0.0 || p >= 1.0 || is_nan(v11) || is_nan(v12) || is_nan(v22)) {
        return apply_upper_ci(nan_bounds(p), upper);
    }
    const f64 dp_da = gam_cdf_da(z, a);
    const f64 dp_db = -z * gam_pdf(z, a, 1.0) / b;
    const f64 vp = v11 * dp_da * dp_da + 2.0 * v12 * dp_da * dp_db + v22 * dp_db * dp_db;
    if (vp < 0.0 || !is_finite(vp)) return apply_upper_ci(nan_bounds(p), upper);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 logit_p = keel::log(p / (1.0 - p));
    const f64 hw = zcrit * keel::sqrt(vp) / (p * (1.0 - p));
    const f64 lo = 1.0 / (1.0 + keel::exp(-(logit_p - hw)));
    const f64 up = 1.0 / (1.0 + keel::exp(-(logit_p + hw)));
    return apply_upper_ci({p, lo, up}, upper);
}

DistCiBounds gam_inv_ci(f64 p, f64 a, f64 b, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept {
    if (!(a > 0.0) || !(b > 0.0) || !(alpha > 0.0 && alpha < 1.0) || is_nan(p) || p < 0.0 || p > 1.0) {
        return nan_bounds(keel::kNaN);
    }
    if (p == 0.0) return {0.0, 0.0, 0.0};
    if (p == 1.0) return {keel::kInf, keel::kInf, keel::kInf};
    const f64 q = gam_inv(p, a, 1.0);
    const f64 x = b * q;
    const f64 fq = gam_pdf(q, a, 1.0);
    if (!(fq > 0.0) || is_nan(v11) || is_nan(v12) || is_nan(v22)) return nan_bounds(x);
    const f64 dp_da = gam_cdf_da(q, a);
    const f64 dlogx_da = -dp_da / (q * fq);
    const f64 dlogx_db = 1.0 / b;
    const f64 vlx = v11 * dlogx_da * dlogx_da + 2.0 * v12 * dlogx_da * dlogx_db +
                    v22 * dlogx_db * dlogx_db;
    if (vlx < 0.0 || !is_finite(vlx)) return nan_bounds(x);
    const f64 zcrit = -norm_inv(0.5 * alpha, 0.0, 1.0);
    const f64 hw = zcrit * keel::sqrt(vlx);
    return {x, x * keel::exp(-hw), x * keel::exp(hw)};
}

} // namespace stem::stats
