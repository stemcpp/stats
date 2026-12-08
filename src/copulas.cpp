// stemcpp/stats/src/copulas.cpp
// Pure zero-STL copula PDF and CDF implementations (Gaussian, Student-t, Clayton, Frank, Gumbel).

#include "stem/stats.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"
#include "stem/specfun.h"

using namespace keel;

namespace stem::stats {

namespace {

inline bool mul_overflows(usize a, usize b) noexcept {
    return a != 0u && b > Limits<usize>::kMax / a;
}

// 16-point Gauss-Legendre positive nodes and weights on [-1, 1].
constexpr f64 kGl16X[8] = {
    0.0950125098376374401853, 0.2816035507792589132305, 0.4580167776572273863424,
    0.6178762444026437484467, 0.7554044083550030338951, 0.8656312023878317438805,
    0.9445750230732325760780, 0.9894009349916499325961};
constexpr f64 kGl16W[8] = {
    0.1894506104550684962854, 0.1826034150449235888668, 0.1691565193950025381893,
    0.1495959888165767320815, 0.1246289712555338720525, 0.0951585116824927848099,
    0.0622535239386478928628, 0.0271524594117540948518};

bool chol_lower_inplace(f64* mat, usize d, f64& log_half_det_out) noexcept {
    f64 log_half_det = 0.0;
    for (usize j = 0; j < d; ++j) {
        f64 diag = mat[j * d + j];
        for (usize k = 0; k < j; ++k) {
            diag -= mat[j * d + k] * mat[j * d + k];
        }
        if (!(diag > 0.0) || !is_finite(diag)) {
            return false;
        }
        const f64 ljj = keel::sqrt(diag);
        mat[j * d + j] = ljj;
        log_half_det += keel::log(ljj);
        for (usize i = j + 1; i < d; ++i) {
            f64 s = mat[i * d + j];
            for (usize k = 0; k < j; ++k) {
                s -= mat[i * d + k] * mat[j * d + k];
            }
            mat[i * d + j] = s / ljj;
        }
        for (usize k = j + 1; k < d; ++k) {
            mat[j * d + k] = 0.0;
        }
    }
    log_half_det_out = log_half_det;
    return true;
}

void chol_lower_solve(const f64* l_mat, f64* y, usize d) noexcept {
    for (usize i = 0; i < d; ++i) {
        f64 s = y[i];
        for (usize k = 0; k < i; ++k) {
            s -= l_mat[i * d + k] * y[k];
        }
        y[i] = s / l_mat[i * d + i];
    }
}

inline f64 std_phi(f64 x) noexcept {
    if (is_inf(x)) {
        return (x > 0.0) ? 1.0 : 0.0;
    }
    return 0.5 * stem::specfun::erfc(-x * kInvSqrt2);
}

} // namespace

f64 bivnorm_cdf(f64 a, f64 b, f64 rho) noexcept {
    if (is_nan(a) || is_nan(b) || !(rho >= -1.0 && rho <= 1.0)) {
        return keel::kNaN;
    }
    if (is_inf(a)) {
        return (a < 0.0) ? 0.0 : std_phi(b);
    }
    if (is_inf(b)) {
        return (b < 0.0) ? 0.0 : std_phi(a);
    }
    if (rho == 0.0) {
        return std_phi(a) * std_phi(b);
    }
    if (rho == 1.0) {
        return std_phi(min(a, b));
    }
    if (rho == -1.0) {
        return max(0.0, std_phi(a) - std_phi(-b));
    }

    const f64 theta_rho = keel::asin(rho);
    auto integrand = [&](f64 t) noexcept -> f64 {
        const f64 st = keel::sin(t);
        const f64 ct = keel::cos(t);
        const f64 ct2 = ct * ct;
        if (!(ct2 > 0.0)) {
            return 0.0;
        }
        const f64 num = (a - b * st) * (a - b * st) + b * b * ct2;
        const f64 exponent = -0.5 * num / ct2;
        return (exponent < -745.0) ? 0.0 : keel::exp(exponent);
    };
    auto integrate_gl = [&](f64 lo, f64 hi, i32 panels) noexcept -> f64 {
        const f64 step = (hi - lo) / as<f64>(panels);
        f64 sum = 0.0;
        for (i32 p = 0; p < panels; ++p) {
            const f64 x0 = lo + as<f64>(p) * step;
            const f64 x1 = x0 + step;
            const f64 mid = 0.5 * (x0 + x1);
            const f64 half = 0.5 * (x1 - x0);
            f64 s = 0.0;
            for (i32 i = 0; i < 8; ++i) {
                const f64 dx = half * kGl16X[i];
                s += kGl16W[i] * (integrand(mid - dx) + integrand(mid + dx));
            }
            sum += s * half;
        }
        return sum;
    };

    const f64 inv_2pi = 1.0 / (2.0 * keel::kPi);
    if (keel::abs(rho) <= 0.925) {
        const f64 val = std_phi(a) * std_phi(b) + inv_2pi * integrate_gl(0.0, theta_rho, 4);
        return clamp(val, 0.0, 1.0);
    }
    if (rho > 0.0) {
        const f64 base = std_phi(min(a, b));
        const f64 tail = inv_2pi * integrate_gl(theta_rho, 0.5 * keel::kPi, 8);
        return clamp(base - tail, 0.0, 1.0);
    }
    const f64 base = max(0.0, std_phi(a) - std_phi(-b));
    const f64 tail = inv_2pi * integrate_gl(-0.5 * keel::kPi, theta_rho, 8);
    return clamp(base + tail, 0.0, 1.0);
}

Error copula_pdf_gaussian(MatRef<f64> u, MatRef<f64> r, MutArrayRef<f64> out, Allocator* alloc) {
    const usize d = r.rows();
    if (d < 2 || r.cols() != d || mul_overflows(d, d)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = u.rows();
    if (u.cols() != d || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> l_mat(d * d, 0.0, scratch.allocator());
    for (usize i = 0; i < d; ++i) {
        for (usize j = 0; j < d; ++j) {
            l_mat[i * d + j] = r(i, j);
        }
    }
    f64 log_half_det = 0.0;
    if (!chol_lower_inplace(l_mat.data(), d, log_half_det)) {
        return Error{ErrorCode::Singular};
    }
    Array<f64> z(d, 0.0, scratch.allocator());
    Array<f64> y(d, 0.0, scratch.allocator());

    for (usize i = 0; i < n; ++i) {
        bool has_nan = false;
        bool outside = false;
        for (usize j = 0; j < d; ++j) {
            const f64 uij = u(i, j);
            if (is_nan(uij)) {
                has_nan = true;
                break;
            }
            if (uij <= 0.0 || uij >= 1.0) {
                outside = true;
            }
        }
        if (has_nan) {
            out[i] = keel::kNaN;
            continue;
        }
        if (outside) {
            out[i] = 0.0;
            continue;
        }
        for (usize j = 0; j < d; ++j) {
            z[j] = norm_inv(u(i, j), 0.0, 1.0);
            y[j] = z[j];
        }
        chol_lower_solve(l_mat.data(), y.data(), d);
        f64 yty = 0.0;
        f64 ztz = 0.0;
        for (usize j = 0; j < d; ++j) {
            yty += y[j] * y[j];
            ztz += z[j] * z[j];
        }
        out[i] = keel::exp(-log_half_det - 0.5 * (yty - ztz));
    }
    return Error::ok();
}

Error copula_cdf_gaussian_2d(MatRef<f64> u, f64 rho, MutArrayRef<f64> out) noexcept {
    if (!(rho >= -1.0 && rho <= 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = u.rows();
    if (u.cols() != 2u || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        const f64 u1 = u(i, 0);
        const f64 u2 = u(i, 1);
        if (is_nan(u1) || is_nan(u2)) {
            out[i] = keel::kNaN;
            continue;
        }
        if (u1 <= 0.0 || u2 <= 0.0) {
            out[i] = 0.0;
            continue;
        }
        if (u1 >= 1.0) {
            out[i] = min(1.0, u2);
            continue;
        }
        if (u2 >= 1.0) {
            out[i] = min(1.0, u1);
            continue;
        }
        const f64 z1 = norm_inv(u1, 0.0, 1.0);
        const f64 z2 = norm_inv(u2, 0.0, 1.0);
        out[i] = bivnorm_cdf(z1, z2, rho);
    }
    return Error::ok();
}

Error copula_pdf_t(MatRef<f64> u, MatRef<f64> r, f64 nu, MutArrayRef<f64> out, Allocator* alloc) {
    const usize d = r.rows();
    if (d < 2 || !(nu > 0.0) || r.cols() != d || mul_overflows(d, d)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (is_inf(nu)) {
        return copula_pdf_gaussian(u, r, out, alloc);
    }
    if (u.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = u.rows();
    if (u.cols() != d || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> l_mat(d * d, 0.0, scratch.allocator());
    for (usize i = 0; i < d; ++i) {
        for (usize j = 0; j < d; ++j) {
            l_mat[i * d + j] = r(i, j);
        }
    }
    f64 log_half_det = 0.0;
    if (!chol_lower_inplace(l_mat.data(), d, log_half_det)) {
        return Error{ErrorCode::Singular};
    }

    const f64 dd = as<f64>(d);
    const f64 log_norm_mv = stem::specfun::gammaln(0.5 * (nu + dd)) - stem::specfun::gammaln(0.5 * nu) -
                            0.5 * dd * keel::log(nu * keel::kPi) - log_half_det;
    const f64 log_norm_uni =
        stem::specfun::gammaln(0.5 * (nu + 1.0)) - stem::specfun::gammaln(0.5 * nu) - 0.5 * keel::log(nu * keel::kPi);

    Array<f64> z(d, 0.0, scratch.allocator());
    Array<f64> y(d, 0.0, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        bool has_nan = false;
        bool outside = false;
        for (usize j = 0; j < d; ++j) {
            const f64 uij = u(i, j);
            if (is_nan(uij)) {
                has_nan = true;
                break;
            }
            if (uij <= 0.0 || uij >= 1.0) {
                outside = true;
            }
        }
        if (has_nan) {
            out[i] = keel::kNaN;
            continue;
        }
        if (outside) {
            out[i] = 0.0;
            continue;
        }
        for (usize j = 0; j < d; ++j) {
            z[j] = t_inv(u(i, j), nu);
            y[j] = z[j];
        }
        chol_lower_solve(l_mat.data(), y.data(), d);
        f64 yty = 0.0;
        for (usize j = 0; j < d; ++j) {
            yty += y[j] * y[j];
        }
        const f64 log_mv = log_norm_mv - 0.5 * (nu + dd) * keel::log1p(yty / nu);
        f64 log_unis = 0.0;
        for (usize j = 0; j < d; ++j) {
            log_unis += log_norm_uni - 0.5 * (nu + 1.0) * keel::log1p(z[j] * z[j] / nu);
        }
        out[i] = keel::exp(log_mv - log_unis);
    }
    return Error::ok();
}

Error copula_pdf_clayton(MatRef<f64> u_mat, f64 alpha, MutArrayRef<f64> out) noexcept {
    if (!(alpha > 0.0) || !is_finite(alpha)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u_mat.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = u_mat.rows();
    if (u_mat.cols() != 2u || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        const f64 u = u_mat(i, 0);
        const f64 v = u_mat(i, 1);
        if (is_nan(u) || is_nan(v)) {
            out[i] = keel::kNaN;
            continue;
        }
        if (u <= 0.0 || v <= 0.0 || u > 1.0 || v > 1.0) {
            out[i] = 0.0;
            continue;
        }
        const f64 lu = keel::log(u);
        const f64 lv = keel::log(v);
        const f64 a_lu = -alpha * lu;
        const f64 a_lv = -alpha * lv;
        const f64 m = max(a_lu, a_lv);
        const f64 inner = keel::exp(a_lu - m) + keel::exp(a_lv - m) - keel::exp(-m);
        if (!(inner > 0.0)) {
            out[i] = 0.0;
            continue;
        }
        const f64 log_t = m + keel::log(inner);
        const f64 log_pdf =
            keel::log1p(alpha) - (1.0 + alpha) * (lu + lv) - (2.0 + 1.0 / alpha) * log_t;
        out[i] = keel::exp(log_pdf);
    }
    return Error::ok();
}

Error copula_cdf_clayton(MatRef<f64> u_mat, f64 alpha, MutArrayRef<f64> out) noexcept {
    if (!(alpha > 0.0) || !is_finite(alpha)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u_mat.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = u_mat.rows();
    if (u_mat.cols() != 2u || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        const f64 u = u_mat(i, 0);
        const f64 v = u_mat(i, 1);
        if (is_nan(u) || is_nan(v)) {
            out[i] = keel::kNaN;
            continue;
        }
        if (u <= 0.0 || v <= 0.0) {
            out[i] = 0.0;
            continue;
        }
        if (u >= 1.0) {
            out[i] = min(1.0, v);
            continue;
        }
        if (v >= 1.0) {
            out[i] = min(1.0, u);
            continue;
        }
        const f64 a_lu = -alpha * keel::log(u);
        const f64 a_lv = -alpha * keel::log(v);
        const f64 m = max(a_lu, a_lv);
        const f64 inner = keel::exp(a_lu - m) + keel::exp(a_lv - m) - keel::exp(-m);
        if (!(inner > 0.0)) {
            out[i] = 0.0;
            continue;
        }
        out[i] = keel::exp(-(m + keel::log(inner)) / alpha);
    }
    return Error::ok();
}

Error copula_pdf_frank(MatRef<f64> u_mat, f64 alpha, MutArrayRef<f64> out) noexcept {
    if (!is_finite(alpha)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u_mat.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = u_mat.rows();
    if (u_mat.cols() != 2u || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 em_a_m1 = keel::expm1(-alpha); // exp(-alpha) - 1
    for (usize i = 0; i < n; ++i) {
        const f64 u = u_mat(i, 0);
        const f64 v = u_mat(i, 1);
        if (is_nan(u) || is_nan(v)) {
            out[i] = keel::kNaN;
            continue;
        }
        if (u < 0.0 || v < 0.0 || u > 1.0 || v > 1.0) {
            out[i] = 0.0;
            continue;
        }
        if (keel::abs(alpha) < 1e-8) {
            // Smooth Taylor limit around independence (alpha == 0).
            out[i] = 1.0 + alpha * (1.0 - 2.0 * u) * (1.0 - 2.0 * v);
            continue;
        }
        const f64 em_au_m1 = keel::expm1(-alpha * u);
        const f64 em_av_m1 = keel::expm1(-alpha * v);
        const f64 denom = -em_a_m1 - em_au_m1 * em_av_m1;
        out[i] = -alpha * em_a_m1 * keel::exp(-alpha * (u + v)) / (denom * denom);
    }
    return Error::ok();
}

Error copula_cdf_frank(MatRef<f64> u_mat, f64 alpha, MutArrayRef<f64> out) noexcept {
    if (!is_finite(alpha)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u_mat.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = u_mat.rows();
    if (u_mat.cols() != 2u || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 em_a_m1 = keel::expm1(-alpha);
    for (usize i = 0; i < n; ++i) {
        const f64 u = u_mat(i, 0);
        const f64 v = u_mat(i, 1);
        if (is_nan(u) || is_nan(v)) {
            out[i] = keel::kNaN;
            continue;
        }
        if (u <= 0.0 || v <= 0.0) {
            out[i] = 0.0;
            continue;
        }
        if (u >= 1.0) {
            out[i] = min(1.0, v);
            continue;
        }
        if (v >= 1.0) {
            out[i] = min(1.0, u);
            continue;
        }
        if (keel::abs(alpha) < 1e-8) {
            out[i] = u * v * (1.0 + 0.5 * alpha * (1.0 - u) * (1.0 - v));
            continue;
        }
        const f64 ratio = (keel::expm1(-alpha * u) * keel::expm1(-alpha * v)) / em_a_m1;
        out[i] = -keel::log1p(ratio) / alpha;
    }
    return Error::ok();
}

Error copula_pdf_gumbel(MatRef<f64> u_mat, f64 alpha, MutArrayRef<f64> out) noexcept {
    if (!(alpha >= 1.0) || !is_finite(alpha)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u_mat.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = u_mat.rows();
    if (u_mat.cols() != 2u || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        const f64 u = u_mat(i, 0);
        const f64 v = u_mat(i, 1);
        if (is_nan(u) || is_nan(v)) {
            out[i] = keel::kNaN;
            continue;
        }
        if (u < 0.0 || v < 0.0 || u > 1.0 || v > 1.0) {
            out[i] = 0.0;
            continue;
        }
        if (alpha == 1.0) {
            out[i] = 1.0;
            continue;
        }
        if (u <= 0.0 || v <= 0.0 || u >= 1.0 || v >= 1.0) {
            out[i] = 0.0;
            continue;
        }
        const f64 lu = -keel::log(u);
        const f64 lv = -keel::log(v);
        // Scale by m = max(lu, lv) so pow(lu, alpha) never overflows for large alpha.
        const f64 m = max(lu, lv);
        const f64 ru = lu / m;
        const f64 rv = lv / m;
        const f64 s = keel::pow(ru, alpha) + keel::pow(rv, alpha);
        const f64 log_a = alpha * keel::log(m) + keel::log(s);
        const f64 a_inv_a = m * keel::pow(s, 1.0 / alpha);
        const f64 log_pdf = -a_inv_a - keel::log(u) - keel::log(v) + (alpha - 1.0) * (keel::log(lu) + keel::log(lv)) +
                            (1.0 / alpha - 2.0) * log_a + keel::log((alpha - 1.0) + a_inv_a);
        out[i] = keel::exp(log_pdf);
    }
    return Error::ok();
}

Error copula_cdf_gumbel(MatRef<f64> u_mat, f64 alpha, MutArrayRef<f64> out) noexcept {
    if (!(alpha >= 1.0) || !is_finite(alpha)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (u_mat.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = u_mat.rows();
    if (u_mat.cols() != 2u || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        const f64 u = u_mat(i, 0);
        const f64 v = u_mat(i, 1);
        if (is_nan(u) || is_nan(v)) {
            out[i] = keel::kNaN;
            continue;
        }
        if (u <= 0.0 || v <= 0.0) {
            out[i] = 0.0;
            continue;
        }
        if (u >= 1.0) {
            out[i] = min(1.0, v);
            continue;
        }
        if (v >= 1.0) {
            out[i] = min(1.0, u);
            continue;
        }
        if (alpha == 1.0) {
            out[i] = u * v;
            continue;
        }
        const f64 lu = -keel::log(u);
        const f64 lv = -keel::log(v);
        const f64 m = max(lu, lv);
        const f64 s = keel::pow(lu / m, alpha) + keel::pow(lv / m, alpha);
        out[i] = keel::exp(-m * keel::pow(s, 1.0 / alpha));
    }
    return Error::ok();
}

} // namespace stem::stats
