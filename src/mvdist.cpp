// stemcpp/stats/src/mvdist.cpp
// Pure zero-STL closed-form multivariate densities & CDFs: mvnpdf, mvtpdf, mnpdf,
// cholcov, corrcov, genz_sov_mvncdf, mvtcdf_mc.

#include "stem/stats.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "keel/random.h"
#include "stem/specfun.h"

using namespace keel;

namespace stem::stats {

namespace {

constexpr f64 kLog2Pi = 1.8378770664093454835606594728112352;

inline bool mul_overflows(usize a, usize b) noexcept {
    return a != 0u && b > Limits<usize>::kMax / a;
}

bool psd_quad_forms(MatRef<f64> x0, MatRef<f64> sig, Array<f64>& quad, f64& log_half_det,
                    bool& degenerate, Allocator* alloc) {
    const usize n = x0.rows();
    const usize d = sig.rows();
    Array<f64> sym(d * d, 0.0, alloc);
    for (usize j = 0; j < d; ++j) {
        for (usize i = 0; i < d; ++i) {
            const f64 v1 = sig(i, j);
            const f64 v2 = sig(j, i);
            if (!is_finite(v1) || !is_finite(v2)) {
                return false;
            }
            sym[i + j * d] = 0.5 * (v1 + v2);
        }
    }
    Array<f64> evec(d * d, 0.0, alloc);
    Array<f64> eval(d, 0.0, alloc);
    if (!linalg::eig_sym(MatRef<f64>(sym.as_ref(), d, d),
                         MutMatRef<f64>(evec.as_mut_ref(), d, d), eval.as_mut_ref(), alloc)
             .is_ok()) {
        return false;
    }

    f64 max_abs = 0.0;
    for (usize i = 0; i < d; ++i) {
        if (!is_finite(eval[i])) {
            return false;
        }
        max_abs = max(max_abs, keel::abs(eval[i]));
    }
    const f64 tol = as<f64>(d) * Limits<f64>::kEpsilon * max(max_abs, 1.0);
    for (usize i = 0; i < d; ++i) {
        if (eval[i] < -tol) {
            return false;
        }
    }

    log_half_det = 0.0;
    degenerate = false;
    for (usize i = 0; i < d; ++i) {
        if (eval[i] <= tol) {
            degenerate = true;
        }
        log_half_det += 0.5 * keel::log(max(eval[i], 0.0));
    }

    quad.assign(n, 0.0);
    for (usize i = 0; i < d; ++i) {
        if (eval[i] <= tol) {
            continue;
        }
        for (usize r = 0; r < n; ++r) {
            f64 s = 0.0;
            for (usize j = 0; j < d; ++j) {
                s += evec[j + i * d] * x0(r, j);
            }
            quad[r] += s * s / eval[i];
        }
    }
    return true;
}

Array<i32> generate_primes(usize count, Allocator* alloc) {
    Array<i32> ps(alloc);
    ps.reserve(count);
    i32 cand = 2;
    while (ps.size() < count) {
        bool ok = true;
        for (usize i = 0; i < ps.size(); ++i) {
            const i32 p = ps[i];
            if (p * p > cand) {
                break;
            }
            if (cand % p == 0) {
                ok = false;
                break;
            }
        }
        if (ok) {
            ps.push_back(cand);
        }
        ++cand;
    }
    return ps;
}

} // namespace

Error mvnpdf_full(MatRef<f64> x0, MatRef<f64> sigma, MutArrayRef<f64> out, Allocator* alloc) {
    const usize d = sigma.rows();
    if (d == 0 || sigma.cols() != d || mul_overflows(d, d)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (x0.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = x0.rows();
    if (x0.cols() != d || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> quad(scratch.allocator());
    f64 log_half_det = 0.0;
    bool degenerate = false;
    if (!psd_quad_forms(x0, sigma, quad, log_half_det, degenerate, scratch.allocator())) {
        return Error{ErrorCode::Singular};
    }
    if (degenerate) {
        for (usize r = 0; r < n; ++r) {
            out[r] = 0.0;
        }
        return Error::ok();
    }
    const f64 base = -0.5 * as<f64>(d) * kLog2Pi;
    for (usize r = 0; r < n; ++r) {
        out[r] = keel::exp(base - log_half_det - 0.5 * quad[r]);
    }
    return Error::ok();
}

Error mvnpdf_diag(MatRef<f64> x0, ArrayRef<f64> diag_var, MutArrayRef<f64> out) noexcept {
    const usize d = diag_var.size();
    if (d == 0) {
        return Error{ErrorCode::InvalidArgument};
    }
    f64 log_half_det = 0.0;
    for (usize j = 0; j < d; ++j) {
        if (!(diag_var[j] > 0.0) || !is_finite(diag_var[j])) {
            return Error{ErrorCode::InvalidArgument};
        }
        log_half_det += 0.5 * keel::log(diag_var[j]);
    }
    if (x0.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize n = x0.rows();
    if (x0.cols() != d || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 base = -0.5 * as<f64>(d) * kLog2Pi;
    for (usize r = 0; r < n; ++r) {
        f64 q = 0.0;
        for (usize j = 0; j < d; ++j) {
            const f64 dx = x0(r, j);
            q += dx * dx / diag_var[j];
        }
        out[r] = keel::exp(base - log_half_det - 0.5 * q);
    }
    return Error::ok();
}

Error mvtpdf_full(MatRef<f64> x, MatRef<f64> corr, ArrayRef<f64> df_per_row, MutArrayRef<f64> out,
                  Allocator* alloc) {
    const usize d = corr.rows();
    if (d == 0 || corr.cols() != d || mul_overflows(d, d)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (x.empty()) {
        return (df_per_row.empty() && out.empty()) ? Error::ok()
                                                   : Error{ErrorCode::InvalidArgument};
    }
    const usize n = x.rows();
    if (x.cols() != d || df_per_row.size() < n || out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize r = 0; r < n; ++r) {
        if (!(df_per_row[r] > 0.0)) {
            return Error{ErrorCode::InvalidArgument};
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> cm = Array<f64>::from(corr.flat(), scratch.allocator());
    Array<f64> sq(d, 0.0, scratch.allocator());
    bool unit_diag = true;
    for (usize i = 0; i < d; ++i) {
        const f64 diag = cm[i + i * d];
        if (!(diag > 0.0) || !is_finite(diag)) {
            return Error{ErrorCode::Singular};
        }
        sq[i] = keel::sqrt(diag);
        if (diag != 1.0) {
            unit_diag = false;
        }
    }
    if (!unit_diag) {
        for (usize j = 0; j < d; ++j) {
            for (usize i = 0; i < d; ++i) {
                cm[i + j * d] /= sq[i] * sq[j];
            }
        }
    }

    Array<f64> quad(scratch.allocator());
    f64 log_half_det = 0.0;
    bool degenerate = false;
    if (!psd_quad_forms(x, MatRef<f64>(cm.as_ref(), d, d), quad, log_half_det, degenerate,
                        scratch.allocator()) ||
        degenerate) {
        return Error{ErrorCode::Singular};
    }

    const f64 dd = as<f64>(d);
    const f64 mvn_base = -0.5 * dd * kLog2Pi;
    for (usize r = 0; r < n; ++r) {
        const f64 nu = df_per_row[r];
        if (is_inf(nu)) {
            out[r] = keel::exp(mvn_base - log_half_det - 0.5 * quad[r]);
            continue;
        }
        const f64 logpdf = stem::specfun::gammaln(0.5 * (nu + dd)) - stem::specfun::gammaln(0.5 * nu) -
                           0.5 * dd * keel::log(nu * keel::kPi) - log_half_det -
                           0.5 * (nu + dd) * keel::log1p(quad[r] / nu);
        out[r] = keel::exp(logpdf);
    }
    return Error::ok();
}

Error mnpdf_rows(MatRef<f64> x, MatRef<f64> p, MutArrayRef<f64> out) noexcept {
    if (p.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize k = p.cols();
    const usize mm = p.rows();
    if (x.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    const usize m = x.rows();
    if (x.cols() != k || (mm != 1u && mm != m) || out.size() < m) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 eps_d = Limits<f64>::kEpsilon;
    const f64 qnan = Limits<f64>::quiet_nan();

    for (usize r = 0; r < m; ++r) {
        const usize pr = (mm == 1) ? 0 : r;
        f64 n_tot = 0.0;
        bool x_bad = false;
        bool x_nan = false;
        for (usize j = 0; j < k; ++j) {
            const f64 v = x(r, j);
            if (is_nan(v)) {
                x_nan = true;
            }
            n_tot += v;
            if (v < 0.0 || !is_finite(v) || v != keel::round(v)) {
                x_bad = true;
            }
        }
        f64 p_sum = 0.0;
        bool p_bad = false;
        for (usize j = 0; j < k; ++j) {
            const f64 v = p(pr, j);
            if (!(v >= 0.0 && v <= 1.0)) {
                p_bad = true;
            }
            p_sum += v;
        }
        if (is_nan(p_sum) || keel::abs(p_sum - 1.0) > as<f64>(k) * eps_d) {
            p_bad = true;
        }
        const bool n_bad = x_nan || !is_finite(n_tot) || (n_tot < 0.0) || (keel::round(n_tot) != n_tot);
        if (p_bad || n_bad) {
            out[r] = qnan;
            continue;
        }
        if (x_bad) {
            out[r] = 0.0;
            continue;
        }
        f64 lp = stem::specfun::gammaln(n_tot + 1.0);
        for (usize j = 0; j < k; ++j) {
            const f64 xv = x(r, j);
            lp -= stem::specfun::gammaln(xv + 1.0);
            if (xv > 0.0) {
                lp += xv * keel::log(p(pr, j));
            }
        }
        out[r] = keel::exp(lp);
    }
    return Error::ok();
}

// ============================================================================
// Covariance Factorization & Multivariate CDFs (cholcov, corrcov, mvncdf, mvtcdf)
// ============================================================================

Result<CholCovResult> cholcov(MatRef<f64> sigma, Allocator* alloc, bool allow_psd) {
    if (sigma.rows() != sigma.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = sigma.rows();
    CholCovResult out(alloc);
    out.rows = 0;
    out.cols = n;
    out.non_pd_count = 0;
    if (n == 0) {
        return out;
    }

    // Validate finiteness and symmetry.
    f64 max_diag = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = sigma(i, i);
        if (!is_finite(d)) {
            return Error{ErrorCode::InvalidArgument};
        }
        max_diag = max(max_diag, keel::abs(d));
    }
    const f64 sym_tol = 10.0 * Limits<f64>::kEpsilon * max(max_diag, 1.0);
    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) {
            const f64 a = sigma(i, j);
            const f64 b = sigma(j, i);
            if (!is_finite(a) || !is_finite(b)) {
                return Error{ErrorCode::InvalidArgument};
            }
            if (keel::abs(a - b) > sym_tol * max(1.0, max(keel::abs(a), keel::abs(b)))) {
                out.non_pd_count = n;
                out.rows = 0;
                out.cols = 0;
                return out;
            }
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    // 1. Try positive-definite upper Cholesky R'*R = sigma.
    Array<f64> chol_buf(n * n, 0.0, sa);
    const usize pd_fail = linalg::cholesky_upper_checked(
        sigma, MutMatRef<f64>(chol_buf.as_mut_ref(), n, n));
    if (pd_fail == 0u) {
        out.t = Array<f64>(chol_buf.as_ref(), alloc);
        out.rows = n;
        out.cols = n;
        out.non_pd_count = 0;
        return out;
    }
    if (!allow_psd) {
        out.non_pd_count = pd_fail;
        out.rows = 0;
        out.cols = 0;
        return out;
    }

    // 2. Fall back to symmetric eigendecomposition.
    Array<f64> sym(n * n, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            sym[i + j * n] = 0.5 * (sigma(i, j) + sigma(j, i));
        }
    }
    Array<f64> evec(n * n, 0.0, sa);
    Array<f64> eval(n, 0.0, sa);
    KEEL_TRY(linalg::eig_sym(MatRef<f64>(sym.as_ref(), n, n),
                             MutMatRef<f64>(evec.as_mut_ref(), n, n), eval.as_mut_ref(), sa));

    f64 max_abs_d = 0.0;
    for (usize i = 0; i < n; ++i) {
        max_abs_d = max(max_abs_d, keel::abs(eval[i]));
    }
    const f64 tol = keel::pow(Limits<f64>::kEpsilon, 0.75) * max_abs_d;

    usize neg_cnt = 0;
    for (usize i = 0; i < n; ++i) {
        if (eval[i] < -tol) {
            ++neg_cnt;
        }
    }
    if (neg_cnt > 0) {
        out.non_pd_count = neg_cnt;
        out.rows = 0;
        out.cols = 0;
        return out;
    }

    Array<usize> keep(sa);
    keep.reserve(n);
    for (usize i = 0; i < n; ++i) {
        if (eval[i] > tol) {
            keep.push_back(i);
        }
    }
    const usize r = keep.size();
    out.t = Array<f64>(r * n, 0.0, alloc);
    for (usize k = 0; k < r; ++k) {
        const usize col = keep[k];
        usize max_j = 0;
        f64 max_abs = -1.0;
        for (usize j = 0; j < n; ++j) {
            const f64 a = keel::abs(evec[j + col * n]);
            if (a > max_abs) {
                max_abs = a;
                max_j = j;
            }
        }
        const f64 sign = (evec[max_j + col * n] < 0.0) ? -1.0 : 1.0;
        const f64 s = sign * keel::sqrt(eval[col]);
        for (usize j = 0; j < n; ++j) {
            out.t[k + j * r] = s * evec[j + col * n];
        }
    }
    out.rows = r;
    out.cols = n;
    out.non_pd_count = 0;
    return out;
}

Error corrcov(MatRef<f64> c, MutMatRef<f64> out_r, MutArrayRef<f64> out_sigma) noexcept {
    const usize n = c.rows();
    if (n == 0 || c.cols() != n || out_r.rows() != n || out_r.cols() != n || out_sigma.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        const f64 v = c(i, i);
        if (!(v >= 0.0) || !is_finite(v)) {
            return Error{ErrorCode::InvalidArgument};
        }
        out_sigma[i] = keel::sqrt(v);
    }
    const f64 nanv = Limits<f64>::quiet_nan();
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            if (i == j) {
                out_r(i, j) = (out_sigma[i] > 0.0) ? 1.0 : nanv;
            } else {
                const f64 denom = out_sigma[i] * out_sigma[j];
                out_r(i, j) = (denom == 0.0) ? nanv : (c(i, j) / denom);
            }
        }
    }
    return Error::ok();
}

Result<f64> genz_sov_mvncdf(MatRef<f64> l, ArrayRef<f64> a, ArrayRef<f64> b, usize max_evals,
                            f64 tol, Allocator* alloc) {
    const usize d = l.rows();
    if (d == 0 || l.cols() != d || a.size() != d || b.size() != d || !(tol >= 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < d; ++i) {
        if (is_nan(a[i]) || is_nan(b[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (!(l(i, i) > 0.0) || !is_finite(l(i, i))) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize k = 0; k < i; ++k) {
            if (!is_finite(l(i, k))) {
                return Error{ErrorCode::InvalidArgument};
            }
        }
    }
    for (usize i = 0; i < d; ++i) {
        if (a[i] >= b[i]) {
            return 0.0;
        }
    }

    auto eval_phi = [](f64 x) noexcept -> f64 {
        if (is_inf(x)) {
            return (x < 0.0) ? 0.0 : 1.0;
        }
        return 0.5 * keel::erfc(-x * kInvSqrt2);
    };
    const f64 d0 = eval_phi(a[0] / l(0, 0));
    const f64 e0 = eval_phi(b[0] / l(0, 0));
    const f64 f0 = max(0.0, e0 - d0);
    if (f0 == 0.0 || d <= 1) {
        return f0;
    }

    ArenaTemp scratch = get_scratch(alloc);
    const usize m = d - 1;
    const Array<i32> primes = generate_primes(m, scratch.allocator());
    Array<f64> alpha(m, 0.0, scratch.allocator());
    for (usize k = 0; k < m; ++k) {
        const f64 rt = keel::sqrt(as<f64>(primes[k]));
        alpha[k] = rt - keel::floor(rt);
    }

    Array<f64> y(m, 0.0, scratch.allocator());
    Array<f64> w(m, 0.0, scratch.allocator());
    auto eval_integrand = [&](const Array<f64>& uvec) noexcept -> f64 {
        f64 f = f0;
        f64 dp = d0;
        f64 ep = e0;
        for (usize i = 1; i < d; ++i) {
            f64 u = dp + uvec[i - 1] * (ep - dp);
            if (u < 1e-16) {
                u = 1e-16;
            }
            if (u > 1.0 - 1e-16) {
                u = 1.0 - 1e-16;
            }
            y[i - 1] = norm_inv(u, 0.0, 1.0);
            f64 s = 0.0;
            for (usize k = 0; k < i; ++k) {
                s += l(i, k) * y[k];
            }
            const f64 di = eval_phi((a[i] - s) / l(i, i));
            const f64 ei = eval_phi((b[i] - s) / l(i, i));
            const f64 diff = max(0.0, ei - di);
            f *= diff;
            if (f == 0.0) {
                return 0.0;
            }
            dp = di;
            ep = ei;
        }
        return f;
    };

    const usize n_batches = 8;
    const usize pairs_per_batch = max<usize>(64, max_evals / (2 * n_batches));
    random::Mt19937 shift_gen(5489u);
    Array<f64> shift(m, 0.0, scratch.allocator());

    f64 mean_est = 0.0;
    f64 m2 = 0.0;
    usize completed_batches = 0;
    for (usize batch = 0; batch < n_batches; ++batch) {
        for (usize k = 0; k < m; ++k) {
            shift[k] = random::uniform_f64(shift_gen);
        }
        f64 batch_sum = 0.0;
        for (usize p = 1; p <= pairs_per_batch; ++p) {
            const f64 pd = as<f64>(p);
            for (usize k = 0; k < m; ++k) {
                const f64 v = pd * alpha[k] + shift[k];
                w[k] = v - keel::floor(v);
            }
            const f64 f1 = eval_integrand(w);
            for (usize k = 0; k < m; ++k) {
                w[k] = 1.0 - w[k];
            }
            const f64 f2 = eval_integrand(w);
            batch_sum += 0.5 * (f1 + f2);
        }
        const f64 batch_mean = batch_sum / as<f64>(pairs_per_batch);
        ++completed_batches;
        const f64 delta = batch_mean - mean_est;
        mean_est += delta / as<f64>(completed_batches);
        m2 += delta * (batch_mean - mean_est);
        if (completed_batches >= 4) {
            const f64 se = keel::sqrt(m2 / as<f64>(completed_batches * (completed_batches - 1)));
            if (se <= tol) {
                break;
            }
        }
    }
    return min(1.0, max(0.0, mean_est));
}

Result<f64> mvtcdf_mc(MatRef<f64> l, f64 df, ArrayRef<f64> xl, ArrayRef<f64> xu, i32 n_samples,
                      u64 seed, Allocator* alloc) {
    const usize d = l.rows();
    if (d == 0 || l.cols() != d || xl.size() != d || xu.size() != d || !(df > 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < d; ++i) {
        if (is_nan(xl[i]) || is_nan(xu[i])) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (!(l(i, i) > 0.0) || !is_finite(l(i, i))) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize k = 0; k < i; ++k) {
            if (!is_finite(l(i, k))) {
                return Error{ErrorCode::InvalidArgument};
            }
        }
    }
    for (usize i = 0; i < d; ++i) {
        if (xl[i] >= xu[i]) {
            return 0.0;
        }
    }
    if (d == 1) {
        const f64 fu = is_inf(xu[0]) ? (xu[0] > 0.0 ? 1.0 : 0.0) : t_cdf(xu[0] / l(0, 0), df);
        const f64 fl = is_inf(xl[0]) ? (xl[0] > 0.0 ? 1.0 : 0.0) : t_cdf(xl[0] / l(0, 0), df);
        return max(0.0, fu - fl);
    }
    if (n_samples < 2) {
        n_samples = 2;
    }
    if (n_samples % 2 != 0) {
        ++n_samples;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> z(d, 0.0, scratch.allocator());
    Array<f64> y(d, 0.0, scratch.allocator());
    random::Xoshiro256PlusPlus gen(seed);

    i32 hits = 0;
    const i32 half_n = n_samples / 2;
    for (i32 k = 0; k < half_n; ++k) {
        for (usize j = 0; j < d; ++j) {
            z[j] = random::normal_f64(gen);
        }
        const f64 chi2_draw = is_inf(df) ? df : max(random::chi_squared_f64(gen, df), 1e-300);
        const f64 scale = is_inf(df) ? 1.0 : keel::sqrt(df / chi2_draw);
        // Pass 1: +z
        bool inside = true;
        for (usize j = 0; j < d; ++j) {
            f64 s = 0.0;
            for (usize k2 = 0; k2 <= j; ++k2) {
                s += l(j, k2) * z[k2];
            }
            y[j] = s * scale;
            if (y[j] < xl[j] || y[j] > xu[j]) {
                inside = false;
            }
        }
        if (inside) {
            ++hits;
        }
        // Pass 2: -z (antithetic)
        inside = true;
        for (usize j = 0; j < d; ++j) {
            const f64 yj = -y[j];
            if (yj < xl[j] || yj > xu[j]) {
                inside = false;
                break;
            }
        }
        if (inside) {
            ++hits;
        }
    }
    return as<f64>(hits) / as<f64>(n_samples);
}

} // namespace stem::stats
