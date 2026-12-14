#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/math.h"

namespace stem::stats {

namespace {

constexpr f64 kMadNormalScale = 1.4826022185056;

[[nodiscard]] f64 ks_unit_pdf(f64 u, KsKernel k) noexcept {
    switch (k) {
    case KsKernel::Normal:
        return keel::kInvSqrt2Pi * keel::exp(-0.5 * u * u);
    case KsKernel::Box:
        return (keel::abs(u) <= 1.0) ? 0.5 : 0.0;
    case KsKernel::Triangle:
        return (keel::abs(u) <= 1.0) ? (1.0 - keel::abs(u)) : 0.0;
    case KsKernel::Epanechnikov:
        return (keel::abs(u) <= 1.0) ? (0.75 * (1.0 - u * u)) : 0.0;
    }
    return 0.0;
}

[[nodiscard]] f64 ks_unit_cdf(f64 u, KsKernel k) noexcept {
    switch (k) {
    case KsKernel::Normal:
        return 0.5 * (1.0 + keel::erf(u / keel::sqrt(2.0)));
    case KsKernel::Box:
        if (u <= -1.0) return 0.0;
        if (u >= 1.0) return 1.0;
        return 0.5 * (u + 1.0);
    case KsKernel::Triangle:
        if (u <= -1.0) return 0.0;
        if (u >= 1.0) return 1.0;
        if (u <= 0.0) return 0.5 * (u + 1.0) * (u + 1.0);
        return 1.0 - 0.5 * (1.0 - u) * (1.0 - u);
    case KsKernel::Epanechnikov:
        if (u <= -1.0) return 0.0;
        if (u >= 1.0) return 1.0;
        return 0.5 + 0.75 * u - 0.25 * u * u * u;
    }
    return 0.0;
}

[[nodiscard]] f64 ks_bw_factor(KsKernel k) noexcept {
    switch (k) {
    case KsKernel::Normal:
        return 1.0;
    case KsKernel::Box:
        return keel::sqrt(3.0);
    case KsKernel::Triangle:
        return keel::sqrt(6.0);
    case KsKernel::Epanechnikov:
        return keel::sqrt(5.0);
    }
    return 1.0;
}

[[nodiscard]] f64 sorted_median(ArrayRef<f64> sorted) noexcept {
    const usize n = sorted.size();
    if (n == usize{0}) return Limits<f64>::quiet_nan();
    if ((n & usize{1}) == usize{1}) return sorted[n / usize{2}];
    return 0.5 * (sorted[n / usize{2} - usize{1}] + sorted[n / usize{2}]);
}

void detrend_design_fit(const f64* w, usize n, usize k, const f64* src, f64* dst,
                        Allocator* alloc) {
    keel::ArenaTemp sc = keel::get_scratch(alloc);
    Allocator* salloc = sc.allocator();
    Array<f64> g(k * k, 0.0, salloc);
    Array<f64> rhs(k, 0.0, salloc);
    for (usize a = usize{0}; a < k; ++a) {
        for (usize b = a; b < k; ++b) {
            f64 s = 0.0;
            for (usize r = usize{0}; r < n; ++r) {
                s += w[a * n + r] * w[b * n + r];
            }
            g[a * k + b] = s;
            g[b * k + a] = s;
        }
        f64 s = 0.0;
        for (usize r = usize{0}; r < n; ++r) {
            s += w[a * n + r] * src[r];
        }
        rhs[a] = s;
    }

    Array<u8> free_var(k, u8{0}, salloc);
    for (usize col = usize{0}; col < k; ++col) {
        usize piv = col;
        f64 best = keel::abs(g[col * k + col]);
        for (usize r2 = col + usize{1}; r2 < k; ++r2) {
            const f64 v = keel::abs(g[r2 * k + col]);
            if (v > best) {
                best = v;
                piv = r2;
            }
        }
        if (best <= 0.0) {
            free_var[col] = u8{1};
            continue;
        }
        if (piv != col) {
            for (usize j = usize{0}; j < k; ++j) {
                keel::swap(g[col * k + j], g[piv * k + j]);
            }
            keel::swap(rhs[col], rhs[piv]);
        }
        const f64 d = g[col * k + col];
        for (usize r2 = col + usize{1}; r2 < k; ++r2) {
            const f64 f = g[r2 * k + col] / d;
            if (f == 0.0) continue;
            for (usize j = col; j < k; ++j) {
                g[r2 * k + j] -= f * g[col * k + j];
            }
            rhs[r2] -= f * rhs[col];
        }
    }

    Array<f64> coef(k, 0.0, salloc);
    for (usize ii = k; ii-- > usize{0};) {
        if (free_var[ii] != u8{0}) {
            coef[ii] = 0.0;
            continue;
        }
        f64 s = rhs[ii];
        for (usize j = ii + usize{1}; j < k; ++j) {
            s -= g[ii * k + j] * coef[j];
        }
        coef[ii] = s / g[ii * k + ii];
    }
    for (usize r = usize{0}; r < n; ++r) {
        f64 fit = 0.0;
        for (usize a = usize{0}; a < k; ++a) {
            fit += w[a * n + r] * coef[a];
        }
        dst[r] = src[r] - fit;
    }
}

} // namespace

Error weighted_midranks(ArrayRef<f64> x, ArrayRef<f64> weights, MutArrayRef<f64> out_ranks,
                        Allocator* alloc) {
    const usize n = x.size();
    if (out_ranks.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!weights.empty() && weights.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == usize{0}) {
        return Error::ok();
    }
    if (weights.empty()) {
        const Result<f64> tr = tiedrank(x, out_ranks, alloc);
        return tr.is_ok() ? Error::ok() : tr.error();
    }

    const f64 nan_v = Limits<f64>::quiet_nan();
    for (usize i = usize{0}; i < n; ++i) {
        if (keel::is_nan(x[i])) {
            for (usize j = usize{0}; j < n; ++j) {
                out_ranks[j] = nan_v;
            }
            return Error::ok();
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<usize> idx(n, usize{0}, scratch.allocator());
    for (usize i = usize{0}; i < n; ++i) {
        idx[i] = i;
    }
    keel::stable_sort(idx.begin(), idx.end(),
                      [&](usize a, usize b) noexcept { return x[a] < x[b]; });

    f64 w_prev = 0.0;
    usize i = usize{0};
    while (i < n) {
        usize j = i;
        const f64 v = x[idx[i]];
        f64 w_group = weights[idx[i]];
        while (j + usize{1} < n && x[idx[j + usize{1}]] == v) {
            ++j;
            w_group += weights[idx[j]];
        }
        const f64 avg = w_prev + 0.5 * (1.0 + w_group);
        for (usize k = i; k <= j; ++k) {
            out_ranks[idx[k]] = avg;
        }
        w_prev += w_group;
        i = j + usize{1};
    }
    return Error::ok();
}

f64 kendall_tau_b(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> weights) noexcept {
    const usize n = x.size();
    const f64 nan_v = Limits<f64>::quiet_nan();
    if (y.size() != n || n < usize{2}) {
        return nan_v;
    }
    const bool has_w = !weights.empty();
    if (has_w && weights.size() != n) {
        return nan_v;
    }

    f64 s = 0.0;
    f64 n0 = 0.0;
    f64 n1 = 0.0;
    f64 n2 = 0.0;
    for (usize i = usize{0}; i < n; ++i) {
        const f64 ai = x[i];
        const f64 bi = y[i];
        if (keel::is_nan(ai) || keel::is_nan(bi)) {
            return nan_v;
        }
        const f64 wi = has_w ? weights[i] : 1.0;
        for (usize j = i + usize{1}; j < n; ++j) {
            const f64 aj = x[j];
            const f64 bj = y[j];
            if (keel::is_nan(aj) || keel::is_nan(bj)) {
                return nan_v;
            }
            const f64 wj = has_w ? weights[j] : 1.0;
            const f64 wij = wi * wj;
            n0 += wij;
            const f64 da = aj - ai;
            const f64 db = bj - bi;
            const bool tie_a = (da == 0.0);
            const bool tie_b = (db == 0.0);
            if (tie_a) n1 += wij;
            if (tie_b) n2 += wij;
            if (!tie_a && !tie_b) {
                s += ((da > 0.0) == (db > 0.0)) ? wij : -wij;
            }
        }
    }
    const f64 denom = keel::sqrt((n0 - n1) * (n0 - n2));
    if (!(denom > 0.0)) {
        return nan_v;
    }
    return s / denom;
}

Result<KsDensityResult> ksdensity_1d(ArrayRef<f64> x, ArrayRef<f64> weights,
                                     ArrayRef<f64> query_pts, usize num_points, f64 bw_user,
                                     KsKernel kernel, KsMode mode, f64 support_lo, f64 support_hi,
                                     bool reflection_boundary, Allocator* alloc) {
    const usize n = x.size();
    if (n == usize{0}) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!weights.empty() && weights.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }

    const bool has_lo = keel::is_finite(support_lo);
    const bool has_hi = keel::is_finite(support_hi);
    if (has_lo && has_hi && !(support_lo < support_hi)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool has_bounds = has_lo || has_hi;
    const bool use_reflection = has_bounds && reflection_boundary;
    const bool use_log_transform = has_bounds && !use_reflection;

    auto fwd_transform = [&](f64 v) noexcept -> f64 {
        if (has_lo && has_hi) return keel::log((v - support_lo) / (support_hi - v));
        if (has_lo) return keel::log(v - support_lo);
        return -keel::log(support_hi - v);
    };
    auto inv_transform = [&](f64 y) noexcept -> f64 {
        if (has_lo && has_hi) {
            const f64 ey = keel::exp(y);
            return (support_lo + support_hi * ey) / (1.0 + ey);
        }
        if (has_lo) return support_lo + keel::exp(y);
        return support_hi - keel::exp(-y);
    };
    auto jac_transform = [&](f64 v) noexcept -> f64 {
        if (has_lo && has_hi) return (support_hi - support_lo) / ((v - support_lo) * (support_hi - v));
        if (has_lo) return 1.0 / (v - support_lo);
        return 1.0 / (support_hi - v);
    };

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> xv(n, salloc);
    Array<f64> wv(n, 1.0, salloc);
    if (!weights.empty()) {
        for (usize i = usize{0}; i < n; ++i) {
            wv[i] = weights[i];
        }
    }
    for (usize i = usize{0}; i < n; ++i) {
        const f64 v = x[i];
        if ((has_lo && !(v > support_lo)) || (has_hi && !(v < support_hi))) {
            return Error{ErrorCode::InvalidArgument};
        }
        xv[i] = use_log_transform ? fwd_transform(v) : v;
    }

    f64 w_sum = 0.0;
    for (usize i = usize{0}; i < n; ++i) {
        w_sum += wv[i];
    }
    if (!(w_sum > 0.0)) {
        w_sum = keel::as<f64>(n);
    }
    const f64 w_inv = 1.0 / w_sum;

    Array<usize> idx(n, salloc);
    for (usize i = usize{0}; i < n; ++i) {
        idx[i] = i;
    }
    keel::sort(idx.begin(), idx.end(), [&](usize a, usize b) noexcept { return xv[a] < xv[b]; });

    Array<f64> xs(n, salloc);
    Array<f64> ws(n, salloc);
    for (usize i = usize{0}; i < n; ++i) {
        xs[i] = xv[idx[i]];
        ws[i] = wv[idx[i]];
    }

    f64 bw = bw_user;
    if (!(bw > 0.0)) {
        const f64 med = sorted_median(xs.as_ref());
        Array<f64> dev(n, salloc);
        for (usize i = usize{0}; i < n; ++i) {
            dev[i] = keel::abs(xs[i] - med);
        }
        keel::sort(dev.begin(), dev.end());
        const f64 mad = sorted_median(dev.as_ref());
        f64 sigma = (mad > 0.0) ? (mad / 0.6745) : 0.0;
        if (!(sigma > 0.0)) {
            auto pct = [&](f64 p) noexcept -> f64 {
                const f64 pos = p * (keel::as<f64>(n) - 1.0);
                const usize lo = keel::as<usize>(keel::floor(pos));
                const usize hi = keel::as<usize>(keel::ceil(pos));
                const f64 t = pos - keel::as<f64>(lo);
                return xs[lo] * (1.0 - t) + xs[hi] * t;
            };
            const f64 iqr_v = pct(0.75) - pct(0.25);
            sigma = (iqr_v > 0.0) ? (iqr_v / 1.349) : 1.0;
        }
        bw = sigma * keel::pow(4.0 / (3.0 * keel::as<f64>(n)), 0.2);
        if (!(bw > 0.0)) {
            bw = 1.0;
        }
    }

    const f64 h_eff = bw * ks_bw_factor(kernel);
    const f64 inv_h = 1.0 / h_eff;

    KsDensityResult out(alloc);
    out.bandwidth = bw;

    if (query_pts.empty()) {
        const usize m = (num_points > usize{0}) ? num_points : usize{100};
        out.xi.resize(m);
        if (use_log_transform) {
            const f64 ymin = xs.front() - 3.0 * h_eff;
            const f64 ymax = xs.back() + 3.0 * h_eff;
            if (m == usize{1}) {
                out.xi[0] = inv_transform(ymin);
            } else {
                const f64 step = (ymax - ymin) / keel::as<f64>(m - usize{1});
                for (usize i = usize{0}; i < m; ++i) {
                    const f64 yi = (i + usize{1} == m) ? ymax : (ymin + step * keel::as<f64>(i));
                    out.xi[i] = inv_transform(yi);
                }
            }
        } else {
            f64 xmin = xs.front() - 3.0 * h_eff;
            f64 xmax = xs.back() + 3.0 * h_eff;
            if (has_lo && xmin < support_lo) xmin = support_lo;
            if (has_hi && xmax > support_hi) xmax = support_hi;
            if (m == usize{1}) {
                out.xi[0] = xmin;
            } else {
                const f64 step = (xmax - xmin) / keel::as<f64>(m - usize{1});
                for (usize i = usize{0}; i < m; ++i) {
                    out.xi[i] = xmin + step * keel::as<f64>(i);
                }
                out.xi[m - usize{1}] = xmax;
            }
        }
    } else {
        out.xi.resize(query_pts.size());
        for (usize i = usize{0}; i < query_pts.size(); ++i) {
            out.xi[i] = query_pts[i];
        }
    }

    const usize m = out.xi.size();
    out.f.resize(m);
    f64* fd = out.f.data();
    const f64* grid = out.xi.data();

    auto eval_windowed_pdf = [&](f64 q, bool use_win, f64 cutoff) noexcept -> f64 {
        usize i0 = usize{0};
        usize i1 = n;
        if (use_win && n > usize{0}) {
            const f64 lo = q - cutoff;
            const f64 hi = q + cutoff;
            i0 = keel::as<usize>(keel::lower_bound(xs.begin(), xs.end(), lo) - xs.begin());
            if (i0 >= n) i0 = n - usize{1};
            const usize r_idx =
                keel::as<usize>(keel::lower_bound(xs.begin(), xs.end(), hi) - xs.begin());
            i1 = keel::min(n, r_idx + usize{1});
        }
        f64 sum = 0.0;
        for (usize i = i0; i < i1; ++i) {
            sum += ws[i] * ks_unit_pdf((q - xs[i]) * inv_h, kernel);
        }
        return sum * inv_h * w_inv;
    };

    if (mode == KsMode::Pdf) {
        const bool use_win = (n * m > usize{30000});
        const f64 cutoff = ((kernel == KsKernel::Normal) ? 4.0 : 1.0) * h_eff;
        for (usize j = usize{0}; j < m; ++j) {
            const f64 xq = grid[j];
            if (has_bounds && ((has_lo && !(xq > support_lo)) || (has_hi && !(xq < support_hi)))) {
                fd[j] = 0.0;
                continue;
            }
            if (use_log_transform) {
                const f64 yq = fwd_transform(xq);
                fd[j] = eval_windowed_pdf(yq, use_win, cutoff) * jac_transform(xq);
            } else if (use_reflection) {
                f64 val = eval_windowed_pdf(xq, use_win, cutoff);
                if (has_lo) val += eval_windowed_pdf(2.0 * support_lo - xq, use_win, cutoff);
                if (has_hi) val += eval_windowed_pdf(2.0 * support_hi - xq, use_win, cutoff);
                fd[j] = val;
            } else {
                fd[j] = eval_windowed_pdf(xq, use_win, cutoff);
            }
        }
        return out;
    }

    if (mode == KsMode::Cdf || mode == KsMode::Survivor || mode == KsMode::CumHazard) {
        const f64 cutoff = ((kernel == KsKernel::Normal) ? 4.0 : 1.0) * h_eff;
        Array<f64> w_prefix(n + usize{1}, 0.0, salloc);
        for (usize i = usize{0}; i < n; ++i) {
            w_prefix[i + usize{1}] = w_prefix[i] + ws[i];
        }
        auto eval_raw_cdf = [&](f64 q) noexcept -> f64 {
            usize i0 = usize{0};
            usize i1 = n;
            if (n > usize{0}) {
                const f64 lo = q - cutoff;
                const f64 hi = q + cutoff;
                i0 = keel::as<usize>(keel::lower_bound(xs.begin(), xs.end(), lo) - xs.begin());
                const usize r_idx =
                    keel::as<usize>(keel::lower_bound(xs.begin(), xs.end(), hi) - xs.begin());
                i1 = keel::min(n, r_idx + usize{1});
            }
            f64 sum = w_prefix[i0];
            for (usize i = i0; i < i1; ++i) {
                sum += ws[i] * ks_unit_cdf((q - xs[i]) * inv_h, kernel);
            }
            return sum * w_inv;
        };
        for (usize j = usize{0}; j < m; ++j) {
            const f64 xq = grid[j];
            f64 cdf_v = 0.0;
            if (has_lo && xq <= support_lo) {
                cdf_v = 0.0;
            } else if (has_hi && xq >= support_hi) {
                cdf_v = 1.0;
            } else if (use_log_transform) {
                cdf_v = eval_raw_cdf(fwd_transform(xq));
            } else if (use_reflection) {
                cdf_v = eval_raw_cdf(xq);
                if (has_lo) cdf_v -= eval_raw_cdf(2.0 * support_lo - xq);
                if (has_hi) cdf_v += (1.0 - eval_raw_cdf(2.0 * support_hi - xq));
                cdf_v = keel::clamp(cdf_v, 0.0, 1.0);
            } else {
                cdf_v = eval_raw_cdf(xq);
            }
            if (mode == KsMode::Cdf) {
                fd[j] = cdf_v;
            } else if (mode == KsMode::Survivor) {
                fd[j] = 1.0 - cdf_v;
            } else {
                fd[j] = -keel::log(keel::max(1.0 - cdf_v, 1e-300));
            }
        }
        return out;
    }

    // KsMode::Icdf
    const f64 nan_v = Limits<f64>::quiet_nan();
    const f64 inf_v = Limits<f64>::infinity();
    auto cdf_at = [&](f64 xq) noexcept -> f64 {
        f64 s = 0.0;
        for (usize i = usize{0}; i < n; ++i) {
            s += ws[i] * ks_unit_cdf((xq - xs[i]) * inv_h, kernel);
        }
        return s * w_inv;
    };
    auto pdf_at = [&](f64 xq) noexcept -> f64 {
        f64 s = 0.0;
        for (usize i = usize{0}; i < n; ++i) {
            s += ws[i] * ks_unit_pdf((xq - xs[i]) * inv_h, kernel);
        }
        return s * inv_h * w_inv;
    };

    constexpr usize kGridLen = usize{100};
    Array<f64> gx(kGridLen, salloc);
    Array<f64> gf(kGridLen, salloc);
    {
        const f64 gmin = xs.front();
        const f64 gmax = xs.back();
        const f64 step = (gmax - gmin) / keel::as<f64>(kGridLen - usize{1});
        for (usize g = usize{0}; g < kGridLen; ++g) {
            gx[g] = (g + usize{1} == kGridLen) ? gmax : (gmin + step * keel::as<f64>(g));
            gf[g] = cdf_at(gx[g]);
        }
    }
    const f64 min_df0 = keel::sqrt(Limits<f64>::kEpsilon);
    for (usize j = usize{0}; j < m; ++j) {
        const f64 p = grid[j];
        if (keel::is_nan(p) || p < 0.0 || p > 1.0) {
            fd[j] = nan_v;
            continue;
        }
        if (p == 0.0) {
            fd[j] = has_lo ? support_lo : -inf_v;
            continue;
        }
        if (p == 1.0) {
            fd[j] = has_hi ? support_hi : inf_v;
            continue;
        }
        f64 x0 = 0.0;
        if (p <= gf.front()) {
            x0 = gx.front();
        } else if (p >= gf.back()) {
            x0 = gx.back();
        } else {
            usize lo = usize{0};
            while (lo + usize{1} < kGridLen && gf[lo + usize{1}] < p) {
                ++lo;
            }
            const f64 denom = gf[lo + usize{1}] - gf[lo];
            const f64 t = (denom != 0.0) ? ((p - gf[lo]) / denom) : 0.0;
            x0 = gx[lo] + t * (gx[lo + usize{1}] - gx[lo]);
        }
        for (i32 iter = i32{0}; iter < i32{100}; ++iter) {
            const f64 f0 = cdf_at(x0);
            f64 df0 = pdf_at(x0);
            if (df0 < min_df0) df0 = min_df0;
            const f64 dp = p - f0;
            const f64 dx = dp / df0;
            x0 += dx;
            if (keel::abs(dx) <= 1e-6 * keel::abs(x0) || keel::abs(dp) <= 1e-8) {
                break;
            }
        }
        fd[j] = use_log_transform ? inv_transform(x0) : x0;
    }
    return out;
}

Result<EcdfResult> ecdf_1d(ArrayRef<f64> y, ArrayRef<f64> freq, EcdfMode mode, f64 alpha,
                           bool want_bounds, Allocator* alloc, ArrayRef<f64> censoring) {
    const usize n = y.size();
    const bool has_freq = !freq.empty();
    const bool has_cens = !censoring.empty();
    if ((has_freq && freq.size() != n) || (has_cens && censoring.size() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }

    EcdfResult out(alloc);
    if (n == usize{0}) {
        return out;
    }

    struct ValWeight {
        f64 val;
        f64 wt;
        bool cens;
    };
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<ValWeight> vw(salloc);
    vw.reserve(n);
    f64 w_total = 0.0;
    for (usize i = usize{0}; i < n; ++i) {
        const f64 s = y[i];
        const f64 w = has_freq ? freq[i] : 1.0;
        const bool c = has_cens ? (censoring[i] != 0.0) : false;
        if (keel::is_nan(s) || keel::is_nan(w) || w <= 0.0) continue;
        if (has_cens && keel::is_nan(censoring[i])) continue;
        vw.push_back({s, w, c});
        w_total += w;
    }
    if (vw.empty() || !(w_total > 0.0)) {
        return out;
    }

    keel::sort(vw.begin(), vw.end(),
               [](const ValWeight& a, const ValWeight& b) noexcept { return a.val < b.val; });

    Array<f64> fs(salloc);
    Array<f64> at_risk(salloc);
    Array<f64> events(salloc);
    fs.push_back(0.0);
    out.x.push_back(vw.front().val);
    at_risk.push_back(w_total);
    events.push_back(0.0);

    f64 cum_removed = 0.0;
    f64 surv = 1.0;
    usize i = usize{0};
    while (i < vw.size()) {
        usize j = i + usize{1};
        f64 d_block = vw[i].cens ? 0.0 : vw[i].wt;
        f64 w_block = vw[i].wt;
        while (j < vw.size() && vw[j].val == vw[i].val) {
            if (!vw[j].cens) d_block += vw[j].wt;
            w_block += vw[j].wt;
            ++j;
        }
        const f64 n_i = w_total - cum_removed;
        cum_removed += w_block;
        if (d_block > 0.0) {
            if (has_cens) {
                surv *= keel::max(0.0, 1.0 - d_block / n_i);
                fs.push_back(1.0 - surv);
            } else {
                fs.push_back(cum_removed / w_total);
            }
            out.x.push_back(vw[i].val);
            at_risk.push_back(n_i);
            events.push_back(d_block);
        }
        i = j;
    }

    const usize len = fs.size();
    out.f.resize(len);
    if (mode == EcdfMode::Cdf) {
        for (usize k = usize{0}; k < len; ++k) {
            out.f[k] = fs[k];
        }
    } else if (mode == EcdfMode::Survivor) {
        for (usize k = usize{0}; k < len; ++k) {
            out.f[k] = 1.0 - fs[k];
        }
    } else {
        out.f[0] = 0.0;
        f64 h = 0.0;
        for (usize k = usize{1}; k < len; ++k) {
            if (at_risk[k] > 0.0) {
                h += events[k] / at_risk[k];
            }
            out.f[k] = h;
        }
    }

    if (!want_bounds) {
        return out;
    }

    const f64 nan_v = Limits<f64>::quiet_nan();
    out.flo.resize(len);
    out.fup.resize(len);
    const f64 z = -norm_inv(0.5 * alpha, 0.0, 1.0);
    f64 gw_sum = 0.0;
    for (usize k = usize{0}; k < len; ++k) {
        if (k == usize{0} || k + usize{1} == len) {
            out.flo[k] = nan_v;
            out.fup[k] = nan_v;
            continue;
        }
        const f64 fv = out.f[k];
        f64 se = 0.0;
        if (has_cens) {
            const f64 ni = at_risk[k];
            const f64 di = events[k];
            if (ni > di && ni > 0.0) gw_sum += di / (ni * (ni - di));
            const f64 sv = (mode == EcdfMode::Survivor) ? fv : (1.0 - fv);
            se = sv * keel::sqrt(gw_sum);
        } else {
            se = keel::sqrt(fv * (1.0 - fv) / w_total);
        }
        out.flo[k] = keel::clamp(fv - z * se, 0.0, 1.0);
        out.fup[k] = keel::clamp(fv + z * se, 0.0, 1.0);
    }
    return out;
}

Error ecdfhist_1d(ArrayRef<f64> f, ArrayRef<f64> x, usize num_bins, MutArrayRef<f64> out_n,
                  MutArrayRef<f64> out_centers) noexcept {
    if (num_bins < usize{1} || f.size() != x.size() || out_n.size() < num_bins ||
        out_centers.size() < num_bins) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize lf = f.size();
    if (lf < usize{2}) {
        for (usize k = usize{0}; k < num_bins; ++k) {
            out_n[k] = 0.0;
            out_centers[k] = 0.0;
        }
        return Error::ok();
    }

    const usize k_steps = lf - usize{1};
    const f64 xmin = x[1];
    const f64 xmax = x[k_steps];
    const f64 width = (xmax > xmin) ? ((xmax - xmin) / keel::as<f64>(num_bins)) : 1.0;

    for (usize k = usize{0}; k < num_bins; ++k) {
        out_centers[k] = xmin + (keel::as<f64>(k) + 0.5) * width;
        out_n[k] = 0.0;
    }
    if (!(xmax > xmin)) {
        out_n[num_bins / usize{2}] = 1.0 / width;
        return Error::ok();
    }

    const i64 max_bin = keel::as<i64>(num_bins) - i64{1};
    for (usize k = usize{0}; k < k_steps; ++k) {
        const f64 v = x[k + usize{1}];
        const f64 prob = f[k + usize{1}] - f[k];
        i64 bin = keel::as<i64>(keel::ceil((v - xmin) / width)) - i64{1};
        if (bin < i64{0}) bin = i64{0};
        if (bin > max_bin) bin = max_bin;
        out_n[keel::as<usize>(bin)] += prob;
    }
    for (usize k = usize{0}; k < num_bins; ++k) {
        out_n[k] /= width;
    }
    return Error::ok();
}

Error ecdfhist_centers_1d(ArrayRef<f64> f, ArrayRef<f64> x, ArrayRef<f64> centers,
                          MutArrayRef<f64> out_n, MutArrayRef<f64> out_centers) noexcept {
    const usize K = centers.size();
    if (K < usize{1} || f.size() != x.size() || out_n.size() < K || out_centers.size() < K) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize b = usize{0}; b < K; ++b) {
        if (b > usize{0} && !(centers[b] > centers[b - usize{1}])) {
            return Error{ErrorCode::InvalidArgument};
        }
        out_centers[b] = centers[b];
        out_n[b] = 0.0;
    }
    const usize lf = f.size();
    if (lf < usize{2}) {
        return Error::ok();
    }
    const usize k_steps = lf - usize{1};
    if (K == usize{1}) {
        const f64 w = (x[k_steps] > x[1]) ? (x[k_steps] - x[1]) : 1.0;
        out_n[0] = (f[k_steps] - f[0]) / w;
        return Error::ok();
    }
    for (usize k = usize{0}; k < k_steps; ++k) {
        const f64 v = x[k + usize{1}];
        const f64 prob = f[k + usize{1}] - f[k];
        usize b = usize{0};
        while (b + usize{1} < K && v > 0.5 * (centers[b] + centers[b + usize{1}])) {
            ++b;
        }
        out_n[b] += prob;
    }
    for (usize b = usize{0}; b < K; ++b) {
        const f64 lo = (b == usize{0})
            ? (centers[0] - 0.5 * (centers[1] - centers[0]))
            : (0.5 * (centers[b - usize{1}] + centers[b]));
        const f64 hi = (b + usize{1} == K)
            ? (centers[K - usize{1}] + 0.5 * (centers[K - usize{1}] - centers[K - usize{2}]))
            : (0.5 * (centers[b] + centers[b + usize{1}]));
        const f64 w = (hi > lo) ? (hi - lo) : 1.0;
        out_n[b] /= w;
    }
    return Error::ok();
}

Result<OutlierBounds> detect_outliers_1d(ArrayRef<f64> x, OutlierMethod method,
                                         f64 threshold_factor, f64 lo_pct, f64 hi_pct,
                                         MutArrayRef<u8> out_mask, Allocator* alloc) {
    const usize n = x.size();
    if (out_mask.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    OutlierBounds bounds;
    bounds.center = Limits<f64>::quiet_nan();
    bounds.lo = -Limits<f64>::infinity();
    bounds.hi = Limits<f64>::infinity();
    for (usize i = usize{0}; i < n; ++i) {
        out_mask[i] = u8{0};
    }
    if (n == usize{0}) {
        return bounds;
    }

    if (method == OutlierMethod::Mean) {
        f64 s = 0.0;
        f64 ss = 0.0;
        usize k = usize{0};
        for (usize i = usize{0}; i < n; ++i) {
            if (keel::is_nan(x[i])) continue;
            s += x[i];
            ss += x[i] * x[i];
            ++k;
        }
        if (k < usize{2}) {
            return bounds;
        }
        const f64 m = s / keel::as<f64>(k);
        const f64 v = (ss - keel::as<f64>(k) * m * m) / keel::as<f64>(k - usize{1});
        const f64 sd = keel::sqrt(keel::max(0.0, v));
        const f64 t = threshold_factor * sd;
        bounds.center = m;
        bounds.lo = m - t;
        bounds.hi = m + t;
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        Array<f64> buf(scratch.allocator());
        buf.reserve(n);
        for (usize i = usize{0}; i < n; ++i) {
            if (!keel::is_nan(x[i])) {
                buf.push_back(x[i]);
            }
        }
        if (buf.empty()) {
            return bounds;
        }
        keel::sort(buf.begin(), buf.end());

        if (method == OutlierMethod::Quartiles) {
            if (buf.size() < usize{4}) {
                return bounds;
            }
            auto quant = [&](f64 p) noexcept -> f64 {
                const f64 h = p * keel::as<f64>(buf.size()) - 0.5;
                if (h <= 0.0) {
                    return buf.front();
                }
                const usize f = keel::as<usize>(keel::floor(h));
                if (f + usize{1} >= buf.size()) {
                    return buf.back();
                }
                const f64 frac = h - keel::as<f64>(f);
                return buf[f] + frac * (buf[f + usize{1}] - buf[f]);
            };
            const f64 q1 = quant(0.25);
            const f64 q3 = quant(0.75);
            const f64 iqr_v = q3 - q1;
            bounds.center = 0.5 * (q1 + q3);
            bounds.lo = q1 - threshold_factor * iqr_v;
            bounds.hi = q3 + threshold_factor * iqr_v;
        } else if (method == OutlierMethod::Percentiles) {
            auto prc = [&](f64 p) noexcept -> f64 {
                const f64 q = (p / 100.0) * keel::as<f64>(buf.size()) - 0.5;
                if (q <= 0.0) return buf.front();
                if (q >= keel::as<f64>(buf.size() - usize{1})) return buf.back();
                const usize f = keel::as<usize>(keel::floor(q));
                const f64 fr = q - keel::as<f64>(f);
                return buf[f] + fr * (buf[f + usize{1}] - buf[f]);
            };
            bounds.lo = prc(lo_pct);
            bounds.hi = prc(hi_pct);
            bounds.center = 0.5 * (bounds.lo + bounds.hi);
        } else {
            const f64 med = sorted_median(buf.as_ref());
            Array<f64> dev(buf.size(), scratch.allocator());
            for (usize i = usize{0}; i < buf.size(); ++i) {
                dev[i] = keel::abs(buf[i] - med);
            }
            keel::sort(dev.begin(), dev.end());
            const f64 mad = sorted_median(dev.as_ref());
            const f64 t = threshold_factor * (mad * kMadNormalScale);
            bounds.center = med;
            bounds.lo = med - t;
            bounds.hi = med + t;
        }
    }

    for (usize i = usize{0}; i < n; ++i) {
        if (!keel::is_nan(x[i]) && (x[i] < bounds.lo || x[i] > bounds.hi)) {
            out_mask[i] = u8{1};
        }
    }
    return bounds;
}

Error detect_moving_outliers_1d(ArrayRef<f64> x, bool is_median, f64 threshold_factor, i64 hb,
                                i64 hf, ArrayRef<f64> sample_pts, f64 hb_span, f64 hf_span,
                                bool two_elem_win, MutArrayRef<u8> out_mask,
                                MutArrayRef<f64> out_center, MutArrayRef<f64> out_lo,
                                MutArrayRef<f64> out_hi, Allocator* alloc) {
    const usize n = x.size();
    if (out_mask.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!sample_pts.empty() && sample_pts.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool want_c = !out_center.empty();
    const bool want_l = !out_lo.empty();
    const bool want_h = !out_hi.empty();
    if ((want_c && out_center.size() < n) || (want_l && out_lo.size() < n) ||
        (want_h && out_hi.size() < n)) {
        return Error{ErrorCode::InvalidArgument};
    }

    const f64 nan_v = Limits<f64>::quiet_nan();
    for (usize i = usize{0}; i < n; ++i) {
        out_mask[i] = u8{0};
        if (want_c) out_center[i] = nan_v;
        if (want_l) out_lo[i] = nan_v;
        if (want_h) out_hi[i] = nan_v;
    }
    if (n == usize{0}) {
        return Error::ok();
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> win(salloc);
    Array<f64> dev(salloc);
    Array<f64> sorted(salloc);
    const bool use_sp = !sample_pts.empty();

    for (usize i = usize{0}; i < n; ++i) {
        win.clear();
        if (use_sp) {
            const f64 lo_s = sample_pts[i] - hb_span;
            const f64 hi_s = sample_pts[i] + hf_span;
            for (usize j = usize{0}; j < n; ++j) {
                const bool in_w = two_elem_win ? (sample_pts[j] >= lo_s && sample_pts[j] <= hi_s)
                                               : (sample_pts[j] >= lo_s && sample_pts[j] < hi_s);
                if (in_w && !keel::is_nan(x[j])) {
                    win.push_back(x[j]);
                }
            }
        } else {
            i64 lo = keel::as<i64>(i) - hb;
            if (lo < i64{0}) lo = i64{0};
            i64 hi = keel::as<i64>(i) + hf;
            const i64 max_idx = keel::as<i64>(n) - i64{1};
            if (hi > max_idx) hi = max_idx;
            for (i64 j = lo; j <= hi; ++j) {
                const f64 v = x[keel::as<usize>(j)];
                if (!keel::is_nan(v)) {
                    win.push_back(v);
                }
            }
        }
        if (win.empty()) {
            continue;
        }
        f64 center = 0.0;
        f64 scale = 0.0;
        if (is_median) {
            sorted.assign(win.as_ref());
            keel::sort(sorted.begin(), sorted.end());
            center = sorted_median(sorted.as_ref());
            dev.clear();
            for (usize k = usize{0}; k < win.size(); ++k) {
                dev.push_back(keel::abs(win[k] - center));
            }
            keel::sort(dev.begin(), dev.end());
            scale = kMadNormalScale * sorted_median(dev.as_ref());
        } else {
            f64 s = 0.0;
            for (usize k = usize{0}; k < win.size(); ++k) {
                s += win[k];
            }
            center = s / keel::as<f64>(win.size());
            f64 ss = 0.0;
            for (usize k = usize{0}; k < win.size(); ++k) {
                const f64 d = win[k] - center;
                ss += d * d;
            }
            scale = (win.size() >= usize{2})
                        ? keel::sqrt(ss / keel::as<f64>(win.size() - usize{1}))
                        : 0.0;
        }
        const f64 lo_b = center - threshold_factor * scale;
        const f64 hi_b = center + threshold_factor * scale;
        if (want_c) out_center[i] = center;
        if (want_l) out_lo[i] = lo_b;
        if (want_h) out_hi[i] = hi_b;
        if (!keel::is_nan(x[i]) && (x[i] > hi_b || x[i] < lo_b)) {
            out_mask[i] = u8{1};
        }
    }
    return Error::ok();
}

Error detrend_1d(ArrayRef<f64> src, ArrayRef<f64> sample_pts_zeroed, i32 degree,
                 ArrayRef<f64> knots_sorted, bool has_explicit_bp, bool omit_nan, bool continuous,
                 MutArrayRef<f64> dst, Allocator* alloc) {
    const usize n = src.size();
    if (degree < i32{0} || dst.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!sample_pts_zeroed.empty() && sample_pts_zeroed.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == usize{0}) {
        return Error::ok();
    }

    const f64 nan_v = Limits<f64>::quiet_nan();
    for (usize j = usize{0}; j < n; ++j) {
        dst[j] = nan_v;
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    auto s_at = [&](usize j) noexcept -> f64 {
        return sample_pts_zeroed.empty() ? keel::as<f64>(j) : sample_pts_zeroed[j];
    };
    const f64 s_last = s_at(n - usize{1});

    Array<f64> knots(salloc);
    knots.reserve(knots_sorted.size() + usize{1});
    for (usize k = usize{0}; k < knots_sorted.size(); ++k) {
        const f64 kv = knots_sorted[k];
        if (n <= usize{1} || (kv >= 0.0 && kv < s_last)) {
            knots.push_back(kv);
        }
    }
    knots.push_back(0.0);
    if (n > usize{1}) {
        Array<f64> keep(salloc);
        for (usize k = usize{0}; k < knots.size(); ++k) {
            if (knots[k] >= 0.0 && knots[k] < s_last) {
                keep.push_back(knots[k]);
            }
        }
        knots = keel::move(keep);
    }
    keel::sort(knots.begin(), knots.end());
    knots.resize(keel::as<usize>(keel::unique(knots.begin(), knots.end()) - knots.begin()));

    bool any_nan = false;
    for (usize j = usize{0}; j < n; ++j) {
        if (keel::is_nan(src[j])) {
            any_nan = true;
            break;
        }
    }
    if (any_nan && !omit_nan) {
        return Error::ok();
    }

    Array<usize> orig(salloc);
    Array<f64> xs(salloc);
    Array<f64> ys(salloc);
    orig.reserve(n);
    xs.reserve(n);
    ys.reserve(n);
    for (usize j = usize{0}; j < n; ++j) {
        if (omit_nan && keel::is_nan(src[j])) continue;
        xs.push_back(s_at(j));
        ys.push_back(src[j]);
        orig.push_back(j);
    }
    const usize m = xs.size();
    if (m == usize{0}) {
        return Error::ok();
    }

    const bool plain_poly = (knots.size() <= usize{1}) && !has_explicit_bp;
    if (plain_poly || (knots.size() <= usize{1} && continuous)) {
        if (degree == i32{0}) {
            f64 s = 0.0;
            for (usize j = usize{0}; j < m; ++j) s += ys[j];
            const f64 mean_v = s / keel::as<f64>(m);
            for (usize j = usize{0}; j < m; ++j) dst[orig[j]] = ys[j] - mean_v;
            return Error::ok();
        }
        const f64 scale = (xs.back() != 0.0) ? xs.back() : 1.0;
        const usize nb = keel::as<usize>(degree) + usize{1};
        Array<f64> v_mat(m * nb, 0.0, salloc);
        for (usize j = usize{0}; j < m; ++j) {
            const f64 a = xs[j] / scale;
            for (i32 pw = degree; pw >= i32{1}; --pw) {
                v_mat[keel::as<usize>(degree - pw) * m + j] = keel::pow(a, keel::as<f64>(pw));
            }
            v_mat[keel::as<usize>(degree) * m + j] = 1.0;
        }
        Array<f64> fitted(m, salloc);
        detrend_design_fit(v_mat.data(), m, nb, ys.data(), fitted.data(), salloc);
        for (usize j = usize{0}; j < m; ++j) dst[orig[j]] = fitted[j];
        return Error::ok();
    }

    if (!continuous) {
        for (usize j = usize{0}; j < m; ++j) dst[orig[j]] = ys[j];
        Array<usize> seg(salloc);
        for (usize k = usize{0}; k < knots.size(); ++k) {
            const f64 lo = knots[k];
            const f64 hi = (k + usize{1} < knots.size()) ? knots[k + usize{1}] : (s_last + 1.0);
            seg.clear();
            for (usize j = usize{0}; j < m; ++j) {
                if (xs[j] >= lo && xs[j] < hi) seg.push_back(j);
            }
            if (seg.empty()) continue;
            if (degree == i32{0} || seg.size() == usize{1}) {
                f64 s = 0.0;
                for (usize q = usize{0}; q < seg.size(); ++q) s += ys[seg[q]];
                const f64 mean_v = s / keel::as<f64>(seg.size());
                for (usize q = usize{0}; q < seg.size(); ++q) {
                    dst[orig[seg[q]]] = ys[seg[q]] - mean_v;
                }
                continue;
            }
            f64 ms = 0.0;
            for (usize q = usize{0}; q < seg.size(); ++q) ms += xs[seg[q]];
            ms /= keel::as<f64>(seg.size());
            f64 ss = 0.0;
            for (usize q = usize{0}; q < seg.size(); ++q) {
                const f64 d = xs[seg[q]] - ms;
                ss += d * d;
            }
            const f64 sd = keel::sqrt(ss / keel::as<f64>(seg.size() - usize{1}));
            const usize nb = keel::as<usize>(degree) + usize{1};
            Array<f64> v_mat(seg.size() * nb, 0.0, salloc);
            Array<f64> y_seg(seg.size(), salloc);
            for (usize q = usize{0}; q < seg.size(); ++q) {
                const f64 a = (sd > 0.0) ? ((xs[seg[q]] - ms) / sd) : 0.0;
                for (i32 pw = degree; pw >= i32{1}; --pw) {
                    v_mat[keel::as<usize>(degree - pw) * seg.size() + q] =
                        keel::pow(a, keel::as<f64>(pw));
                }
                v_mat[keel::as<usize>(degree) * seg.size() + q] = 1.0;
                y_seg[q] = ys[seg[q]];
            }
            Array<f64> fitted(seg.size(), salloc);
            detrend_design_fit(v_mat.data(), seg.size(), nb, y_seg.data(), fitted.data(), salloc);
            for (usize q = usize{0}; q < seg.size(); ++q) {
                dst[orig[seg[q]]] = fitted[q];
            }
        }
        return Error::ok();
    }

    // Continuous piecewise design
    if (degree == i32{0}) {
        const usize b_idx = usize{0};
        usize e_idx = m - usize{1};
        if (knots.size() >= usize{2}) {
            f64 best_e = 1e300;
            for (usize j = usize{0}; j < m; ++j) {
                const f64 diff = keel::abs(xs[j] - knots[1]);
                if (diff < best_e) {
                    best_e = diff;
                    e_idx = j;
                }
            }
        }
        f64 s = 0.0;
        usize cnt = usize{0};
        for (usize j = b_idx; j <= e_idx && j < m; ++j) {
            s += ys[j];
            ++cnt;
        }
        const f64 mean_v = (cnt > usize{0}) ? (s / keel::as<f64>(cnt)) : 0.0;
        for (usize j = usize{0}; j < m; ++j) dst[orig[j]] = ys[j] - mean_v;
        return Error::ok();
    }

    const f64 scale_s = (xs.back() != 0.0) ? xs.back() : 1.0;
    const usize n_ramp = knots.size();
    const usize deg_u = keel::as<usize>(degree);
    const usize nb = n_ramp * deg_u + usize{1};
    Array<f64> w_mat(m * nb, 0.0, salloc);
    for (usize rr = usize{0}; rr < n_ramp; ++rr) {
        const f64 bk = knots[rr] / scale_s;
        for (i32 pw = degree; pw >= i32{1}; --pw) {
            f64* col = w_mat.data() + (rr * deg_u + keel::as<usize>(degree - pw)) * m;
            for (usize j = usize{0}; j < m; ++j) {
                const f64 bb = xs[j] / scale_s - bk;
                col[j] = (bb > 0.0) ? keel::pow(bb, keel::as<f64>(pw)) : 0.0;
            }
        }
    }
    for (usize j = usize{0}; j < m; ++j) {
        w_mat[(nb - usize{1}) * m + j] = 1.0;
    }
    Array<f64> fitted(m, salloc);
    detrend_design_fit(w_mat.data(), m, nb, ys.data(), fitted.data(), salloc);
    for (usize j = usize{0}; j < m; ++j) {
        dst[orig[j]] = fitted[j];
    }
    return Error::ok();
}

Error fill_missing_1d(MutArrayRef<f64> x, FillMissingMethod method, f64 const_val,
                      ArrayRef<f64> sample_pts, Allocator* alloc) {
    const usize len = x.size();
    if (!sample_pts.empty() && sample_pts.size() != len) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (len == usize{0}) return Error::ok();

    auto is_missing = [&](usize i) { return keel::is_nan(x[i]); };
    auto s_at = [&](usize i) {
        return !sample_pts.empty() ? sample_pts[i] : keel::as<f64>(i + usize{1});
    };

    switch (method) {
        case FillMissingMethod::Constant: {
            for (usize i = usize{0}; i < len; ++i) {
                if (is_missing(i)) x[i] = const_val;
            }
            return Error::ok();
        }
        case FillMissingMethod::Previous: {
            f64 last_good = keel::Limits<f64>::quiet_nan();
            bool have = false;
            for (usize i = usize{0}; i < len; ++i) {
                if (!is_missing(i)) {
                    last_good = x[i];
                    have = true;
                } else if (have) {
                    x[i] = last_good;
                }
            }
            return Error::ok();
        }
        case FillMissingMethod::Next: {
            f64 next_good = keel::Limits<f64>::quiet_nan();
            bool have = false;
            for (usize ii = len; ii-- > usize{0};) {
                if (!is_missing(ii)) {
                    next_good = x[ii];
                    have = true;
                } else if (have) {
                    x[ii] = next_good;
                }
            }
            return Error::ok();
        }
        case FillMissingMethod::Nearest: {
            keel::ArenaTemp scratch = keel::get_scratch(alloc);
            Array<usize> good_idx(scratch.allocator());
            good_idx.reserve(len);
            for (usize i = usize{0}; i < len; ++i) {
                if (!is_missing(i)) good_idx.push_back(i);
            }
            if (good_idx.empty()) return Error::ok();
            usize k = usize{0};
            for (usize i = usize{0}; i < len; ++i) {
                if (!is_missing(i)) continue;
                while (k < good_idx.size() && good_idx[k] <= i) ++k;
                const bool has_next = (k < good_idx.size());
                const bool has_prev = (k > usize{0});
                if (!has_prev) {
                    x[i] = x[good_idx[k]];
                    continue;
                }
                if (!has_next) {
                    x[i] = x[good_idx[k - usize{1}]];
                    continue;
                }
                const usize pi = good_idx[k - usize{1}];
                const usize ni = good_idx[k];
                x[i] = ((s_at(i) - s_at(pi)) < (s_at(ni) - s_at(i))) ? x[pi] : x[ni];
            }
            return Error::ok();
        }
        case FillMissingMethod::Linear: {
            keel::ArenaTemp scratch = keel::get_scratch(alloc);
            Array<usize> good_idx(scratch.allocator());
            good_idx.reserve(len);
            for (usize i = usize{0}; i < len; ++i) {
                if (!is_missing(i)) good_idx.push_back(i);
            }
            const usize g = good_idx.size();
            if (g == usize{0}) return Error::ok();
            for (usize k = usize{0}; k + usize{1} < g; ++k) {
                const usize a = good_idx[k];
                const usize b = good_idx[k + usize{1}];
                if (b == a + usize{1}) continue;
                const f64 va = x[a];
                const f64 vb = x[b];
                const f64 slope = (vb - va) / (s_at(b) - s_at(a));
                for (usize j = a + usize{1}; j < b; ++j) {
                    x[j] = va + slope * (s_at(j) - s_at(a));
                }
            }
            if (g < usize{2}) return Error::ok();
            if (good_idx.front() > usize{0}) {
                const usize a = good_idx[0];
                const usize b = good_idx[1];
                const f64 va = x[a];
                const f64 slope = (x[b] - va) / (s_at(b) - s_at(a));
                for (usize i = usize{0}; i < a; ++i) {
                    x[i] = va - slope * (s_at(a) - s_at(i));
                }
            }
            if (good_idx.back() + usize{1} < len) {
                const usize a = good_idx[g - usize{2}];
                const usize b = good_idx[g - usize{1}];
                const f64 vb = x[b];
                const f64 slope = (vb - x[a]) / (s_at(b) - s_at(a));
                for (usize i = b + usize{1}; i < len; ++i) {
                    x[i] = vb + slope * (s_at(i) - s_at(b));
                }
            }
            return Error::ok();
        }
        default:
            return Error{ErrorCode::InvalidArgument};
    }
}

} // namespace stem::stats
