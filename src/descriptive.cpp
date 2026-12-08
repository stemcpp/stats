#include "stem/stats.h"

#include "keel/arena.h"
#include "keel/math.h"

using namespace keel;

namespace stem::stats {

namespace {

void sort_f64(f64* data, usize n) noexcept {
    if (n < 2) return;
    auto sift_down = [data](usize start, usize end) {
        usize root = start;
        while (2 * root + 1 < end) {
            usize child = 2 * root + 1;
            if (child + 1 < end && data[child] < data[child + 1]) ++child;
            if (data[root] < data[child]) {
                swap(data[root], data[child]);
                root = child;
            } else {
                break;
            }
        }
    };
    for (usize i = n / 2; i > 0; --i) sift_down(i - 1, n);
    for (usize end = n - 1; end > 0; --end) {
        swap(data[0], data[end]);
        sift_down(0, end);
    }
}

} // namespace

f64 mean(ArrayRef<f64> x) noexcept {
    const usize n = x.size();
    if (n == 0) return keel::kNaN;
    f64 sum = 0.0;
    for (usize i = 0; i < n; ++i) sum += x[i];
    return sum / as<f64>(n);
}

f64 var(ArrayRef<f64> x, bool population) noexcept {
    const usize n = x.size();
    if (n == 0) return keel::kNaN;
    if (n == 1) {
        if (!is_finite(x[0])) return keel::kNaN;
        return population ? 0.0 : keel::kNaN;
    }
    const f64 m = mean(x);
    if (!is_finite(m)) return keel::kNaN;
    f64 ss = 0.0;
    f64 corr = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = x[i] - m;
        ss += d * d;
        corr += d;
    }
    const f64 denom = population ? as<f64>(n) : as<f64>(n - 1);
    const f64 v = (ss - (corr * corr) / as<f64>(n)) / denom;
    return is_nan(v) ? keel::kNaN : max(0.0, v);
}

f64 stddev(ArrayRef<f64> x, bool population) noexcept {
    return keel::sqrt(var(x, population));
}

f64 skewness(ArrayRef<f64> x, bool bias_corrected) noexcept {
    const usize n = x.size();
    if (n == 0) return keel::kNaN;
    const f64 m = mean(x);
    if (!is_finite(m)) return keel::kNaN;
    f64 scale = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 ad = keel::abs(x[i] - m);
        if (is_nan(ad)) return keel::kNaN;
        if (ad > scale) scale = ad;
    }
    if (!(scale > 0.0)) return keel::kNaN;
    const f64 inv_s = 1.0 / scale;
    f64 m2 = 0.0;
    f64 m3 = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = (x[i] - m) * inv_s;
        const f64 d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
    }
    const f64 nf = as<f64>(n);
    m2 /= nf;
    m3 /= nf;
    if (!(m2 > 0.0)) return keel::kNaN;
    const f64 g1 = m3 / (m2 * keel::sqrt(m2));
    if (!bias_corrected) return g1;
    if (n < 3) return keel::kNaN;
    return g1 * keel::sqrt(nf * (nf - 1.0)) / (nf - 2.0);
}

f64 kurtosis(ArrayRef<f64> x, bool bias_corrected) noexcept {
    const usize n = x.size();
    if (n == 0) return keel::kNaN;
    const f64 m = mean(x);
    if (!is_finite(m)) return keel::kNaN;
    f64 scale = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 ad = keel::abs(x[i] - m);
        if (is_nan(ad)) return keel::kNaN;
        if (ad > scale) scale = ad;
    }
    if (!(scale > 0.0)) return keel::kNaN;
    const f64 inv_s = 1.0 / scale;
    f64 m2 = 0.0;
    f64 m4 = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = (x[i] - m) * inv_s;
        const f64 d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    const f64 nf = as<f64>(n);
    m2 /= nf;
    m4 /= nf;
    if (!(m2 > 0.0)) return keel::kNaN;
    const f64 k = m4 / (m2 * m2);
    if (!bias_corrected) return k;
    if (n < 4) return keel::kNaN;
    return ((nf - 1.0) / ((nf - 2.0) * (nf - 3.0))) * ((nf + 1.0) * k - 3.0 * (nf - 1.0)) + 3.0;
}

Result<f64> cov(ArrayRef<f64> x, ArrayRef<f64> y, bool population) noexcept {
    const usize n = x.size();
    if (n == 0 || y.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 1) {
        if (!is_finite(x[0]) || !is_finite(y[0])) return Error{ErrorCode::InvalidArgument};
        if (!population) return Error{ErrorCode::InvalidArgument};
        return 0.0;
    }
    const f64 mx = mean(x);
    const f64 my = mean(y);
    if (!is_finite(mx) || !is_finite(my)) return Error{ErrorCode::InvalidArgument};
    f64 s = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!is_finite(x[i]) || !is_finite(y[i])) return Error{ErrorCode::InvalidArgument};
        s += (x[i] - mx) * (y[i] - my);
    }
    return s / as<f64>(population ? n : (n - 1));
}

Result<f64> corrcoef(ArrayRef<f64> x, ArrayRef<f64> y) noexcept {
    const usize n = x.size();
    if (n < 2 || y.size() != n) return Error{ErrorCode::InvalidArgument};
    const f64 mx = mean(x);
    const f64 my = mean(y);
    if (!is_finite(mx) || !is_finite(my)) return Error{ErrorCode::InvalidArgument};
    f64 sx = 0.0;
    f64 sy = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!is_finite(x[i]) || !is_finite(y[i])) return Error{ErrorCode::InvalidArgument};
        const f64 adx = keel::abs(x[i] - mx);
        const f64 ady = keel::abs(y[i] - my);
        if (adx > sx) sx = adx;
        if (ady > sy) sy = ady;
    }
    if (!(sx > 0.0) || !(sy > 0.0)) return Error{ErrorCode::Singular};
    const f64 inv_x = 1.0 / sx;
    const f64 inv_y = 1.0 / sy;
    f64 sxx = 0.0;
    f64 syy = 0.0;
    f64 sxy = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 dx = (x[i] - mx) * inv_x;
        const f64 dy = (y[i] - my) * inv_y;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    const f64 denom = keel::sqrt(sxx) * keel::sqrt(syy);
    if (!(denom > 0.0)) return Error{ErrorCode::Singular};
    return clamp(sxy / denom, -1.0, 1.0);
}

Result<f64> quantile(ArrayRef<f64> x, f64 p, Allocator* alloc) {
    const usize n = x.size();
    if (n == 0 || is_nan(p) || p < 0.0 || p > 1.0) return Error{ErrorCode::InvalidArgument};
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> sorted(scratch.allocator());
    sorted.resize(n);
    for (usize i = 0; i < n; ++i) {
        if (is_nan(x[i])) return Error{ErrorCode::InvalidArgument};
        sorted[i] = x[i];
    }
    sort_f64(sorted.data(), n);
    if (n == 1) return sorted[0];

    const f64 pos = p * as<f64>(n) - 0.5;
    if (pos <= 0.0) return sorted[0];
    if (pos >= as<f64>(n - 1)) return sorted[n - 1];
    const usize lo = as<usize>(keel::floor(pos));
    const f64 frac = pos - as<f64>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[lo + 1] * frac;
}

Result<f64> median(ArrayRef<f64> x, Allocator* alloc) {
    return quantile(x, 0.5, alloc);
}

Result<f64> iqr(ArrayRef<f64> x, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const f64 q75, quantile(x, 0.75, alloc));
    KEEL_TRY_ASSIGN(const f64 q25, quantile(x, 0.25, alloc));
    return q75 - q25;
}

Error zscore(ArrayRef<f64> x, bool population, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    if (out.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    const f64 m = mean(x);
    const f64 s = stddev(x, population);
    const f64 denom = (s == 0.0) ? 1.0 : s;
    for (usize i = 0; i < n; ++i) {
        out[i] = (x[i] - m) / denom;
    }
    return Error::ok();
}

f64 geomean_1d(ArrayRef<f64> x, bool omit_nan) noexcept {
    f64 sum = 0.0;
    usize k = 0;
    for (usize i = 0; i < x.size(); ++i) {
        if (omit_nan && is_nan(x[i])) continue;
        if (x[i] < 0.0) return keel::kNaN;
        if (x[i] == 0.0) return 0.0;
        if (is_nan(x[i])) return keel::kNaN;
        sum += keel::log(x[i]);
        ++k;
    }
    if (k == 0) return keel::kNaN;
    return keel::exp(sum / as<f64>(k));
}

f64 harmmean_1d(ArrayRef<f64> x, bool omit_nan) noexcept {
    f64 sum = 0.0;
    usize k = 0;
    for (usize i = 0; i < x.size(); ++i) {
        if (omit_nan && is_nan(x[i])) continue;
        if (is_nan(x[i]) || x[i] <= 0.0) return keel::kNaN;
        sum += 1.0 / x[i];
        ++k;
    }
    if (k == 0) return keel::kNaN;
    return as<f64>(k) / sum;
}

f64 central_moment_1d(ArrayRef<f64> x, i32 order) noexcept {
    const usize n = x.size();
    if (n == 0 || order < 0) return keel::kNaN;
    if (order == 0) return 1.0;
    if (order == 1) return 0.0;
    const f64 m = mean(x);
    f64 sum = 0.0;
    for (usize i = 0; i < n; ++i) {
        sum += keel::pow(x[i] - m, as<f64>(order));
    }
    return sum / as<f64>(n);
}

f64 trimmean_1d(ArrayRef<f64> x, f64 pct, bool use_floor, Allocator* alloc) {
    const usize n = x.size();
    if (n == 0 || !(pct >= 0.0 && pct < 100.0)) return keel::kNaN;
    const f64 kf = as<f64>(n) * pct / 200.0;
    const usize k =
        use_floor ? as<usize>(keel::floor(kf)) : as<usize>(max(0.0, keel::ceil(kf - 0.5)));
    if (2 * k >= n) return keel::kNaN;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> buf(x, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        if (is_nan(buf[i])) return keel::kNaN;
    }
    sort_f64(buf.data(), n);
    f64 sum = 0.0;
    for (usize i = k; i < n - k; ++i) sum += buf[i];
    return sum / as<f64>(n - 2 * k);
}

f64 mad_1d(ArrayRef<f64> x, bool median_based, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> clean(scratch.allocator());
    clean.reserve(x.size());
    for (usize i = 0; i < x.size(); ++i) {
        if (!is_nan(x[i])) clean.push_back(x[i]);
    }
    const usize k = clean.size();
    if (k == 0) return keel::kNaN;
    if (!median_based) {
        f64 m = 0.0;
        for (usize i = 0; i < k; ++i) m += clean[i];
        m /= as<f64>(k);
        f64 s = 0.0;
        for (usize i = 0; i < k; ++i) s += keel::abs(clean[i] - m);
        return s / as<f64>(k);
    }
    const auto med_res = quantile(clean.as_ref(), 0.5, scratch.allocator());
    if (med_res.is_err()) return keel::kNaN;
    const f64 med = *med_res;
    Array<f64> dev(k, 0.0, scratch.allocator());
    for (usize i = 0; i < k; ++i) dev[i] = keel::abs(clean[i] - med);
    return quantile(dev.as_ref(), 0.5, scratch.allocator()).value_or(keel::kNaN);
}

DataStatsSummary datastats_1d(ArrayRef<f64> x, Allocator* alloc) {
    DataStatsSummary out{};
    const usize n = x.size();
    out.count = n;
    if (n == 0) {
        out.max_val = keel::kNaN;
        out.min_val = keel::kNaN;
        out.mean_val = keel::kNaN;
        out.median_val = keel::kNaN;
        out.range_val = keel::kNaN;
        out.std_val = keel::kNaN;
        return out;
    }
    f64 mn = x[0];
    f64 mx = x[0];
    f64 sum = 0.0;
    bool any_nan = false;
    for (usize i = 0; i < n; ++i) {
        const f64 vi = x[i];
        if (is_nan(vi)) any_nan = true;
        if (vi < mn) mn = vi;
        if (vi > mx) mx = vi;
        sum += vi;
    }
    const f64 m = sum / as<f64>(n);
    ArenaTemp scratch = get_scratch(alloc);
    f64 med = keel::kNaN;
    if (!any_nan) {
        Array<f64> sorted(x, scratch.allocator());
        sort_f64(sorted.data(), n);
        med = (n % 2 == 1) ? sorted[n / 2] : (0.5 * (sorted[n / 2 - 1] + sorted[n / 2]));
    }
    f64 sd = 0.0;
    if (n > 1) {
        f64 sq = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 d = x[i] - m;
            sq += d * d;
        }
        sd = keel::sqrt(sq / as<f64>(n - 1));
    }
    out.max_val = mx;
    out.min_val = mn;
    out.mean_val = m;
    out.median_val = med;
    out.range_val = mx - mn;
    out.std_val = sd;
    return out;
}

} // namespace stem::stats
