#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/math.h"

using namespace keel;

namespace stem::stats {

namespace {

[[nodiscard]] inline f64 qnan() noexcept {
    return Limits<f64>::quiet_nan();
}

[[nodiscard]] f64 win_median_inplace(f64* w, usize n) noexcept {
    if (n == 0) {
        return qnan();
    }
    for (usize i = 0; i < n; ++i) {
        if (is_nan(w[i])) {
            return qnan();
        }
    }
    if (n == 1) {
        return w[0];
    }
    const usize mid = n / 2;
    nth_element(w, w + mid, w + n);
    if ((n & usize{1}) != usize{0}) {
        return w[mid];
    }
    const f64 upper = w[mid];
    f64 lower = w[0];
    for (usize i = 1; i < mid; ++i) {
        if (w[i] > lower) {
            lower = w[i];
        }
    }
    return 0.5 * (upper + lower);
}

[[nodiscard]] f64 win_var(const f64* w, usize n, i32 norm_flag) noexcept {
    if (n == 0) {
        return qnan();
    }
    if (n == 1) {
        return is_nan(w[0]) ? qnan() : 0.0;
    }
    f64 sum = 0.0;
    for (usize i = 0; i < n; ++i) {
        sum += w[i];
    }
    const f64 mean_val = sum / as<f64>(n);
    if (is_nan(mean_val)) {
        return qnan();
    }
    f64 sq = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = w[i] - mean_val;
        sq += d * d;
    }
    const f64 denom = (norm_flag == 1) ? as<f64>(n) : as<f64>(n - 1);
    return sq / denom;
}

[[nodiscard]] f64 reduce_window(f64* w, usize n, MovingOp op, i32 norm_flag) noexcept {
    if (n == 0) {
        return qnan();
    }
    switch (op) {
    case MovingOp::Mean: {
        f64 s = 0.0;
        for (usize i = 0; i < n; ++i) {
            s += w[i];
        }
        return s / as<f64>(n);
    }
    case MovingOp::Sum: {
        f64 s = 0.0;
        for (usize i = 0; i < n; ++i) {
            s += w[i];
        }
        return s;
    }
    case MovingOp::Min: {
        f64 m = w[0];
        if (is_nan(m)) {
            return qnan();
        }
        for (usize i = 1; i < n; ++i) {
            if (is_nan(w[i])) {
                return qnan();
            }
            if (w[i] < m) {
                m = w[i];
            }
        }
        return m;
    }
    case MovingOp::Max: {
        f64 m = w[0];
        if (is_nan(m)) {
            return qnan();
        }
        for (usize i = 1; i < n; ++i) {
            if (is_nan(w[i])) {
                return qnan();
            }
            if (w[i] > m) {
                m = w[i];
            }
        }
        return m;
    }
    case MovingOp::Prod: {
        f64 p = 1.0;
        for (usize i = 0; i < n; ++i) {
            p *= w[i];
        }
        return p;
    }
    case MovingOp::Median:
        return win_median_inplace(w, n);
    case MovingOp::Var:
        return win_var(w, n, norm_flag);
    case MovingOp::Std:
        return keel::sqrt(win_var(w, n, norm_flag));
    case MovingOp::Mad: {
        const f64 med = win_median_inplace(w, n);
        if (is_nan(med)) {
            return qnan();
        }
        for (usize i = 0; i < n; ++i) {
            w[i] = keel::abs(w[i] - med);
        }
        return win_median_inplace(w, n);
    }
    }
    return qnan();
}

void run_sample_points(ArrayRef<f64> src, MovingOp op, MovingEndpoint ep, f64 ep_fill,
                       bool omit_nan, i32 norm_flag, MutArrayRef<f64> dst,
                       ArrayRef<f64> sample_pts, f64 sp_kb, f64 sp_kf,
                       Allocator* salloc) {
    const usize n = src.size();
    const f64 span = (n > 1) ? keel::abs(sample_pts[n - 1] - sample_pts[0]) : 1.0;
    const f64 tol = 1e-12 * max(1.0, span);
    Array<f64> buf(n + 2, salloc);
    usize out_i = 0;
    usize j_start = 0;
    for (usize i = 0; i < n; ++i) {
        const bool left_out = !(sample_pts[i] - sp_kb >= sample_pts[0] - tol);
        const bool right_out = !(sample_pts[i] + sp_kf <= sample_pts[n - 1] + tol);
        if (ep == MovingEndpoint::Discard && (left_out || right_out)) {
            continue;
        }
        const f64 t_lo = sample_pts[i] - sp_kb - tol;
        const f64 t_hi = sample_pts[i] + sp_kf + tol;
        while (j_start < n && sample_pts[j_start] < t_lo) {
            ++j_start;
        }
        usize buf_n = 0;
        if (left_out) {
            if (ep == MovingEndpoint::Fill && !omit_nan) {
                buf[buf_n++] = qnan();
            } else if (ep == MovingEndpoint::Scalar && !(omit_nan && is_nan(ep_fill))) {
                buf[buf_n++] = ep_fill;
            }
        }
        for (usize j = j_start; j < n; ++j) {
            if (sample_pts[j] > t_hi) {
                break;
            }
            const f64 v = src[j];
            if (omit_nan && is_nan(v)) {
                continue;
            }
            buf[buf_n++] = v;
        }
        if (right_out) {
            if (ep == MovingEndpoint::Fill && !omit_nan) {
                buf[buf_n++] = qnan();
            } else if (ep == MovingEndpoint::Scalar && !(omit_nan && is_nan(ep_fill))) {
                buf[buf_n++] = ep_fill;
            }
        }
        dst[out_i++] = reduce_window(buf.data(), buf_n, op, norm_flag);
    }
}

void run_discard(ArrayRef<f64> src, MovingOp op, i64 kb, i64 kf, bool omit_nan,
                 i32 norm_flag, MutArrayRef<f64> dst, Allocator* salloc) {
    const i64 n_i64 = as<i64>(src.size());
    const i64 full_len = kb + kf + 1;
    if (n_i64 < full_len) {
        return;
    }
    Array<f64> buf(as<usize>(full_len), salloc);
    usize out_i = 0;
    for (i64 i = kb; i + kf < n_i64; ++i) {
        usize buf_n = 0;
        if (omit_nan) {
            for (i64 j = -kb; j <= kf; ++j) {
                const f64 v = src[as<usize>(i + j)];
                if (!is_nan(v)) {
                    buf[buf_n++] = v;
                }
            }
        } else {
            for (i64 j = -kb; j <= kf; ++j) {
                buf[as<usize>(j + kb)] = src[as<usize>(i + j)];
            }
            buf_n = as<usize>(full_len);
        }
        dst[out_i++] = reduce_window(buf.data(), buf_n, op, norm_flag);
    }
}

void run_shrink_like(ArrayRef<f64> src, MovingOp op, i64 kb, i64 kf, bool omit_nan,
                     i32 norm_flag, MutArrayRef<f64> dst, Allocator* salloc) {
    const usize n = src.size();
    const i64 n_i64 = as<i64>(n);
    Array<f64> buf(n, salloc);
    for (i64 i = 0; i < n_i64; ++i) {
        const i64 lo = (i > kb) ? (i - kb) : 0;
        const i64 hi = (kf < (n_i64 - 1 - i)) ? (i + kf) : (n_i64 - 1);
        usize buf_n = 0;
        for (i64 pos = lo; pos <= hi; ++pos) {
            const f64 v = src[as<usize>(pos)];
            if (omit_nan && is_nan(v)) {
                continue;
            }
            buf[buf_n++] = v;
        }
        dst[as<usize>(i)] = reduce_window(buf.data(), buf_n, op, norm_flag);
    }
}

} // namespace

usize moving_output_len(usize n, i64 kb, i64 kf, MovingEndpoint ep,
                        ArrayRef<f64> sample_pts, f64 sp_kb, f64 sp_kf) noexcept {
    if (ep != MovingEndpoint::Discard) {
        return n;
    }
    if (!sample_pts.empty()) {
        if (n == 0 || sample_pts.size() != n) {
            return 0;
        }
        const f64 span = (n > 1) ? keel::abs(sample_pts[n - 1] - sample_pts[0]) : 1.0;
        const f64 tol = 1e-12 * max(1.0, span);
        usize cnt = 0;
        for (usize i = 0; i < n; ++i) {
            if (sample_pts[i] - sp_kb >= sample_pts[0] - tol &&
                sample_pts[i] + sp_kf <= sample_pts[n - 1] + tol) {
                ++cnt;
            }
        }
        return cnt;
    }
    if (kb < 0 || kf < 0) {
        return 0;
    }
    if (kb > Limits<i64>::kMax - kf) {
        return 0;
    }
    const i64 delta = kb + kf;
    if (as<u64>(n) <= as<u64>(delta)) {
        return 0;
    }
    return n - as<usize>(delta);
}

Error moving_1d(ArrayRef<f64> src, MovingOp op, i64 kb, i64 kf,
                MovingEndpoint ep, f64 ep_fill, bool omit_nan,
                i32 norm_flag, MutArrayRef<f64> dst,
                ArrayRef<f64> sample_pts, f64 sp_kb, f64 sp_kf,
                Allocator* alloc) {
    if (!sample_pts.empty() && sample_pts.size() != src.size()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (sample_pts.empty() && (kb < 0 || kf < 0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!sample_pts.empty() && (sp_kb < 0.0 || sp_kf < 0.0 || !is_finite(sp_kb) || !is_finite(sp_kf))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if ((op == MovingOp::Var || op == MovingOp::Std) && norm_flag != 0 && norm_flag != 1) {
        return Error{ErrorCode::InvalidArgument};
    }

    const usize out_n = moving_output_len(src.size(), kb, kf, ep, sample_pts, sp_kb, sp_kf);
    if (dst.size() < out_n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (out_n == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    if (!sample_pts.empty()) {
        run_sample_points(src, op, ep, ep_fill, omit_nan, norm_flag, dst, sample_pts, sp_kb, sp_kf, salloc);
        return Error::ok();
    }

    if (ep == MovingEndpoint::Discard) {
        run_discard(src, op, kb, kf, omit_nan, norm_flag, dst, salloc);
        return Error::ok();
    }

    if (ep == MovingEndpoint::Shrink ||
        (ep == MovingEndpoint::Fill && omit_nan) ||
        (ep == MovingEndpoint::Scalar && omit_nan && is_nan(ep_fill))) {
        run_shrink_like(src, op, kb, kf, omit_nan, norm_flag, dst, salloc);
        return Error::ok();
    }

    if (kb > Limits<i64>::kMax - 1 - kf) {
        return Error{ErrorCode::InvalidArgument};
    }
    const i64 full_len = kb + kf + 1;
    const f64 pad_val = (ep == MovingEndpoint::Fill) ? qnan() : ep_fill;
    const usize n = src.size();
    const i64 n_i64 = as<i64>(n);
    Array<f64> buf(as<usize>(full_len), salloc);

    for (i64 i = 0; i < n_i64; ++i) {
        const i64 left_pad = (i < kb) ? (kb - i) : 0;
        const i64 lo = (i > kb) ? (i - kb) : 0;
        const i64 right_rem = (n_i64 - 1) - i;
        const i64 hi = (kf < right_rem) ? (i + kf) : (n_i64 - 1);
        const i64 right_pad = (kf > right_rem) ? (kf - right_rem) : 0;

        usize buf_n = 0;
        for (i64 p = 0; p < left_pad; ++p) {
            buf[buf_n++] = pad_val;
        }
        for (i64 pos = lo; pos <= hi; ++pos) {
            const f64 v = src[as<usize>(pos)];
            if (omit_nan && is_nan(v)) {
                continue;
            }
            buf[buf_n++] = v;
        }
        for (i64 p = 0; p < right_pad; ++p) {
            buf[buf_n++] = pad_val;
        }
        dst[as<usize>(i)] = reduce_window(buf.data(), buf_n, op, norm_flag);
    }
    return Error::ok();
}

bool is_strictly_increasing(ArrayRef<f64> x) noexcept {
    const usize n = x.size();
    for (usize i = 0; i + 1 < n; ++i) {
        if (!(x[i] < x[i + 1])) {
            return false;
        }
    }
    return true;
}

bool doubles_to_nonneg_usize(ArrayRef<f64> src, MutArrayRef<usize> dst) noexcept {
    const usize n = src.size();
    if (dst.size() < n) {
        return false;
    }
    for (usize i = 0; i < n; ++i) {
        const f64 v = src[i];
        if (!(v >= 0.0) || !is_finite(v)) {
            return false;
        }
        dst[i] = as<usize>(v);
    }
    return true;
}

void usize_to_doubles(ArrayRef<usize> src, MutArrayRef<f64> dst) noexcept {
    const usize n = min(src.size(), dst.size());
    for (usize i = 0; i < n; ++i) {
        dst[i] = as<f64>(src[i]);
    }
}

void ppmak_repack_coefs(ArrayRef<f64> raw_coefs, usize cr, usize cc, usize eff_d,
                        usize pieces, MutArrayRef<f64> out_cm) noexcept {
    if (cr == 0 || cc == 0 || pieces == 0) {
        return;
    }
    const usize total = cr * cc;
    if (raw_coefs.size() < total || out_cm.size() < total) {
        return;
    }
    if (cr != eff_d * pieces) {
        if ((cc % pieces) != 0) {
            return;
        }
        const usize eff_k = cc / pieces;
        const usize out_r = cr * pieces;
        for (usize m = 0; m < eff_k; ++m) {
            for (usize j = 0; j < pieces; ++j) {
                const usize src_col = m * pieces + j;
                for (usize r = 0; r < cr; ++r) {
                    out_cm[(r + j * cr) + m * out_r] = raw_coefs[r + src_col * cr];
                }
            }
        }
    } else {
        copy_n(raw_coefs.data(), total, out_cm.data());
    }
}

bool fncmb_breaks_equal(ArrayRef<f64> b1, ArrayRef<f64> b2, f64 tol) noexcept {
    if (b1.size() != b2.size() || !(tol >= 0.0)) {
        return false;
    }
    const usize n = b1.size();
    for (usize i = 0; i < n; ++i) {
        if (b1[i] == b2[i]) {
            continue;
        }
        if (!(keel::abs(b1[i] - b2[i]) <= tol)) {
            return false;
        }
    }
    return true;
}

void linear_combine_f64(ArrayRef<f64> a, f64 wa, ArrayRef<f64> b, f64 wb,
                        MutArrayRef<f64> dst) noexcept {
    if (b.empty()) {
        const usize n = min(a.size(), dst.size());
        for (usize i = 0; i < n; ++i) {
            dst[i] = wa * a[i];
        }
        return;
    }
    if (a.empty()) {
        const usize n = min(b.size(), dst.size());
        for (usize i = 0; i < n; ++i) {
            dst[i] = wb * b[i];
        }
        return;
    }
    const usize n = min(a.size(), min(b.size(), dst.size()));
    for (usize i = 0; i < n; ++i) {
        dst[i] = wa * a[i] + wb * b[i];
    }
}

void round_f64_inplace(MutArrayRef<f64> data) noexcept {
    const usize n = data.size();
    for (usize i = 0; i < n; ++i) {
        data[i] = keel::round(data[i]);
    }
}

} // namespace stem::stats
