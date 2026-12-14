// stemcpp/stats/src/adf_regress_desc.cpp
// Pure zero-STL implementations of:
//   adftest_1d, nlinfit_lm, nlparci_compute, nlpredci_delta,
//   fitlm_ols, predict_linear_batch, mle_nelder_mead,
//   complex_variance_1d, complex_median_1d, quantile_1d, mode_1d,
//   corr_weighted_matrix, autocorr_1d, crosscorr_1d, parcorr_1d,
//   moments_skewness_1d, moments_kurtosis_1d, normalize_1d,
//   rmse_1d, mape_1d, nan_cov_matrix,
//   kruskal_group_stats, dummyvar_from_indices, filter_nan_rows, kmeans_pp_init.

#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "keel/ref.h"

using namespace keel;

namespace stem::stats {

namespace {

[[nodiscard]] inline bool mul_overflows(usize a, usize b) noexcept {
    return a != 0u && b > Limits<usize>::kMax / a;
}

[[nodiscard]] inline bool is_complex_nan(c64 c) noexcept {
    return is_nan(c.real()) || is_nan(c.imag());
}

// Compute J' * J (p x p col-major) and inv(J' * J).
[[nodiscard]] bool inv_jtj(const f64* j_data, usize n, usize p, f64* out_inv, Allocator* sa) {
    Array<f64> m(p * p, 0.0, sa);
    if (n > 0u) {
        linalg::blas::gemm(linalg::MatrixTranspose::Trans, linalg::MatrixTranspose::NoTrans, p, p,
                           n, 1.0, j_data, n, j_data, n, 0.0, m.data(), p);
    }
    const Error err = linalg::inv(MatRef<f64>(m.as_ref(), p, p),
                                  MutMatRef<f64>(MutArrayRef<f64>(out_inv, p * p), p, p), sa);
    if (err.is_err()) {
        for (usize i = 0u; i < p * p; ++i) out_inv[i] = keel::kNaN;
        return false;
    }
    return true;
}

// One Levenberg-Marquardt step: (J' * J + lambda * diag(J' * J)) * dbeta = J' * r.
[[nodiscard]] Array<f64> lm_step(const f64* j_data, usize n, usize p, const f64* r_data, f64 lambda,
                                 Allocator* sa) {
    Array<f64> m(p * p, 0.0, sa);
    if (n > 0u) {
        linalg::blas::gemm(linalg::MatrixTranspose::Trans, linalg::MatrixTranspose::NoTrans, p, p,
                           n, 1.0, j_data, n, j_data, n, 0.0, m.data(), p);
    }
    for (usize i = 0u; i < p; ++i) {
        m[i + i * p] *= (1.0 + lambda);
    }
    Array<f64> g(p, 0.0, sa);
    if (n > 0u) {
        linalg::blas::gemv(linalg::MatrixTranspose::Trans, n, p, 1.0, j_data, n, r_data, 1, 0.0,
                           g.data(), 1);
    }
    Array<f64> step(p, 0.0, sa);
    if (!linalg::solve(MatRef<f64>(m.as_ref(), p, p), g.as_ref(), step.as_mut_ref(), sa).is_ok()) {
        for (usize i = 0u; i < p; ++i) step[i] = 0.0;
    }
    return step;
}

void numerical_jacobian(FunctionRef<void(ArrayRef<f64>, MutArrayRef<f64>)> eval_model,
                        ArrayRef<f64> beta, usize n, usize p, f64* j_out, Allocator* sa) {
    Array<f64> bplus(beta, sa);
    Array<f64> bminus(beta, sa);
    Array<f64> fp(n, 0.0, sa);
    Array<f64> fm(n, 0.0, sa);
    for (usize j = 0u; j < p; ++j) {
        const f64 scale = max(keel::abs(beta[j]), 1.0);
        const f64 h = 1e-7 * scale;
        bplus[j] = beta[j] + h;
        bminus[j] = beta[j] - h;
        eval_model(bplus.as_ref(), fp.as_mut_ref());
        eval_model(bminus.as_ref(), fm.as_mut_ref());
        bplus[j] = beta[j];
        bminus[j] = beta[j];
        const f64 inv2h = 1.0 / (2.0 * h);
        for (usize i = 0u; i < n; ++i) {
            j_out[j * n + i] = (fp[i] - fm[i]) * inv2h;
        }
    }
}

// Gauss-Jordan inverse on k x k column-major matrix A into k x k column-major out_inv.
[[nodiscard]] bool gauss_jordan_inv_col(const f64* a_cm, usize k, f64* out_inv_cm, Allocator* sa) {
    if (k == 0u || mul_overflows(k, 2u * k)) return false;
    Array<f64> aug(k * 2u * k, 0.0, sa);
    for (usize r = 0u; r < k; ++r) {
        for (usize c = 0u; c < k; ++c) {
            aug[r * (2u * k) + c] = a_cm[r + c * k];
        }
        aug[r * (2u * k) + (k + r)] = 1.0;
    }
    for (usize col = 0u; col < k; ++col) {
        usize piv = col;
        for (usize r = col + 1u; r < k; ++r) {
            if (keel::abs(aug[r * (2u * k) + col]) > keel::abs(aug[piv * (2u * k) + col])) {
                piv = r;
            }
        }
        if (!(keel::abs(aug[piv * (2u * k) + col]) >= 1e-14)) {
            return false;
        }
        if (piv != col) {
            for (usize c = 0u; c < 2u * k; ++c) {
                swap(aug[col * (2u * k) + c], aug[piv * (2u * k) + c]);
            }
        }
        const f64 d = aug[col * (2u * k) + col];
        for (usize c = 0u; c < 2u * k; ++c) {
            aug[col * (2u * k) + c] /= d;
        }
        for (usize r = 0u; r < k; ++r) {
            if (r == col) continue;
            const f64 f = aug[r * (2u * k) + col];
            for (usize c = 0u; c < 2u * k; ++c) {
                aug[r * (2u * k) + c] -= f * aug[col * (2u * k) + c];
            }
        }
    }
    for (usize c = 0u; c < k; ++c) {
        for (usize r = 0u; r < k; ++r) {
            out_inv_cm[r + c * k] = aug[r * (2u * k) + (k + c)];
        }
    }
    return true;
}

[[nodiscard]] f64 quantile_from_sorted_slice(const f64* sorted, usize n, f64 p, i32 method) noexcept {
    if (n == 0u) return keel::kNaN;
    if (n == 1u) return sorted[0];
    if (!is_finite(p)) return keel::kNaN;

    f64 q = 0.0;
    switch (method) {
    case 0: // Midpoint
    case 3: // Approximate fallback
        q = p * as<f64>(n) + 0.5;
        break;
    case 1: // Inclusive
        q = p * as<f64>(n - 1u) + 1.0;
        break;
    case 2: // Exclusive
        q = p * as<f64>(n + 1u);
        break;
    default:
        return keel::kNaN;
    }
    if (q <= 1.0) return sorted[0];
    if (q >= as<f64>(n)) return sorted[n - 1u];
    const f64 fl = keel::floor(q);
    const usize lo = as<usize>(fl) - 1u;
    const usize hi = lo + 1u;
    const f64 frac = q - fl;
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

[[nodiscard]] inline f64 rank_tail_from_lu(CorrTail tail, f64 lower, f64 upper) noexcept {
    switch (tail) {
    case CorrTail::Left:
        return min(1.0, lower);
    case CorrTail::Right:
        return min(1.0, upper);
    case CorrTail::Both:
        return min(1.0, 2.0 * min(lower, upper));
    }
    return keel::kNaN;
}

void pearson_matrix_full(MatRef<f64> x, MatRef<f64> y, ArrayRef<f64> wts, bool corr_xx,
                         MutMatRef<f64> out_r, Allocator* sa) {
    const usize n = x.rows();
    const usize p = x.cols();
    const usize q = y.cols();
    const bool weighted = !wts.empty();
    f64 sw = 0.0;
    if (weighted) {
        for (usize k = 0u; k < n; ++k) sw += wts[k];
    } else {
        sw = as<f64>(n);
    }

    Array<f64> mx(p, 0.0, sa);
    Array<f64> my(q, 0.0, sa);
    for (usize c = 0u; c < p; ++c) {
        f64 s = 0.0;
        for (usize k = 0u; k < n; ++k) {
            s += (weighted ? wts[k] : 1.0) * x(k, c);
        }
        mx[c] = s / sw;
    }
    for (usize c = 0u; c < q; ++c) {
        f64 s = 0.0;
        for (usize k = 0u; k < n; ++k) {
            s += (weighted ? wts[k] : 1.0) * y(k, c);
        }
        my[c] = s / sw;
    }

    Array<f64> nx(p, 0.0, sa);
    Array<f64> ny(q, 0.0, sa);
    for (usize i = 0u; i < p; ++i) {
        f64 s = 0.0;
        for (usize k = 0u; k < n; ++k) {
            const f64 w = weighted ? wts[k] : 1.0;
            const f64 d = x(k, i) - mx[i];
            s += w * d * d;
        }
        nx[i] = keel::sqrt(s);
    }
    for (usize j = 0u; j < q; ++j) {
        f64 s = 0.0;
        for (usize k = 0u; k < n; ++k) {
            const f64 w = weighted ? wts[k] : 1.0;
            const f64 d = y(k, j) - my[j];
            s += w * d * d;
        }
        ny[j] = keel::sqrt(s);
    }

    for (usize j = 0u; j < q; ++j) {
        for (usize i = 0u; i < p; ++i) {
            f64 s = 0.0;
            for (usize k = 0u; k < n; ++k) {
                const f64 w = weighted ? wts[k] : 1.0;
                s += w * (x(k, i) - mx[i]) * (y(k, j) - my[j]);
            }
            f64 val = s / (nx[i] * ny[j]);
            if (keel::abs(val) > 1.0) val /= keel::abs(val);
            out_r(i, j) = val;
        }
    }
    if (corr_xx) {
        for (usize i = 0u; i < p; ++i) {
            const f64 v = out_r(i, i);
            out_r(i, i) = is_nan(v) ? v : (v < 0.0 ? -1.0 : 1.0);
        }
    }
}

void spearman_full_mat(MatRef<f64> x, MatRef<f64> y, bool corr_xx, CorrTail tail, bool want_p,
                       MutMatRef<f64> out_r, MutMatRef<f64> out_p, Allocator* sa) {
    const usize n = x.rows();
    const usize p1 = x.cols();
    const usize p2 = corr_xx ? p1 : y.cols();

    Array<f64> xr_buf(n * p1, 0.0, sa);
    Array<f64> xadj(p1, 0.0, sa);
    for (usize c = 0u; c < p1; ++c) {
        const auto tr = tiedrank(ArrayRef<f64>(&x(0u, c), n),
                                 MutArrayRef<f64>(xr_buf.data() + c * n, n), sa);
        xadj[c] = tr.value_or(keel::kNaN);
    }

    Array<f64> yr_buf(sa);
    Array<f64> yadj(sa);
    const f64* yr_ptr = xr_buf.data();
    const f64* yadj_ptr = xadj.data();
    if (!corr_xx) {
        yr_buf.assign(n * p2, 0.0);
        yadj.assign(p2, 0.0);
        for (usize c = 0u; c < p2; ++c) {
            const auto tr = tiedrank(ArrayRef<f64>(&y(0u, c), n),
                                     MutArrayRef<f64>(yr_buf.data() + c * n, n), sa);
            yadj[c] = tr.value_or(keel::kNaN);
        }
        yr_ptr = yr_buf.data();
        yadj_ptr = yadj.data();
    }

    bool any_ties = false;
    for (usize c = 0u; c < p1; ++c) any_ties = any_ties || (xadj[c] > 0.0);
    if (!corr_xx) {
        for (usize c = 0u; c < p2; ++c) any_ties = any_ties || (yadj_ptr[c] > 0.0);
    }

    const MatRef<f64> xr_mat(xr_buf.as_ref(), n, p1);
    const MatRef<f64> yr_mat(ArrayRef<f64>(yr_ptr, n * p2), n, p2);

    if (!want_p || !any_ties) {
        pearson_matrix_full(xr_mat, yr_mat, {}, corr_xx, out_r, sa);
        if (!want_p) return;
        for (usize j = 0u; j < p2; ++j) {
            for (usize i = 0u; i < p1; ++i) {
                const f64 rij = out_r(i, j);
                if (corr_xx && i == j) {
                    out_p(i, j) = is_nan(rij) ? keel::kNaN : 1.0;
                    continue;
                }
                out_p(i, j) = corr_spearman_no_ties_pval(tail, rij, n, sa).value_or(keel::kNaN);
            }
        }
        return;
    }

    const f64 nd = as<f64>(n);
    const f64 n3c = (nd + 1.0) * nd * (nd - 1.0) / 3.0;
    const f64 n3c2 = (nd + 1.0) * nd * (nd - 1.0) / 2.0;

    for (usize i = 0u; i < p1; ++i) {
        const usize j1 = corr_xx ? (i + 1u) : p2;
        for (usize j = 0u; j < j1; ++j) {
            f64 d_sum = 0.0;
            for (usize k = 0u; k < n; ++k) {
                const f64 d = xr_buf[k + i * n] - yr_ptr[k + j * n];
                d_sum += d * d;
            }
            const f64 mean_d = (n3c - (xadj[i] + yadj_ptr[j]) / 3.0) / 2.0;
            const f64 vx = n3c / 2.0 - xadj[i] / 3.0;
            const f64 vy = n3c / 2.0 - yadj_ptr[j] / 3.0;
            const bool constant_col = (xadj[i] == n3c2) || (yadj_ptr[j] == n3c2);
            const f64 std_d = constant_col ? 0.0 : keel::sqrt(vx * vy / (nd - 1.0));
            if (std_d == 0.0) {
                out_r(i, j) = keel::kNaN;
                out_p(i, j) = keel::kNaN;
                continue;
            }
            const f64 rho = (mean_d - d_sum) / (keel::sqrt(nd - 1.0) * std_d);
            out_r(i, j) = rho;
            if (corr_xx && i == j) {
                out_p(i, j) = keel::kNaN;
                continue;
            }
            if (n < 10u) {
                const auto lu = corr_spearman_exact_midrank_lu(
                    ArrayRef<f64>(xr_buf.data() + i * n, n),
                    ArrayRef<f64>(yr_ptr + j * n, n), d_sum, sa);
                out_p(i, j) = lu.is_ok() ? rank_tail_from_lu(tail, lu->lower, lu->upper) : keel::kNaN;
            } else {
                f64 t = keel::copysign(keel::kInf, rho);
                if (keel::abs(rho) < 1.0) {
                    t = rho * keel::sqrt((nd - 2.0) / (1.0 - rho * rho));
                }
                const f64 df = nd - 2.0;
                switch (tail) {
                case CorrTail::Both:
                    out_p(i, j) = min(1.0, 2.0 * t_cdf(-keel::abs(t), df));
                    break;
                case CorrTail::Right:
                    out_p(i, j) = min(1.0, t_cdf(-t, df));
                    break;
                case CorrTail::Left:
                    out_p(i, j) = min(1.0, t_cdf(t, df));
                    break;
                }
            }
        }
    }

    for (usize j = 0u; j < p2; ++j) {
        for (usize i = 0u; i < p1; ++i) {
            if (keel::abs(out_r(i, j)) > 1.0) {
                out_r(i, j) /= keel::abs(out_r(i, j));
            }
        }
    }
    if (corr_xx) {
        for (usize i = 0u; i < p1; ++i) {
            for (usize j = 0u; j < i; ++j) {
                out_r(j, i) = out_r(i, j);
                out_p(j, i) = out_p(i, j);
            }
        }
        for (usize i = 0u; i < p1; ++i) {
            const f64 rii = out_r(i, i);
            out_r(i, i) = is_nan(rii) ? rii : (rii < 0.0 ? -1.0 : 1.0);
            out_p(i, i) = is_nan(out_r(i, i)) ? keel::kNaN : 1.0;
        }
    }
}

[[nodiscard]] bool solve_dense_row(f64* a, f64* b, usize n) noexcept {
    for (usize col = 0u; col < n; ++col) {
        usize piv = col;
        f64 best = keel::abs(a[col * n + col]);
        for (usize r = col + 1u; r < n; ++r) {
            const f64 v = keel::abs(a[r * n + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (!(best >= 1e-294)) return false;
        if (piv != col) {
            for (usize c = 0u; c < n; ++c) swap(a[col * n + c], a[piv * n + c]);
            swap(b[col], b[piv]);
        }
        const f64 d = a[col * n + col];
        for (usize r = col + 1u; r < n; ++r) {
            const f64 f = a[r * n + col] / d;
            if (f == 0.0) continue;
            for (usize c = col; c < n; ++c) a[r * n + c] -= f * a[col * n + c];
            b[r] -= f * b[col];
        }
    }
    for (usize i = n; i-- > 0u;) {
        f64 s = b[i];
        for (usize c = i + 1u; c < n; ++c) s -= a[i * n + c] * b[c];
        b[i] = s / a[i * n + i];
    }
    return true;
}

template <typename T>
[[nodiscard]] inline T t_quiet_nan() noexcept {
    return Limits<T>::quiet_nan();
}

template <typename C>
[[nodiscard]] inline bool is_complex_nan_val(C c) noexcept {
    return is_nan(c.real()) || is_nan(c.imag());
}

template <typename T>
[[nodiscard]] T slice_mean_t(const T* x, usize n) noexcept {
    T s = as<T>(0);
    for (usize i = 0u; i < n; ++i) s += x[i];
    return (n > 0u) ? (s / as<T>(n)) : as<T>(0);
}

template <typename T>
[[nodiscard]] T slice_std_sample_t(const T* x, usize n) noexcept {
    if (n < 2u) return as<T>(0);
    const T m = slice_mean_t<T>(x, n);
    T s = as<T>(0);
    for (usize i = 0u; i < n; ++i) {
        const T d = x[i] - m;
        s += d * d;
    }
    return keel::sqrt(s / as<T>(n - 1u));
}

template <typename T>
[[nodiscard]] T slice_median_t(ArrayRef<T> src, Allocator* sa) {
    const usize n = src.size();
    if (n == 0u) return as<T>(0);
    Array<T> v(src, sa);
    keel::sort(v.begin(), v.end());
    return (n & 1u) ? v[n / 2u] : (as<T>(0.5) * (v[n / 2u - 1u] + v[n / 2u]));
}

template <typename T>
[[nodiscard]] T slice_iqr_t(ArrayRef<T> src, Allocator* sa) {
    const usize n = src.size();
    if (n < 2u) return as<T>(0);
    Array<T> v(src, sa);
    keel::sort(v.begin(), v.end());
    auto q = [&](f64 pfrac) noexcept -> T {
        const f64 pos = pfrac * as<f64>(n) - 0.5;
        if (pos <= 0.0) return v[0];
        if (pos >= as<f64>(n - 1u)) return v[n - 1u];
        const f64 fl = keel::floor(pos);
        const usize lo = as<usize>(fl);
        const T frac = as<T>(pos - fl);
        return v[lo] * (as<T>(1) - frac) + v[lo + 1u] * frac;
    };
    return q(0.75) - q(0.25);
}

template <typename T>
[[nodiscard]] T slice_mad_t(ArrayRef<T> src, Allocator* sa) {
    const usize n = src.size();
    if (n == 0u) return as<T>(0);
    const T med = slice_median_t<T>(src, sa);
    Array<T> dev(n, as<T>(0), sa);
    for (usize i = 0u; i < n; ++i) dev[i] = keel::abs(src[i] - med);
    return slice_median_t<T>(dev.as_ref(), sa);
}

[[nodiscard]] inline f64 slice_mean(const f64* x, usize n) noexcept {
    return slice_mean_t<f64>(x, n);
}

template <typename C>
[[nodiscard]] auto complex_variance_mean_impl(ArrayRef<C> slice, i32 norm_flag, bool omit_nan,
                                            C* out_mean) noexcept -> decltype(C{}.real()) {
    using R = decltype(C{}.real());
    if (norm_flag != 0 && norm_flag != 1) {
        if (out_mean != nullptr) *out_mean = C(t_quiet_nan<R>(), as<R>(0));
        return t_quiet_nan<R>();
    }
    C mean_v(as<R>(0), as<R>(0));
    usize k = 0u;
    for (usize i = 0u; i < slice.size(); ++i) {
        if (omit_nan && is_complex_nan_val(slice[i])) continue;
        mean_v += slice[i];
        ++k;
    }
    if (k == 0u) {
        if (out_mean != nullptr) *out_mean = C(t_quiet_nan<R>(), as<R>(0));
        return t_quiet_nan<R>();
    }
    mean_v /= as<R>(k);
    if (out_mean != nullptr) *out_mean = mean_v;
    if (k == 1u) return (norm_flag == 0) ? t_quiet_nan<R>() : as<R>(0);
    R acc = as<R>(0);
    for (usize i = 0u; i < slice.size(); ++i) {
        if (omit_nan && is_complex_nan_val(slice[i])) continue;
        const C d = slice[i] - mean_v;
        acc += d.real() * d.real() + d.imag() * d.imag();
    }
    const R divisor = as<R>(k - (norm_flag == 0 ? 1u : 0u));
    return acc / divisor;
}

template <typename T>
Error normalize_1d_impl(ArrayRef<T> src, i32 method, f64 param1, f64 param2, MutArrayRef<T> dst,
                        T& out_c, T& out_s, Allocator* alloc) {
    const usize n = src.size();
    if (method < 0 || method > 5 || dst.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0u) {
        out_c = as<T>(0);
        out_s = as<T>(1);
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<T> clean(sa);
    clean.reserve(n);
    bool has_nan = false;
    for (usize i = 0u; i < n; ++i) {
        if (is_nan(src[i])) {
            has_nan = true;
        } else {
            clean.push_back(src[i]);
        }
    }
    const usize m = clean.size();
    if (m == 0u) {
        out_c = t_quiet_nan<T>();
        out_s = t_quiet_nan<T>();
        for (usize i = 0u; i < n; ++i) dst[i] = src[i];
        return Error::ok();
    }
    const ArrayRef<T> clean_ref = clean.as_ref();

    switch (method) {
    case 0: { // zscore: robust (median/MAD) or mean/sample-std
        const bool robust = (param1 == 1.0 || param2 == 1.0);
        const T c = robust ? slice_median_t<T>(clean_ref, sa) : slice_mean_t<T>(clean.data(), m);
        const T s = robust ? slice_mad_t<T>(clean_ref, sa) : slice_std_sample_t<T>(clean.data(), m);
        out_c = c;
        out_s = s;
        for (usize i = 0u; i < n; ++i) {
            if (has_nan && is_nan(src[i])) {
                dst[i] = src[i];
            } else {
                dst[i] = (s != as<T>(0)) ? ((src[i] - c) / s) : as<T>(0);
            }
        }
        return Error::ok();
    }
    case 1: { // norm: p = param1 (default 2.0)
        const f64 pf = (!is_nan(param1) && param1 > 0.0) ? param1 : 2.0;
        const T p = as<T>(pf);
        T l_norm = as<T>(0);
        if (is_inf(pf)) {
            for (usize i = 0u; i < m; ++i) l_norm = max(l_norm, keel::abs(clean[i]));
        } else if (pf == 1.0) {
            for (usize i = 0u; i < m; ++i) l_norm += keel::abs(clean[i]);
        } else if (pf == 2.0) {
            T s = as<T>(0);
            for (usize i = 0u; i < m; ++i) s += clean[i] * clean[i];
            l_norm = keel::sqrt(s);
        } else {
            T s = as<T>(0);
            for (usize i = 0u; i < m; ++i) s += keel::pow(keel::abs(clean[i]), p);
            l_norm = keel::pow(s, as<T>(1.0 / pf));
        }
        out_c = as<T>(0);
        out_s = l_norm;
        for (usize i = 0u; i < n; ++i) {
            if (has_nan && is_nan(src[i])) {
                dst[i] = src[i];
            } else {
                dst[i] = (l_norm != as<T>(0)) ? (src[i] / l_norm) : as<T>(0);
            }
        }
        return Error::ok();
    }
    case 2: { // center
        const T c = is_nan(param1)
                        ? ((param2 == 1.0) ? slice_median_t<T>(clean_ref, sa)
                                           : slice_mean_t<T>(clean.data(), m))
                        : as<T>(param1);
        out_c = c;
        out_s = as<T>(1);
        for (usize i = 0u; i < n; ++i) {
            dst[i] = (has_nan && is_nan(src[i])) ? src[i] : (src[i] - c);
        }
        return Error::ok();
    }
    case 3: { // scale
        T sc = as<T>(0);
        if (is_nan(param1)) {
            if (param2 == 1.0) sc = clean[0];
            else if (param2 == 2.0) sc = slice_iqr_t<T>(clean_ref, sa);
            else if (param2 == 3.0) sc = slice_mad_t<T>(clean_ref, sa);
            else sc = slice_std_sample_t<T>(clean.data(), m);
        } else {
            sc = as<T>(param1);
        }
        out_c = as<T>(0);
        out_s = sc;
        for (usize i = 0u; i < n; ++i) {
            if (has_nan && is_nan(src[i])) {
                dst[i] = src[i];
            } else {
                dst[i] = (sc != as<T>(0)) ? (src[i] / sc) : as<T>(0);
            }
        }
        return Error::ok();
    }
    case 4: { // range: [rlo, rhi] = [param1, param2]
        const T rlo = as<T>(is_nan(param1) ? 0.0 : param1);
        const T rhi = as<T>(is_nan(param2) ? 1.0 : param2);
        T lo = clean[0];
        T hi = clean[0];
        for (usize i = 1u; i < m; ++i) {
            if (clean[i] < lo) lo = clean[i];
            if (clean[i] > hi) hi = clean[i];
        }
        const T r = hi - lo;
        out_c = lo;
        out_s = r;
        const T span = rhi - rlo;
        for (usize i = 0u; i < n; ++i) {
            if (has_nan && is_nan(src[i])) {
                dst[i] = src[i];
            } else if (r != as<T>(0)) {
                dst[i] = rlo + ((src[i] - lo) / r) * span;
            } else {
                dst[i] = rlo;
            }
        }
        return Error::ok();
    }
    case 5: { // medianiqr
        const T med = slice_median_t<T>(clean_ref, sa);
        const T iqr_v = slice_iqr_t<T>(clean_ref, sa);
        out_c = med;
        out_s = iqr_v;
        for (usize i = 0u; i < n; ++i) {
            if (has_nan && is_nan(src[i])) {
                dst[i] = src[i];
            } else {
                dst[i] = (iqr_v != as<T>(0)) ? ((src[i] - med) / iqr_v) : as<T>(0);
            }
        }
        return Error::ok();
    }
    default:
        return Error{ErrorCode::InvalidArgument};
    }
}

template <typename T>
Error cov_matrix_real_impl(MatRef<T> x, i32 norm_flag, bool omit_rows, MutMatRef<T> out_cov,
                           Allocator* alloc) {
    if (norm_flag != 0 && norm_flag != 1) return Error{ErrorCode::InvalidArgument};
    const usize n = x.rows();
    const usize p = x.cols();
    if (out_cov.rows() != p || out_cov.cols() != p) return Error{ErrorCode::InvalidArgument};
    if (p == 0u) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<usize> keep(sa);
    if (omit_rows) {
        keep.reserve(n);
        for (usize r = 0u; r < n; ++r) {
            bool ok = true;
            for (usize c = 0u; c < p; ++c) {
                if (is_nan(x(r, c))) {
                    ok = false;
                    break;
                }
            }
            if (ok) keep.push_back(r);
        }
    }
    const usize m = omit_rows ? keep.size() : n;
    if (m == 0u) {
        for (usize j = 0u; j < p; ++j) {
            for (usize i = 0u; i < p; ++i) out_cov(i, j) = t_quiet_nan<T>();
        }
        return Error::ok();
    }
    if (mul_overflows(m, p)) return Error{ErrorCode::Overflow};

    Array<T> tight(m * p, as<T>(0), sa);
    for (usize c = 0u; c < p; ++c) {
        T s = as<T>(0);
        for (usize r = 0u; r < m; ++r) {
            const T v = omit_rows ? x(keep[r], c) : x(r, c);
            tight[c * m + r] = v;
            s += v;
        }
        const T mean_c = s / as<T>(m);
        for (usize r = 0u; r < m; ++r) tight[c * m + r] -= mean_c;
    }

    const T divisor = (norm_flag == 0) ? max(as<T>(1), as<T>(m) - as<T>(1)) : as<T>(m);
    for (usize i = 0u; i < p; ++i) {
        for (usize j = i; j < p; ++j) {
            T s = as<T>(0);
            for (usize r = 0u; r < m; ++r) s += tight[i * m + r] * tight[j * m + r];
            const T cov_ij = s / divisor;
            out_cov(i, j) = cov_ij;
            out_cov(j, i) = cov_ij;
        }
    }
    return Error::ok();
}

template <typename C>
Error complex_cov_matrix_impl(MatRef<C> x, i32 norm_flag, bool omit_rows, MutMatRef<C> out_cov,
                              Allocator* alloc) {
    using R = decltype(C{}.real());
    if (norm_flag != 0 && norm_flag != 1) return Error{ErrorCode::InvalidArgument};
    const usize n = x.rows();
    const usize p = x.cols();
    if (out_cov.rows() != p || out_cov.cols() != p) return Error{ErrorCode::InvalidArgument};
    if (p == 0u) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<usize> keep(sa);
    if (omit_rows) {
        keep.reserve(n);
        for (usize r = 0u; r < n; ++r) {
            bool ok = true;
            for (usize c = 0u; c < p; ++c) {
                if (is_complex_nan_val(x(r, c))) {
                    ok = false;
                    break;
                }
            }
            if (ok) keep.push_back(r);
        }
    }
    const usize m = omit_rows ? keep.size() : n;
    if (m == 0u) {
        for (usize j = 0u; j < p; ++j) {
            for (usize i = 0u; i < p; ++i) out_cov(i, j) = C(t_quiet_nan<R>(), as<R>(0));
        }
        return Error::ok();
    }
    if (mul_overflows(m, p)) return Error{ErrorCode::Overflow};

    Array<C> tight(m * p, C(as<R>(0), as<R>(0)), sa);
    for (usize c = 0u; c < p; ++c) {
        C s(as<R>(0), as<R>(0));
        for (usize r = 0u; r < m; ++r) {
            const C v = omit_rows ? x(keep[r], c) : x(r, c);
            tight[c * m + r] = v;
            s += v;
        }
        const C mean_c = s / as<R>(m);
        for (usize r = 0u; r < m; ++r) tight[c * m + r] -= mean_c;
    }

    const R divisor = (norm_flag == 0) ? max(as<R>(1), as<R>(m) - as<R>(1)) : as<R>(m);
    for (usize i = 0u; i < p; ++i) {
        for (usize j = i; j < p; ++j) {
            C s(as<R>(0), as<R>(0));
            for (usize r = 0u; r < m; ++r) {
                s += keel::conj(tight[i * m + r]) * tight[j * m + r];
            }
            if (i == j) s = C(s.real(), as<R>(0));
            const C cov_ij = s / divisor;
            out_cov(i, j) = cov_ij;
            if (i != j) out_cov(j, i) = keel::conj(cov_ij);
        }
    }
    return Error::ok();
}

template <typename T>
Error corrcoef_matrix_impl(MatRef<T> x, bool omit_rows, MutMatRef<T> out_r, Allocator* alloc) {
    const usize p = x.cols();
    if (out_r.rows() != p || out_r.cols() != p) return Error{ErrorCode::InvalidArgument};
    if (p == 0u) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> cov_buf(p * p, as<T>(0), scratch.allocator());
    MutMatRef<T> c_mat(cov_buf.as_mut_ref(), p, p);
    const Error err = cov_matrix_real_impl<T>(x, 0, omit_rows, c_mat, alloc);
    if (err.is_err()) return err;

    Array<T> sd(p, as<T>(0), scratch.allocator());
    for (usize i = 0u; i < p; ++i) {
        const T cii = c_mat(i, i);
        sd[i] = (cii > as<T>(0)) ? keel::sqrt(cii) : as<T>(0);
    }
    for (usize i = 0u; i < p; ++i) {
        out_r(i, i) = (is_nan(c_mat(i, i)) || sd[i] == as<T>(0)) ? t_quiet_nan<T>()
                                                                  : as<T>(1);
        for (usize j = i + 1u; j < p; ++j) {
            const T r = (sd[i] == as<T>(0) || sd[j] == as<T>(0) || is_nan(c_mat(i, j)))
                            ? t_quiet_nan<T>()
                            : ((c_mat(i, j) / sd[i]) / sd[j]);
            out_r(i, j) = r;
            out_r(j, i) = r;
        }
    }
    return Error::ok();
}

[[nodiscard]] f64 slice_std_sample(const f64* x, usize n) noexcept {
    if (n < 2u) return 0.0;
    const f64 m = slice_mean(x, n);
    f64 s = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 d = x[i] - m;
        s += d * d;
    }
    return keel::sqrt(s / as<f64>(n - 1u));
}

[[nodiscard]] f64 slice_median(ArrayRef<f64> src, Allocator* sa) {
    const usize n = src.size();
    if (n == 0u) return 0.0;
    Array<f64> v(src, sa);
    keel::sort(v.begin(), v.end());
    return (n & 1u) ? v[n / 2u] : (0.5 * (v[n / 2u - 1u] + v[n / 2u]));
}

[[nodiscard]] f64 slice_iqr(ArrayRef<f64> src, Allocator* sa) {
    const usize n = src.size();
    if (n < 2u) return 0.0;
    Array<f64> v(src, sa);
    keel::sort(v.begin(), v.end());
    auto q = [&](f64 pfrac) noexcept -> f64 {
        const f64 pos = pfrac * as<f64>(n) - 0.5;
        if (pos <= 0.0) return v[0];
        if (pos >= as<f64>(n - 1u)) return v[n - 1u];
        const f64 fl = keel::floor(pos);
        const usize lo = as<usize>(fl);
        const f64 frac = pos - fl;
        return v[lo] * (1.0 - frac) + v[lo + 1u] * frac;
    };
    return q(0.75) - q(0.25);
}

[[nodiscard]] f64 slice_mad(ArrayRef<f64> src, Allocator* sa) {
    const usize n = src.size();
    if (n == 0u) return 0.0;
    const f64 med = slice_median(src, sa);
    Array<f64> dev(n, 0.0, sa);
    for (usize i = 0u; i < n; ++i) dev[i] = keel::abs(src[i] - med);
    return slice_median(dev.as_ref(), sa);
}

} // namespace

// ============================================================================
// 1. Augmented Dickey-Fuller Unit-Root Test
// ============================================================================

Result<AdfTestResult> adftest_1d(ArrayRef<f64> y_raw, i32 model, usize lags, f64 alpha,
                                 Allocator* alloc) {
    if (model < 0 || model > 2 || !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> y(sa);
    y.reserve(y_raw.size());
    for (usize i = 0u; i < y_raw.size(); ++i) {
        if (!is_nan(y_raw[i])) y.push_back(y_raw[i]);
    }

    const usize n = y.size();
    const usize p = lags;
    if (n <= p + 2u) {
        return Error{ErrorCode::InvalidArgument};
    }

    const usize t_len = n - (p + 1u);
    const bool is_ard = (model == 1);
    const bool is_ts = (model == 2);
    const usize num_non_delta = is_ts ? 3u : (is_ard ? 2u : 1u);
    const usize num_params = num_non_delta + p;
    const usize a_idx = num_non_delta - 1u;
    if (t_len <= num_params || mul_overflows(t_len, num_params) ||
        mul_overflows(num_params, 2u * num_params)) {
        return Error{ErrorCode::InvalidArgument};
    }

    Array<f64> x_mat(t_len * num_params, 0.0, sa);
    Array<f64> test_y(t_len, 0.0, sa);
    for (usize r = 0u; r < t_len; ++r) {
        const usize t = (p + 1u) + r;
        test_y[r] = y[t];
        usize col = 0u;
        if (is_ard || is_ts) x_mat[r + (col++) * t_len] = 1.0;
        if (is_ts) x_mat[r + (col++) * t_len] = as<f64>(r + 1u);
        x_mat[r + (col++) * t_len] = y[t - 1u];
        for (usize k = 1u; k <= p; ++k) {
            x_mat[r + (col++) * t_len] = y[t - k] - y[t - k - 1u];
        }
    }

    Array<f64> xtx(num_params * num_params, 0.0, sa);
    Array<f64> xty(num_params, 0.0, sa);
    for (usize i = 0u; i < num_params; ++i) {
        f64 s_y = 0.0;
        for (usize r = 0u; r < t_len; ++r) s_y += x_mat[r + i * t_len] * test_y[r];
        xty[i] = s_y;
        for (usize j = 0u; j < num_params; ++j) {
            f64 s = 0.0;
            for (usize r = 0u; r < t_len; ++r) s += x_mat[r + i * t_len] * x_mat[r + j * t_len];
            xtx[i + j * num_params] = s;
        }
    }

    Array<f64> aug(num_params * 2u * num_params, 0.0, sa);
    for (usize i = 0u; i < num_params; ++i) {
        for (usize j = 0u; j < num_params; ++j) {
            aug[i * (2u * num_params) + j] = xtx[i + j * num_params];
        }
        aug[i * (2u * num_params) + num_params + i] = 1.0;
    }
    for (usize k = 0u; k < num_params; ++k) {
        usize piv = k;
        for (usize i = k + 1u; i < num_params; ++i) {
            if (keel::abs(aug[i * 2u * num_params + k]) >
                keel::abs(aug[piv * 2u * num_params + k])) {
                piv = i;
            }
        }
        if (piv != k) {
            for (usize j = 0u; j < 2u * num_params; ++j) {
                swap(aug[k * 2u * num_params + j], aug[piv * 2u * num_params + j]);
            }
        }
        const f64 diag = aug[k * 2u * num_params + k];
        if (!is_finite(diag) || !(keel::abs(diag) > 1e-300)) {
            return Error{ErrorCode::Singular};
        }
        for (usize j = 0u; j < 2u * num_params; ++j) {
            aug[k * 2u * num_params + j] /= diag;
        }
        for (usize i = 0u; i < num_params; ++i) {
            if (i == k) continue;
            const f64 f = aug[i * 2u * num_params + k];
            for (usize j = 0u; j < 2u * num_params; ++j) {
                aug[i * 2u * num_params + j] -= f * aug[k * 2u * num_params + j];
            }
        }
    }

    Array<f64> beta(num_params, 0.0, sa);
    for (usize i = 0u; i < num_params; ++i) {
        f64 s = 0.0;
        for (usize j = 0u; j < num_params; ++j) {
            s += aug[i * (2u * num_params) + num_params + j] * xty[j];
        }
        beta[i] = s;
    }

    f64 sse = 0.0;
    for (usize r = 0u; r < t_len; ++r) {
        f64 yhat = 0.0;
        for (usize j = 0u; j < num_params; ++j) yhat += x_mat[r + j * t_len] * beta[j];
        const f64 e = test_y[r] - yhat;
        sse += e * e;
    }
    const f64 mse = sse / as<f64>(t_len - num_params);
    const f64 inv_xtx_aa = aug[a_idx * (2u * num_params) + num_params + a_idx];
    const f64 se_a = keel::sqrt(mse * inv_xtx_aa);
    const f64 test_stat = (beta[a_idx] - 1.0) / se_a;

    static constexpr f64 kSampSizes[15] = {10,  15,  20,  25,  30,  40,   50,   75,
                                           100, 150, 200, 300, 500, 1000, 10000};
    static constexpr f64 kSigLevels[50] = {
        0.001, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045,
        0.050, 0.055, 0.060, 0.065, 0.070, 0.075, 0.080, 0.085, 0.090, 0.095,
        0.100, 0.125, 0.150, 0.175, 0.200, 0.800, 0.825, 0.850, 0.875, 0.900,
        0.905, 0.910, 0.915, 0.920, 0.925, 0.930, 0.935, 0.940, 0.945, 0.950,
        0.955, 0.960, 0.965, 0.970, 0.975, 0.980, 0.985, 0.990, 0.995, 0.999};
    static constexpr f64 kCvAr[15][50] = {
        {-3.9976, -3.1423, -2.7891, -2.5834, -2.4351, -2.3201, -2.2260, -2.1460, -2.0766, -2.0148,
         -1.9594, -1.9095, -1.8629, -1.8201, -1.7799, -1.7427, -1.7075, -1.6744, -1.6427, -1.6126,
         -1.5839, -1.4569, -1.3501, -1.2567, -1.1730, 0.4848,  0.5897,  0.7056,  0.8373,  0.9913,
         1.0258,  1.0621,  1.0996,  1.1392,  1.1810,  1.2254,  1.2722,  1.3230,  1.3775,  1.4361,
         1.5004,  1.5720,  1.6520,  1.7437,  1.8514,  1.9818,  2.1485,  2.3836,  2.7840,  3.7494},
        {-3.7444, -3.0262, -2.7138, -2.5289, -2.3954, -2.2909, -2.2044, -2.1305, -2.0659, -2.0083,
         -1.9560, -1.9084, -1.8648, -1.8239, -1.7858, -1.7501, -1.7161, -1.6841, -1.6537, -1.6248,
         -1.5970, -1.4738, -1.3690, -1.2773, -1.1950, 0.4548,  0.5589,  0.6733,  0.8024,  0.9521,
         0.9856,  1.0203,  1.0568,  1.0946,  1.1352,  1.1775,  1.2225,  1.2703,  1.3218,  1.3771,
         1.4378,  1.5044,  1.5790,  1.6643,  1.7627,  1.8807,  2.0310,  2.2387,  2.5818,  3.3667},
        {-3.6182, -2.9694, -2.6777, -2.5029, -2.3760, -2.2757, -2.1928, -2.1217, -2.0590, -2.0034,
         -1.9524, -1.9061, -1.8635, -1.8237, -1.7866, -1.7517, -1.7187, -1.6872, -1.6578, -1.6292,
         -1.6020, -1.4806, -1.3773, -1.2862, -1.2043, 0.4428,  0.5465,  0.6604,  0.7883,  0.9363,
         0.9691,  1.0033,  1.0390,  1.0768,  1.1162,  1.1577,  1.2017,  1.2485,  1.2988,  1.3529,
         1.4115,  1.4756,  1.5478,  1.6301,  1.7244,  1.8376,  1.9796,  2.1742,  2.4956,  3.2078},
        {-3.5489, -2.9338, -2.6541, -2.4850, -2.3620, -2.2652, -2.1845, -2.1150, -2.0538, -1.9992,
         -1.9496, -1.9043, -1.8626, -1.8236, -1.7870, -1.7523, -1.7200, -1.6892, -1.6598, -1.6319,
         -1.6052, -1.4850, -1.3824, -1.2917, -1.2102, 0.4344,  0.5376,  0.6513,  0.7788,  0.9264,
         0.9589,  0.9929,  1.0284,  1.0654,  1.1042,  1.1451,  1.1885,  1.2352,  1.2846,  1.3380,
         1.3957,  1.4600,  1.5303,  1.6107,  1.7031,  1.8140,  1.9527,  2.1397,  2.4475,  3.1150},
        {-3.5090, -2.9118, -2.6402, -2.4762, -2.3565, -2.2604, -2.1810, -2.1130, -2.0532, -1.9992,
         -1.9501, -1.9054, -1.8639, -1.8250, -1.7888, -1.7544, -1.7221, -1.6913, -1.6620, -1.6340,
         -1.6074, -1.4881, -1.3863, -1.2960, -1.2147, 0.4294,  0.5324,  0.6457,  0.7725,  0.9192,
         0.9515,  0.9853,  1.0204,  1.0575,  1.0962,  1.1370,  1.1801,  1.2262,  1.2756,  1.3288,
         1.3863,  1.4495,  1.5186,  1.5973,  1.6889,  1.7965,  1.9325,  2.1164,  2.4142,  3.0575},
        {-3.4538, -2.8850, -2.6232, -2.4629, -2.3456, -2.2530, -2.1756, -2.1085, -2.0488, -1.9957,
         -1.9476, -1.9034, -1.8624, -1.8244, -1.7889, -1.7552, -1.7233, -1.6932, -1.6645, -1.6368,
         -1.6106, -1.4925, -1.3910, -1.3014, -1.2202, 0.4217,  0.5246,  0.6375,  0.7640,  0.9097,
         0.9422,  0.9756,  1.0109,  1.0475,  1.0859,  1.1262,  1.1690,  1.2142,  1.2631,  1.3153,
         1.3718,  1.4342,  1.5024,  1.5796,  1.6692,  1.7762,  1.9088,  2.0896,  2.3777,  2.9899},
        {-3.4129, -2.8678, -2.6112, -2.4535, -2.3384, -2.2473, -2.1709, -2.1051, -2.0467, -1.9940,
         -1.9466, -1.9029, -1.8623, -1.8244, -1.7890, -1.7556, -1.7240, -1.6940, -1.6653, -1.6381,
         -1.6117, -1.4942, -1.3932, -1.3037, -1.2230, 0.4188,  0.5217,  0.6346,  0.7603,  0.9061,
         0.9383,  0.9716,  1.0066,  1.0428,  1.0813,  1.1214,  1.1638,  1.2092,  1.2573,  1.3092,
         1.3655,  1.4270,  1.4955,  1.5726,  1.6606,  1.7655,  1.8970,  2.0726,  2.3564,  2.9504},
        {-3.3676, -2.8431, -2.5968, -2.4432, -2.3307, -2.2404, -2.1650, -2.1000, -2.0425, -1.9913,
         -1.9446, -1.9014, -1.8608, -1.8238, -1.7890, -1.7557, -1.7244, -1.6945, -1.6664, -1.6393,
         -1.6132, -1.4961, -1.3956, -1.3068, -1.2260, 0.4143,  0.5171,  0.6296,  0.7555,  0.9004,
         0.9323,  0.9656,  1.0001,  1.0361,  1.0743,  1.1143,  1.1568,  1.2020,  1.2501,  1.3016,
         1.3576,  1.4188,  1.4862,  1.5618,  1.6495,  1.7530,  1.8808,  2.0535,  2.3300,  2.9151},
        {-3.3462, -2.8336, -2.5892, -2.4383, -2.3265, -2.2375, -2.1634, -2.0988, -2.0421, -1.9910,
         -1.9444, -1.9012, -1.8611, -1.8239, -1.7892, -1.7565, -1.7254, -1.6959, -1.6676, -1.6405,
         -1.6143, -1.4978, -1.3975, -1.3088, -1.2284, 0.4114,  0.5144,  0.6268,  0.7524,  0.8970,
         0.9289,  0.9621,  0.9966,  1.0326,  1.0705,  1.1106,  1.1528,  1.1974,  1.2452,  1.2962,
         1.3517,  1.4121,  1.4793,  1.5554,  1.6418,  1.7454,  1.8726,  2.0433,  2.3199,  2.8880},
        {-3.3259, -2.8200, -2.5810, -2.4314, -2.3210, -2.2333, -2.1593, -2.0960, -2.0396, -1.9888,
         -1.9425, -1.9001, -1.8606, -1.8239, -1.7890, -1.7565, -1.7256, -1.6962, -1.6682, -1.6414,
         -1.6153, -1.4990, -1.3992, -1.3104, -1.2304, 0.4089,  0.5113,  0.6237,  0.7492,  0.8933,
         0.9255,  0.9586,  0.9930,  1.0291,  1.0671,  1.1067,  1.1486,  1.1930,  1.2407,  1.2918,
         1.3470,  1.4075,  1.4745,  1.5493,  1.6354,  1.7375,  1.8630,  2.0324,  2.3030,  2.8613},
        {-3.3187, -2.8136, -2.5753, -2.4281, -2.3189, -2.2319, -2.1588, -2.0952, -2.0390, -1.9883,
         -1.9423, -1.9000, -1.8605, -1.8233, -1.7890, -1.7563, -1.7256, -1.6962, -1.6684, -1.6416,
         -1.6158, -1.4998, -1.3999, -1.3113, -1.2313, 0.4073,  0.5095,  0.6218,  0.7477,  0.8919,
         0.9236,  0.9569,  0.9914,  1.0273,  1.0649,  1.1047,  1.1467,  1.1910,  1.2384,  1.2892,
         1.3441,  1.4042,  1.4704,  1.5455,  1.6312,  1.7329,  1.8586,  2.0276,  2.2977,  2.8536},
        {-3.3051, -2.8137, -2.5759, -2.4289, -2.3199, -2.2322, -2.1583, -2.0949, -2.0382, -1.9875,
         -1.9417, -1.8995, -1.8607, -1.8242, -1.7897, -1.7573, -1.7265, -1.6970, -1.6690, -1.6422,
         -1.6165, -1.5005, -1.4009, -1.3125, -1.2326, 0.4065,  0.5091,  0.6214,  0.7467,  0.8903,
         0.9224,  0.9552,  0.9895,  1.0253,  1.0627,  1.1025,  1.1443,  1.1887,  1.2363,  1.2870,
         1.3418,  1.4019,  1.4681,  1.5423,  1.6276,  1.7291,  1.8553,  2.0237,  2.2924,  2.8395},
        {-3.2997, -2.8061, -2.5701, -2.4239, -2.3157, -2.2291, -2.1562, -2.0930, -2.0371, -1.9870,
         -1.9411, -1.8991, -1.8600, -1.8233, -1.7890, -1.7565, -1.7258, -1.6966, -1.6687, -1.6416,
         -1.6160, -1.5005, -1.4008, -1.3127, -1.2328, 0.4054,  0.5082,  0.6202,  0.7454,  0.8897,
         0.9215,  0.9546,  0.9889,  1.0247,  1.0624,  1.1019,  1.1435,  1.1878,  1.2347,  1.2855,
         1.3398,  1.3999,  1.4655,  1.5402,  1.6257,  1.7273,  1.8518,  2.0192,  2.2854,  2.8322},
        {-3.2900, -2.8030, -2.5694, -2.4235, -2.3156, -2.2298, -2.1571, -2.0938, -2.0381, -1.9872,
         -1.9416, -1.8994, -1.8603, -1.8238, -1.7894, -1.7568, -1.7262, -1.6970, -1.6691, -1.6425,
         -1.6167, -1.5015, -1.4018, -1.3138, -1.2337, 0.4040,  0.5069,  0.6193,  0.7441,  0.8883,
         0.9202,  0.9531,  0.9875,  1.0232,  1.0609,  1.1006,  1.1426,  1.1868,  1.2346,  1.2856,
         1.3405,  1.4000,  1.4665,  1.5405,  1.6259,  1.7268,  1.8514,  2.0181,  2.2840,  2.8320},
        {-3.2864, -2.7999, -2.5662, -2.4229, -2.3155, -2.2289, -2.1562, -2.0936, -2.0376, -1.9873,
         -1.9416, -1.8994, -1.8604, -1.8241, -1.7898, -1.7575, -1.7268, -1.6977, -1.6697, -1.6430,
         -1.6175, -1.5022, -1.4025, -1.3144, -1.2343, 0.4048,  0.5074,  0.6198,  0.7448,  0.8889,
         0.9208,  0.9535,  0.9878,  1.0239,  1.0614,  1.1009,  1.1424,  1.1866,  1.2336,  1.2843,
         1.3388,  1.3989,  1.4646,  1.5387,  1.6239,  1.7250,  1.8489,  2.0156,  2.2816,  2.8240}};
    static constexpr f64 kCvArd[15][50] = {
        {-6.1728, -4.8563, -4.3427, -4.0541, -3.8538, -3.6994, -3.5751, -3.4691, -3.3782, -3.2976,
         -3.2260, -3.1609, -3.1022, -3.0484, -2.9978, -2.9510, -2.9071, -2.8657, -2.8268, -2.7900,
         -2.7552, -2.6001, -2.4713, -2.3608, -2.2633, -0.7119, -0.6179, -0.5134, -0.3960, -0.2595,
         -0.2292, -0.1974, -0.1644, -0.1299, -0.0930, -0.0546, -0.0139, 0.0303,  0.0768,  0.1279,
         0.1836,  0.2433,  0.3110,  0.3881,  0.4772,  0.5851,  0.7205,  0.9090,  1.2323,  1.9914},
        {-5.2336, -4.3409, -3.9642, -3.7444, -3.5882, -3.4673, -3.3673, -3.2817, -3.2073, -3.1422,
         -3.0831, -3.0287, -2.9793, -2.9341, -2.8917, -2.8519, -2.8148, -2.7791, -2.7453, -2.7132,
         -2.6830, -2.5474, -2.4334, -2.3345, -2.2459, -0.7656, -0.6733, -0.5711, -0.4560, -0.3226,
         -0.2929, -0.2618, -0.2295, -0.1954, -0.1593, -0.1218, -0.0820, -0.0395, 0.0057,  0.0547,
         0.1079,  0.1666,  0.2323,  0.3054,  0.3906,  0.4916,  0.6203,  0.7972,  1.0849,  1.7257},
        {-4.8765, -4.1350, -3.8106, -3.6175, -3.4789, -3.3702, -3.2803, -3.2034, -3.1356, -3.0750,
         -3.0215, -2.9724, -2.9270, -2.8848, -2.8452, -2.8083, -2.7736, -2.7405, -2.7093, -2.6793,
         -2.6507, -2.5243, -2.4173, -2.3231, -2.2388, -0.7911, -0.6996, -0.5989, -0.4851, -0.3515,
         -0.3221, -0.2915, -0.2594, -0.2259, -0.1907, -0.1531, -0.1139, -0.0723, -0.0276, 0.0211,
         0.0730,  0.1306,  0.1943,  0.2669,  0.3512,  0.4514,  0.5753,  0.7454,  1.0240,  1.6287},
        {-4.6989, -4.0165, -3.7208, -3.5416, -3.4119, -3.3118, -3.2278, -3.1547, -3.0912, -3.0349,
         -2.9846, -2.9376, -2.8946, -2.8546, -2.8171, -2.7819, -2.7482, -2.7167, -2.6865, -2.6577,
         -2.6307, -2.5087, -2.4056, -2.3144, -2.2327, -0.8056, -0.7154, -0.6153, -0.5026, -0.3705,
         -0.3411, -0.3107, -0.2787, -0.2454, -0.2101, -0.1731, -0.1338, -0.0922, -0.0477, 0.0003,
         0.0523,  0.1094,  0.1730,  0.2453,  0.3274,  0.4254,  0.5484,  0.7128,  0.9842,  1.5729},
        {-4.5788, -3.9518, -3.6686, -3.4995, -3.3770, -3.2792, -3.1977, -3.1285, -3.0677, -3.0129,
         -2.9634, -2.9182, -2.8765, -2.8379, -2.8015, -2.7675, -2.7354, -2.7048, -2.6756, -2.6477,
         -2.6209, -2.5020, -2.4004, -2.3110, -2.2310, -0.8151, -0.7256, -0.6264, -0.5132, -0.3814,
         -0.3519, -0.3219, -0.2901, -0.2571, -0.2222, -0.1855, -0.1469, -0.1056, -0.0613, -0.0135,
         0.0381,  0.0949,  0.1579,  0.2288,  0.3112,  0.4100,  0.5302,  0.6966,  0.9632,  1.5302},
        {-4.4417, -3.8676, -3.6060, -3.4472, -3.3307, -3.2382, -3.1603, -3.0944, -3.0365, -2.9845,
         -2.9376, -2.8941, -2.8544, -2.8163, -2.7812, -2.7484, -2.7171, -2.6878, -2.6594, -2.6327,
         -2.6069, -2.4910, -2.3929, -2.3065, -2.2278, -0.8288, -0.7399, -0.6411, -0.5286, -0.3981,
         -0.3693, -0.3391, -0.3077, -0.2745, -0.2395, -0.2032, -0.1646, -0.1232, -0.0789, -0.0317,
         0.0195,  0.0757,  0.1386,  0.2094,  0.2900,  0.3865,  0.5064,  0.6694,  0.9330,  1.4861},
        {-4.3679, -3.8235, -3.5693, -3.4173, -3.3048, -3.2155, -3.1405, -3.0758, -3.0194, -2.9683,
         -2.9219, -2.8790, -2.8400, -2.8036, -2.7694, -2.7369, -2.7064, -2.6776, -2.6503, -2.6243,
         -2.5990, -2.4857, -2.3887, -2.3031, -2.2260, -0.8364, -0.7476, -0.6488, -0.5372, -0.4063,
         -0.3773, -0.3473, -0.3156, -0.2825, -0.2477, -0.2109, -0.1722, -0.1307, -0.0865, -0.0390,
         0.0119,  0.0685,  0.1309,  0.2019,  0.2832,  0.3788,  0.4972,  0.6595,  0.9215,  1.4687},
        {-4.2748, -3.7604, -3.5208, -3.3747, -3.2665, -3.1812, -3.1099, -3.0479, -2.9931, -2.9443,
         -2.9002, -2.8592, -2.8215, -2.7860, -2.7528, -2.7217, -2.6925, -2.6644, -2.6377, -2.6120,
         -2.5875, -2.4774, -2.3830, -2.2992, -2.2236, -0.8450, -0.7573, -0.6588, -0.5477, -0.4181,
         -0.3893, -0.3593, -0.3283, -0.2951, -0.2602, -0.2240, -0.1854, -0.1451, -0.1011, -0.0544,
         -0.0032, 0.0532,  0.1146,  0.1844,  0.2649,  0.3600,  0.4805,  0.6393,  0.8977,  1.4358},
        {-4.2214, -3.7298, -3.4980, -3.3565, -3.2505, -3.1667, -3.0962, -3.0355, -2.9816, -2.9334,
         -2.8897, -2.8497, -2.8123, -2.7776, -2.7450, -2.7141, -2.6846, -2.6571, -2.6305, -2.6054,
         -2.5811, -2.4721, -2.3782, -2.2956, -2.2205, -0.8493, -0.7611, -0.6633, -0.5517, -0.4222,
         -0.3936, -0.3634, -0.3319, -0.2997, -0.2652, -0.2287, -0.1900, -0.1487, -0.1047, -0.0575,
         -0.0063, 0.0498,  0.1111,  0.1809,  0.2608,  0.3551,  0.4735,  0.6323,  0.8853,  1.4156},
        {-4.1862, -3.7032, -3.4774, -3.3387, -3.2348, -3.1526, -3.0834, -3.0241, -2.9716, -2.9242,
         -2.8812, -2.8416, -2.8049, -2.7705, -2.7382, -2.7077, -2.6791, -2.6519, -2.6256, -2.6008,
         -2.5769, -2.4694, -2.3770, -2.2952, -2.2209, -0.8553, -0.7679, -0.6700, -0.5592, -0.4306,
         -0.4022, -0.3720, -0.3407, -0.3078, -0.2734, -0.2372, -0.1986, -0.1576, -0.1141, -0.0671,
         -0.0164, 0.0392,  0.1012,  0.1707,  0.2508,  0.3451,  0.4634,  0.6217,  0.8745,  1.4054},
        {-4.1587, -3.6859, -3.4616, -3.3261, -3.2248, -3.1442, -3.0760, -3.0177, -2.9651, -2.9186,
         -2.8760, -2.8371, -2.8006, -2.7668, -2.7351, -2.7047, -2.6761, -2.6489, -2.6229, -2.5982,
         -2.5744, -2.4671, -2.3750, -2.2935, -2.2194, -0.8562, -0.7686, -0.6711, -0.5604, -0.4311,
         -0.4026, -0.3727, -0.3417, -0.3091, -0.2748, -0.2384, -0.2003, -0.1599, -0.1163, -0.0698,
         -0.0191, 0.0361,  0.0972,  0.1669,  0.2475,  0.3430,  0.4603,  0.6176,  0.8710,  1.3933},
        {-4.1353, -3.6751, -3.4561, -3.3198, -3.2183, -3.1371, -3.0700, -3.0116, -2.9595, -2.9135,
         -2.8708, -2.8322, -2.7961, -2.7625, -2.7308, -2.7010, -2.6729, -2.6461, -2.6207, -2.5959,
         -2.5722, -2.4658, -2.3743, -2.2929, -2.2193, -0.8597, -0.7726, -0.6748, -0.5639, -0.4350,
         -0.4061, -0.3758, -0.3446, -0.3122, -0.2776, -0.2413, -0.2030, -0.1622, -0.1188, -0.0721,
         -0.0210, 0.0351,  0.0967,  0.1661,  0.2454,  0.3405,  0.4578,  0.6164,  0.8683,  1.3894},
        {-4.1168, -3.6611, -3.4423, -3.3084, -3.2097, -3.1314, -3.0651, -3.0073, -2.9562, -2.9099,
         -2.8680, -2.8293, -2.7931, -2.7599, -2.7286, -2.6988, -2.6708, -2.6440, -2.6183, -2.5937,
         -2.5702, -2.4647, -2.3736, -2.2928, -2.2195, -0.8623, -0.7747, -0.6769, -0.5663, -0.4371,
         -0.4080, -0.3779, -0.3468, -0.3141, -0.2797, -0.2434, -0.2050, -0.1647, -0.1213, -0.0744,
         -0.0236, 0.0319,  0.0930,  0.1624,  0.2417,  0.3363,  0.4534,  0.6111,  0.8627,  1.3812},
        {-4.0982, -3.6539, -3.4378, -3.3035, -3.2051, -3.1266, -3.0606, -3.0035, -2.9529, -2.9066,
         -2.8648, -2.8258, -2.7902, -2.7569, -2.7259, -2.6963, -2.6686, -2.6420, -2.6166, -2.5923,
         -2.5686, -2.4625, -2.3718, -2.2912, -2.2182, -0.8630, -0.7754, -0.6780, -0.5669, -0.4380,
         -0.4090, -0.3793, -0.3482, -0.3158, -0.2813, -0.2452, -0.2068, -0.1662, -0.1226, -0.0757,
         -0.0250, 0.0302,  0.0906,  0.1606,  0.2396,  0.3339,  0.4504,  0.6087,  0.8628,  1.3790},
        {-4.0932, -3.6446, -3.4307, -3.2987, -3.2005, -3.1217, -3.0563, -2.9990, -2.9483, -2.9028,
         -2.8610, -2.8227, -2.7875, -2.7544, -2.7231, -2.6940, -2.6663, -2.6395, -2.6142, -2.5899,
         -2.5666, -2.4615, -2.3713, -2.2904, -2.2174, -0.8630, -0.7756, -0.6782, -0.5669, -0.4378,
         -0.4094, -0.3796, -0.3481, -0.3153, -0.2814, -0.2455, -0.2073, -0.1672, -0.1238, -0.0778,
         -0.0275, 0.0276,  0.0898,  0.1593,  0.2395,  0.3342,  0.4515,  0.6093,  0.8588,  1.3761}};

    const auto& cv_tbl = is_ard ? kCvArd : kCvAr;
    const f64 td = as<f64>(t_len);
    usize r0 = 0u;
    while (r0 + 1u < 14u && kSampSizes[r0 + 1u] < td) ++r0;
    const f64 t_frac = (td <= kSampSizes[0])
                           ? 0.0
                           : (td >= kSampSizes[14]
                                  ? 1.0
                                  : (td - kSampSizes[r0]) / (kSampSizes[r0 + 1u] - kSampSizes[r0]));
    f64 row_t[50]{};
    for (usize c = 0u; c < 50u; ++c) {
        row_t[c] = (1.0 - t_frac) * cv_tbl[r0][c] + t_frac * cv_tbl[r0 + 1u][c];
    }

    usize c0 = 0u;
    while (c0 + 1u < 49u && kSigLevels[c0 + 1u] < alpha) ++c0;
    const f64 a_frac = (alpha <= kSigLevels[0])
                           ? 0.0
                           : (alpha >= kSigLevels[49]
                                  ? 1.0
                                  : (alpha - kSigLevels[c0]) / (kSigLevels[c0 + 1u] - kSigLevels[c0]));
    const f64 c_value = (1.0 - a_frac) * row_t[c0] + a_frac * row_t[c0 + 1u];

    f64 p_value = 0.999;
    if (test_stat <= row_t[0]) {
        p_value = kSigLevels[0];
    } else if (test_stat >= row_t[49]) {
        p_value = kSigLevels[49];
    } else {
        for (usize c = 0u; c < 49u; ++c) {
            if (test_stat >= row_t[c] && test_stat <= row_t[c + 1u]) {
                const f64 frac = (test_stat - row_t[c]) / (row_t[c + 1u] - row_t[c]);
                p_value = (1.0 - frac) * kSigLevels[c] + frac * kSigLevels[c + 1u];
                break;
            }
        }
    }

    AdfTestResult res{};
    res.h = (test_stat < c_value);
    res.p = p_value;
    res.stat = test_stat;
    res.cval = c_value;
    return res;
}

// ============================================================================
// 2. Nonlinear Regression (LM, Parameter CI, Prediction Delta)
// ============================================================================

Error nlinfit_lm(ArrayRef<f64> y, ArrayRef<f64> beta0,
                 FunctionRef<void(ArrayRef<f64>, MutArrayRef<f64>)> eval_model,
                 MutArrayRef<f64> out_beta, MutArrayRef<f64> out_resid, MutMatRef<f64> out_j,
                 MutMatRef<f64> out_covb, f64& out_mse, Allocator* alloc) {
    const usize n = y.size();
    const usize p = beta0.size();
    if (n == 0u || p == 0u || !eval_model || mul_overflows(n, p) || mul_overflows(p, p)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (out_beta.size() != p || out_resid.size() != n || out_j.rows() != n || out_j.cols() != p ||
        out_covb.rows() != p || out_covb.cols() != p) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> beta(beta0, sa);
    Array<f64> yhat(n, 0.0, sa);
    auto compute_r = [&](ArrayRef<f64> b) {
        eval_model(b, yhat.as_mut_ref());
        Array<f64> r(n, 0.0, sa);
        for (usize i = 0u; i < n; ++i) r[i] = y[i] - yhat[i];
        return r;
    };

    Array<f64> rv = compute_r(beta.as_ref());
    f64 sse = linalg::blas::dot(n, rv.data(), rv.data());

    f64 lambda = 1e-3;
    constexpr i32 kMaxIter = 200;
    constexpr f64 kTolFun = 1e-10;
    constexpr f64 kTolX = 1e-10;

    Array<f64> j_mat(n * p, 0.0, sa);
    Array<f64> beta_new(p, 0.0, sa);

    for (i32 iter = 0; iter < kMaxIter; ++iter) {
        numerical_jacobian(eval_model, beta.as_ref(), n, p, j_mat.data(), sa);
        Array<f64> dbeta = lm_step(j_mat.data(), n, p, rv.data(), lambda, sa);

        for (usize i = 0u; i < p; ++i) beta_new[i] = beta[i] + dbeta[i];
        const f64 step_norm2 = linalg::blas::dot(p, dbeta.data(), dbeta.data());
        const f64 beta_norm2 = linalg::blas::dot(p, beta_new.data(), beta_new.data());

        Array<f64> r_new = compute_r(beta_new.as_ref());
        const f64 sse_new = linalg::blas::dot(n, r_new.data(), r_new.data());

        if (sse_new < sse) {
            const f64 rel = keel::sqrt(step_norm2) / (keel::sqrt(beta_norm2) + 1e-12);
            const f64 rel_f = (sse - sse_new) / (sse + 1e-12);
            beta = keel::move(beta_new);
            beta_new.resize(p, 0.0);
            rv = keel::move(r_new);
            sse = sse_new;
            lambda *= 0.1;
            if (rel < kTolX || rel_f < kTolFun) break;
        } else {
            lambda *= 10.0;
            if (lambda > 1e16) break;
        }
    }

    numerical_jacobian(eval_model, beta.as_ref(), n, p, out_j.data(), sa);
    out_mse = (n > p) ? (sse / as<f64>(n - p)) : sse;
    if (inv_jtj(out_j.data(), n, p, out_covb.data(), sa)) {
        linalg::blas::scal(p * p, out_mse, out_covb.data());
    }
    for (usize i = 0u; i < p; ++i) out_beta[i] = beta[i];
    for (usize i = 0u; i < n; ++i) out_resid[i] = rv[i];
    return Error::ok();
}

Error nlparci_compute(ArrayRef<f64> beta, ArrayRef<f64> resid, MatRef<f64> j_or_cov, bool is_cov,
                      f64 alpha, MutMatRef<f64> out_ci, Allocator* alloc) {
    const usize p = beta.size();
    const usize n_all = resid.size();
    if (p == 0u || n_all == 0u || !(alpha > 0.0 && alpha < 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (out_ci.rows() != p || out_ci.cols() != 2u) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (is_cov) {
        if (j_or_cov.rows() != p || j_or_cov.cols() != p) return Error{ErrorCode::InvalidArgument};
    } else {
        if (j_or_cov.rows() != n_all || j_or_cov.cols() != p) {
            return Error{ErrorCode::InvalidArgument};
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<usize> keep(sa);
    keep.reserve(n_all);
    for (usize i = 0u; i < n_all; ++i) {
        if (!is_nan(resid[i])) keep.push_back(i);
    }
    const usize n = keep.size();
    if (n <= p || mul_overflows(n, p) || mul_overflows(p, p)) {
        return Error{ErrorCode::InvalidArgument};
    }

    const f64 tcrit = t_inv(1.0 - alpha / 2.0, as<f64>(n - p));
    Array<f64> se(p, 0.0, sa);
    if (is_cov) {
        for (usize j = 0u; j < p; ++j) se[j] = keel::sqrt(j_or_cov(j, j));
    } else {
        Array<f64> rc(n, 0.0, sa);
        Array<f64> jc(n * p, 0.0, sa);
        for (usize k = 0u; k < n; ++k) {
            const usize rk = keep[k];
            rc[k] = resid[rk];
            for (usize j = 0u; j < p; ++j) jc[k + j * n] = j_or_cov(rk, j);
        }
        const f64 sse = linalg::blas::dot(n, rc.data(), rc.data());
        const f64 mse = sse / as<f64>(n - p);
        Array<f64> inv_m(p * p, 0.0, sa);
        keel::discard(inv_jtj(jc.data(), n, p, inv_m.data(), sa));
        for (usize j = 0u; j < p; ++j) se[j] = keel::sqrt(mse * inv_m[j + j * p]);
    }

    for (usize j = 0u; j < p; ++j) {
        const f64 d = tcrit * se[j];
        out_ci(j, 0u) = beta[j] - d;
        out_ci(j, 1u) = beta[j] + d;
    }
    return Error::ok();
}

Error nlpredci_delta_ex(MatRef<f64> j_or_cov, bool is_cov, MatRef<f64> j_query, ArrayRef<f64> resid,
                         f64 alpha, bool obs_pred, bool simultaneous, MutArrayRef<f64> out_delta,
                         Allocator* alloc) {
    const usize n_all = resid.size();
    const usize p = j_query.cols();
    const usize m = j_query.rows();
    if (n_all == 0u || p == 0u || j_query.cols() != p || out_delta.size() != m ||
        !(alpha > 0.0 && alpha < 1.0) || mul_overflows(p, p) || mul_overflows(m, p)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (is_cov) {
        if (j_or_cov.rows() != p || j_or_cov.cols() != p) return Error{ErrorCode::InvalidArgument};
    } else {
        if (j_or_cov.rows() != n_all || j_or_cov.cols() != p) return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<usize> keep(sa);
    keep.reserve(n_all);
    for (usize i = 0u; i < n_all; ++i) {
        if (!is_nan(resid[i])) keep.push_back(i);
    }
    const usize n = keep.size();
    if (n <= p || mul_overflows(n, p)) return Error{ErrorCode::InvalidArgument};
    if (m == 0u) return Error::ok();

    Array<f64> rc(n, 0.0, sa);
    for (usize k = 0u; k < n; ++k) rc[k] = resid[keep[k]];
    const f64 sse = linalg::blas::dot(n, rc.data(), rc.data());
    const f64 dfe = as<f64>(n - p);
    const f64 mse = sse / dfe;

    Array<f64> covb(p * p, 0.0, sa);
    if (is_cov) {
        for (usize j = 0u; j < p; ++j) {
            for (usize i = 0u; i < p; ++i) covb[i + j * p] = j_or_cov(i, j);
        }
    } else {
        Array<f64> jc(n * p, 0.0, sa);
        for (usize k = 0u; k < n; ++k) {
            const usize rk = keep[k];
            for (usize j = 0u; j < p; ++j) jc[k + j * n] = j_or_cov(rk, j);
        }
        keel::discard(inv_jtj(jc.data(), n, p, covb.data(), sa));
        linalg::blas::scal(p * p, mse, covb.data());
    }

    Array<f64> jq_cov(m * p, 0.0, sa);
    linalg::blas::gemm(linalg::MatrixTranspose::NoTrans, linalg::MatrixTranspose::NoTrans, m, p, p,
                       1.0, j_query.data(), m, covb.data(), p, 0.0, jq_cov.data(), m);

    const f64 pf = as<f64>(obs_pred ? (p + 1u) : p);
    const f64 crit = simultaneous ? keel::sqrt(pf * f_inv(1.0 - alpha, pf, dfe))
                                  : t_inv(1.0 - 0.5 * alpha, dfe);
    for (usize i = 0u; i < m; ++i) {
        f64 var = obs_pred ? mse : 0.0;
        for (usize a = 0u; a < p; ++a) var += jq_cov[a * m + i] * j_query(i, a);
        out_delta[i] = crit * keel::sqrt(max(0.0, var));
    }
    return Error::ok();
}

Error nlpredci_delta(MatRef<f64> j_fit, MatRef<f64> j_query, ArrayRef<f64> resid, f64 alpha,
                     MutArrayRef<f64> out_delta, Allocator* alloc) {
    return nlpredci_delta_ex(j_fit, false, j_query, resid, alpha, false, false, out_delta, alloc);
}

// ============================================================================
// 3. Linear Regression OLS & Batch Prediction
// ============================================================================

Result<FitLmOut> fitlm_ols(MatRef<f64> x_no_intercept, ArrayRef<f64> y, Allocator* alloc) {
    const usize n = y.size();
    const usize p = x_no_intercept.cols();
    if ((p > 0u && x_no_intercept.rows() != n) ||
        (p == 0u && !x_no_intercept.empty() && x_no_intercept.rows() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }

    const usize k = p + 1u;
    const usize w = 2u * k + 1u;
    if (mul_overflows(k, w)) return Error{ErrorCode::InvalidArgument};

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> xtx(k * k, 0.0, sa);
    Array<f64> xty(k, 0.0, sa);
    for (usize i = 0u; i < n; ++i) {
        const f64 yi = y[i];
        if (!is_finite(yi)) continue;
        bool ok = true;
        for (usize j = 0u; j < p; ++j) {
            if (!is_finite(x_no_intercept(i, j))) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        for (usize r = 0u; r < k; ++r) {
            const f64 xr = (r == 0u) ? 1.0 : x_no_intercept(i, r - 1u);
            xty[r] += xr * yi;
            for (usize c = 0u; c < k; ++c) {
                const f64 xc = (c == 0u) ? 1.0 : x_no_intercept(i, c - 1u);
                xtx[r * k + c] += xr * xc;
            }
        }
    }

    Array<f64> aug(k * w, 0.0, sa);
    for (usize r = 0u; r < k; ++r) {
        for (usize c = 0u; c < k; ++c) aug[r * w + c] = xtx[r * k + c];
        aug[r * w + (k + r)] = 1.0;
        aug[r * w + 2u * k] = xty[r];
    }
    for (usize piv_col = 0u; piv_col < k; ++piv_col) {
        usize piv = piv_col;
        f64 max_a = keel::abs(aug[piv_col * w + piv_col]);
        for (usize r = piv_col + 1u; r < k; ++r) {
            const f64 a = keel::abs(aug[r * w + piv_col]);
            if (a > max_a) {
                max_a = a;
                piv = r;
            }
        }
        if (piv != piv_col) {
            for (usize c = 0u; c < w; ++c) swap(aug[piv_col * w + c], aug[piv * w + c]);
        }
        const f64 diag = aug[piv_col * w + piv_col];
        if (keel::abs(diag) < 1e-15) continue;
        for (usize c = piv_col; c < w; ++c) aug[piv_col * w + c] /= diag;
        for (usize r = 0u; r < k; ++r) {
            if (r == piv_col) continue;
            const f64 f = aug[r * w + piv_col];
            if (f == 0.0) continue;
            for (usize c = piv_col; c < w; ++c) aug[r * w + c] -= f * aug[piv_col * w + c];
        }
    }

    FitLmOut out(alloc);
    out.beta.assign(k, 0.0);
    out.se.assign(k, 0.0);
    out.tstat.assign(k, 0.0);
    out.pval.assign(k, 0.0);
    out.fitted.assign(n, 0.0);
    out.resid.assign(n, 0.0);

    Array<f64> inv_diag(k, 0.0, sa);
    for (usize r = 0u; r < k; ++r) {
        out.beta[r] = aug[r * w + 2u * k];
        inv_diag[r] = max(0.0, aug[r * w + k + r]);
    }

    f64 y_sum = 0.0;
    for (usize i = 0u; i < n; ++i) y_sum += y[i];
    const f64 y_mean = (n > 0u) ? (y_sum / as<f64>(n)) : 0.0;

    f64 sse = 0.0;
    f64 sst = 0.0;
    for (usize i = 0u; i < n; ++i) {
        f64 yh = out.beta[0];
        for (usize j = 0u; j < p; ++j) yh += out.beta[j + 1u] * x_no_intercept(i, j);
        const f64 ri = y[i] - yh;
        out.fitted[i] = yh;
        out.resid[i] = ri;
        sse += ri * ri;
        const f64 dy = y[i] - y_mean;
        sst += dy * dy;
    }

    const f64 dfe = (n > k) ? as<f64>(n - k) : 1.0;
    const f64 mse = sse / dfe;
    const f64 r2_ord = (sst > 0.0) ? (1.0 - sse / sst) : 1.0;
    const f64 r2_adj = (sst > 0.0 && n > k && n > 1u)
                           ? (1.0 - (sse / dfe) / (sst / as<f64>(n - 1u)))
                           : r2_ord;

    out.mse = mse;
    out.dfe = dfe;
    out.r2_ord = r2_ord;
    out.r2_adj = r2_adj;

    const f64 inv_sqrt2 = keel::kInvSqrt2;
    for (usize r = 0u; r < k; ++r) {
        const f64 se = keel::sqrt(mse * inv_diag[r]);
        const f64 ts = (se > 0.0) ? (out.beta[r] / se) : 0.0;
        const f64 pv = keel::erfc(keel::abs(ts) * inv_sqrt2);
        out.se[r] = se;
        out.tstat[r] = ts;
        out.pval[r] = pv;
    }
    return out;
}

void predict_linear_batch(MatRef<f64> x, ArrayRef<f64> beta_with_intercept,
                          MutArrayRef<f64> out_y) noexcept {
    const usize m = x.rows();
    const usize xc = x.cols();
    if (out_y.size() < m) return;
    const usize k = beta_with_intercept.size();
    const usize p = (k > 0u) ? (k - 1u) : 0u;
    const f64 b0 = (k > 0u) ? beta_with_intercept[0] : 0.0;
    for (usize i = 0u; i < m; ++i) {
        f64 s = b0;
        for (usize j = 0u; j < p && j < xc; ++j) s += beta_with_intercept[j + 1u] * x(i, j);
        out_y[i] = s;
    }
}

// ============================================================================
// 4. Nelder-Mead MLE & Finite-Difference Hessian Wald CIs
// ============================================================================

Error mle_nelder_mead(ArrayRef<f64> p0, ArrayRef<f64> lb, ArrayRef<f64> ub,
                      FunctionRef<f64(ArrayRef<f64>)> eval_nll, f64 alpha,
                      MutArrayRef<f64> out_phat, MutMatRef<f64> out_pci, bool compute_ci,
                      Allocator* alloc) {
    const usize k_dim = p0.size();
    if (k_dim == 0u || lb.size() != k_dim || ub.size() != k_dim || !eval_nll ||
        out_phat.size() < k_dim || mul_overflows(k_dim, k_dim)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (compute_ci &&
        (out_pci.rows() != 2u || out_pci.cols() != k_dim || !(alpha > 0.0 && alpha < 1.0))) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    constexpr f64 kBigPen = 1e100;
    auto eval_bounded = [&](ArrayRef<f64> theta) -> f64 {
        for (usize k = 0u; k < k_dim; ++k) {
            if (!is_finite(theta[k]) || theta[k] < lb[k] || theta[k] > ub[k]) return kBigPen;
        }
        const f64 v = eval_nll(theta);
        return is_finite(v) ? v : kBigPen;
    };

    const usize n_verts = k_dim + 1u;
    Array<Array<f64>> simplex(sa);
    simplex.reserve(n_verts);
    for (usize v = 0u; v < n_verts; ++v) simplex.push_back(Array<f64>(p0, sa));

    Array<f64> fvals(n_verts, 0.0, sa);
    fvals[0] = eval_bounded(simplex[0].as_ref());
    for (usize k = 0u; k < k_dim; ++k) {
        f64 step = (keel::abs(p0[k]) > 1e-4) ? (0.05 * keel::abs(p0[k])) : 0.00025;
        if (p0[k] + step > ub[k]) step = -step;
        simplex[k + 1u][k] += step;
        fvals[k + 1u] = eval_bounded(simplex[k + 1u].as_ref());
    }

    const usize max_iter = 1000u * k_dim;
    Array<usize> ord(n_verts, 0u, sa);
    Array<f64> centroid(k_dim, 0.0, sa);
    Array<f64> xr(k_dim, 0.0, sa);
    Array<f64> xe(k_dim, 0.0, sa);
    Array<f64> xc(k_dim, 0.0, sa);

    for (usize iter = 0u; iter < max_iter; ++iter) {
        for (usize i = 0u; i < n_verts; ++i) ord[i] = i;
        keel::sort(ord.begin(), ord.end(),
                   [&](usize a, usize b) noexcept { return fvals[a] < fvals[b]; });

        const f64 fspan = keel::abs(fvals[ord[k_dim]] - fvals[ord[0]]);
        f64 xspan = 0.0;
        for (usize i = 1u; i <= k_dim; ++i) {
            for (usize k = 0u; k < k_dim; ++k) {
                xspan = max(xspan, keel::abs(simplex[ord[i]][k] - simplex[ord[0]][k]));
            }
        }
        if (fspan < 1e-11 && xspan < 1e-9) break;

        for (usize k = 0u; k < k_dim; ++k) centroid[k] = 0.0;
        for (usize i = 0u; i < k_dim; ++i) {
            for (usize k = 0u; k < k_dim; ++k) {
                centroid[k] += simplex[ord[i]][k] / as<f64>(k_dim);
            }
        }

        const Array<f64>& worst = simplex[ord[k_dim]];
        for (usize k = 0u; k < k_dim; ++k) xr[k] = centroid[k] + (centroid[k] - worst[k]);
        const f64 fr = eval_bounded(xr.as_ref());

        if (fr < fvals[ord[0]]) {
            for (usize k = 0u; k < k_dim; ++k) xe[k] = centroid[k] + 2.0 * (xr[k] - centroid[k]);
            const f64 fe = eval_bounded(xe.as_ref());
            if (fe < fr) {
                simplex[ord[k_dim]].assign(xe.as_ref());
                fvals[ord[k_dim]] = fe;
            } else {
                simplex[ord[k_dim]].assign(xr.as_ref());
                fvals[ord[k_dim]] = fr;
            }
        } else if (fr < fvals[ord[k_dim - 1u]]) {
            simplex[ord[k_dim]].assign(xr.as_ref());
            fvals[ord[k_dim]] = fr;
        } else {
            const bool outside = (fr < fvals[ord[k_dim]]);
            for (usize k = 0u; k < k_dim; ++k) {
                xc[k] = centroid[k] + 0.5 * ((outside ? xr[k] : worst[k]) - centroid[k]);
            }
            const f64 fc = eval_bounded(xc.as_ref());
            if (fc <= (outside ? fr : fvals[ord[k_dim]])) {
                simplex[ord[k_dim]].assign(xc.as_ref());
                fvals[ord[k_dim]] = fc;
            } else {
                for (usize i = 1u; i <= k_dim; ++i) {
                    for (usize k = 0u; k < k_dim; ++k) {
                        simplex[ord[i]][k] =
                            simplex[ord[0]][k] + 0.5 * (simplex[ord[i]][k] - simplex[ord[0]][k]);
                    }
                    fvals[ord[i]] = eval_bounded(simplex[ord[i]].as_ref());
                }
            }
        }
    }

    usize best_idx = 0u;
    for (usize i = 1u; i < n_verts; ++i) {
        if (fvals[i] < fvals[best_idx]) best_idx = i;
    }
    const Array<f64>& phat = simplex[best_idx];
    for (usize k = 0u; k < k_dim; ++k) out_phat[k] = phat[k];

    if (!compute_ci) return Error::ok();

    const f64 f0 = fvals[best_idx];
    Array<f64> h_step(k_dim, 0.0, sa);
    for (usize k = 0u; k < k_dim; ++k) h_step[k] = max(1e-5, 1e-4 * keel::abs(phat[k]));

    Array<f64> h_mat(k_dim * k_dim, 0.0, sa);
    Array<f64> tp(k_dim, 0.0, sa);
    Array<f64> tm(k_dim, 0.0, sa);
    Array<f64> tpp(k_dim, 0.0, sa);
    Array<f64> tpm(k_dim, 0.0, sa);
    Array<f64> tmp(k_dim, 0.0, sa);
    Array<f64> tmm(k_dim, 0.0, sa);

    for (usize i = 0u; i < k_dim; ++i) {
        tp.assign(phat.as_ref());
        tm.assign(phat.as_ref());
        tp[i] += h_step[i];
        tm[i] -= h_step[i];
        const f64 fp = eval_bounded(tp.as_ref());
        const f64 fm = eval_bounded(tm.as_ref());
        h_mat[i + i * k_dim] = (fp - 2.0 * f0 + fm) / (h_step[i] * h_step[i]);
        for (usize j = i + 1u; j < k_dim; ++j) {
            tpp.assign(phat.as_ref());
            tpm.assign(phat.as_ref());
            tmp.assign(phat.as_ref());
            tmm.assign(phat.as_ref());
            tpp[i] += h_step[i];
            tpp[j] += h_step[j];
            tpm[i] += h_step[i];
            tpm[j] -= h_step[j];
            tmp[i] -= h_step[i];
            tmp[j] += h_step[j];
            tmm[i] -= h_step[i];
            tmm[j] -= h_step[j];
            const f64 hij = (eval_bounded(tpp.as_ref()) - eval_bounded(tpm.as_ref()) -
                             eval_bounded(tmp.as_ref()) + eval_bounded(tmm.as_ref())) /
                            (4.0 * h_step[i] * h_step[j]);
            h_mat[i + j * k_dim] = hij;
            h_mat[j + i * k_dim] = hij;
        }
    }

    Array<f64> h_inv(k_dim * k_dim, 0.0, sa);
    bool inv_ok = linalg::inv(MatRef<f64>(h_mat.as_ref(), k_dim, k_dim),
                              MutMatRef<f64>(h_inv.as_mut_ref(), k_dim, k_dim), sa)
                      .is_ok();
    if (!inv_ok) {
        inv_ok = gauss_jordan_inv_col(h_mat.data(), k_dim, h_inv.data(), sa);
    }

    const f64 z_crit = keel::sqrt(chi2_inv(1.0 - alpha, 1.0));
    for (usize k = 0u; k < k_dim; ++k) {
        const f64 var_k = inv_ok ? h_inv[k + k * k_dim]
                                 : (h_mat[k + k * k_dim] > 0.0 ? (1.0 / h_mat[k + k * k_dim])
                                                              : keel::kNaN);
        const f64 se = (var_k > 0.0) ? keel::sqrt(var_k) : keel::kNaN;
        out_pci(0u, k) = phat[k] - z_crit * se;
        out_pci(1u, k) = phat[k] + z_crit * se;
    }
    return Error::ok();
}

// ============================================================================
// 5-6. Complex Variance/Median, Quantile & Mode
// ============================================================================

f64 complex_variance_1d(ArrayRef<c64> slice, i32 norm_flag, bool omit_nan) noexcept {
    return complex_variance_mean_impl<c64>(slice, norm_flag, omit_nan, nullptr);
}

f64 complex_variance_mean_1d(ArrayRef<c64> slice, i32 norm_flag, bool omit_nan,
                             c64* out_mean) noexcept {
    return complex_variance_mean_impl<c64>(slice, norm_flag, omit_nan, out_mean);
}

f32 complex_variance_mean_1d_c32(ArrayRef<c32> slice, i32 norm_flag, bool omit_nan,
                                 c32* out_mean) noexcept {
    return complex_variance_mean_impl<c32>(slice, norm_flag, omit_nan, out_mean);
}

c64 complex_median_1d(ArrayRef<c64> slice, Allocator* alloc) noexcept {
    const usize n = slice.size();
    if (n == 0u) return c64(keel::kNaN, keel::kNaN);
    for (usize i = 0u; i < n; ++i) {
        if (is_complex_nan(slice[i])) return c64(keel::kNaN, keel::kNaN);
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<c64> s(slice, scratch.allocator());
    keel::sort(s.begin(), s.end(), [](const c64& a, const c64& b) noexcept {
        const f64 aa = keel::abs(a);
        const f64 ab = keel::abs(b);
        if (aa != ab) return aa < ab;
        return keel::arg(a) < keel::arg(b);
    });
    if ((n & 1u) != 0u) return s[n / 2u];
    return 0.5 * (s[n / 2u - 1u] + s[n / 2u]);
}

Error quantile_1d(ArrayRef<f64> slice, ArrayRef<f64> probs, i32 method, MutArrayRef<f64> out_q,
                  Allocator* alloc) {
    if (probs.empty() || out_q.size() < probs.size() || method < 0 || method > 3) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0u; i < probs.size(); ++i) {
        if (!(probs[i] >= 0.0 && probs[i] <= 1.0)) return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> sorted(scratch.allocator());
    sorted.reserve(slice.size());
    for (usize i = 0u; i < slice.size(); ++i) {
        if (!is_nan(slice[i])) sorted.push_back(slice[i]);
    }
    keel::sort(sorted.begin(), sorted.end());
    for (usize i = 0u; i < probs.size(); ++i) {
        out_q[i] = quantile_from_sorted_slice(sorted.data(), sorted.size(), probs[i], method);
    }
    return Error::ok();
}

Error mode_1d(ArrayRef<f64> slice, f64& out_val, f64& out_freq, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> buf(scratch.allocator());
    buf.reserve(slice.size());
    for (usize i = 0u; i < slice.size(); ++i) {
        if (!is_nan(slice[i])) buf.push_back(slice[i]);
    }
    const usize k = buf.size();
    if (k == 0u) {
        out_val = keel::kNaN;
        out_freq = 0.0;
        return Error::ok();
    }
    keel::sort(buf.begin(), buf.end());
    f64 best_val = buf[0];
    usize best_count = 1u;
    f64 cur_val = buf[0];
    usize cur_count = 1u;
    for (usize i = 1u; i < k; ++i) {
        if (buf[i] == cur_val) {
            ++cur_count;
        } else {
            if (cur_count > best_count) {
                best_count = cur_count;
                best_val = cur_val;
            }
            cur_val = buf[i];
            cur_count = 1u;
        }
    }
    if (cur_count > best_count) {
        best_count = cur_count;
        best_val = cur_val;
    }
    out_val = best_val;
    out_freq = as<f64>(best_count);
    return Error::ok();
}

// ============================================================================
// 7. Weighted / NaN-Policy Correlation Matrix (Pearson, Kendall, Spearman)
// ============================================================================

Error corr_weighted_matrix(MatRef<f64> x, MatRef<f64> y, bool same_xy, ArrayRef<f64> weights,
                           i32 kind, i32 rows_mode, MutMatRef<f64> out_r, MutMatRef<f64> out_p,
                           i32 tail, Allocator* alloc) {
    const usize n = x.rows();
    const usize p1 = x.cols();
    const usize p2 = same_xy ? p1 : y.cols();
    if (!same_xy && y.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (kind < 0 || kind > 2 || rows_mode < 0 || rows_mode > 2 || tail < 0 || tail > 2) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (out_r.rows() != p1 || out_r.cols() != p2) return Error{ErrorCode::InvalidArgument};
    const bool want_p = !out_p.empty();
    if (want_p && (out_p.rows() != p1 || out_p.cols() != p2)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool weighted = !weights.empty();
    if (weighted) {
        if (weights.size() != n) return Error{ErrorCode::InvalidArgument};
        for (usize k = 0u; k < n; ++k) {
            if (!(weights[k] >= 0.0) || !is_finite(weights[k])) {
                return Error{ErrorCode::InvalidArgument};
            }
        }
    }
    if (p1 == 0u || p2 == 0u) return Error::ok();

    const CorrTail tail_enum = (tail == 1) ? CorrTail::Right
                                           : ((tail == 2) ? CorrTail::Left : CorrTail::Both);

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    // Filter rows according to rows_mode (0=All, 1=Complete, 2=Pairwise) and weights.
    Array<u8> keep(n, u8{1}, sa);
    bool need_filter = false;
    if (rows_mode == 1) {
        need_filter = true;
        for (usize r = 0u; r < n; ++r) {
            for (usize c = 0u; c < p1 && keep[r] != u8{0}; ++c) {
                if (is_nan(x(r, c))) keep[r] = u8{0};
            }
            if (!same_xy) {
                for (usize c = 0u; c < p2 && keep[r] != u8{0}; ++c) {
                    if (is_nan(y(r, c))) keep[r] = u8{0};
                }
            }
            if (weighted && keep[r] != u8{0} && !(weights[r] > 0.0)) keep[r] = u8{0};
        }
    } else if (weighted) {
        need_filter = true;
        for (usize r = 0u; r < n; ++r) {
            if (rows_mode == 0 ? (weights[r] == 0.0) : !(weights[r] > 0.0)) keep[r] = u8{0};
        }
    }

    Array<f64> xe_buf(sa);
    Array<f64> ye_buf(sa);
    Array<f64> we_buf(sa);
    MatRef<f64> xe = x;
    MatRef<f64> ye = same_xy ? x : y;
    ArrayRef<f64> we = weights;

    if (need_filter) {
        usize m = 0u;
        for (usize r = 0u; r < n; ++r) {
            if (keep[r] != u8{0}) ++m;
        }
        xe_buf.assign(m * p1, 0.0);
        for (usize c = 0u; c < p1; ++c) {
            for (usize r = 0u, w = 0u; r < n; ++r) {
                if (keep[r] != u8{0}) xe_buf[w++ + c * m] = x(r, c);
            }
        }
        xe = MatRef<f64>(xe_buf.as_ref(), m, p1);
        if (!same_xy) {
            ye_buf.assign(m * p2, 0.0);
            for (usize c = 0u; c < p2; ++c) {
                for (usize r = 0u, w = 0u; r < n; ++r) {
                    if (keep[r] != u8{0}) ye_buf[w++ + c * m] = y(r, c);
                }
            }
            ye = MatRef<f64>(ye_buf.as_ref(), m, p2);
        } else {
            ye = xe;
        }
        if (weighted) {
            we_buf.assign(m, 0.0);
            for (usize r = 0u, w = 0u; r < n; ++r) {
                if (keep[r] != u8{0}) we_buf[w++] = weights[r];
            }
            we = we_buf.as_ref();
        }
    }

    const usize nn = xe.rows();
    if (nn < 2u) {
        for (usize j = 0u; j < p2; ++j) {
            for (usize i = 0u; i < p1; ++i) {
                out_r(i, j) = keel::kNaN;
                if (want_p) out_p(i, j) = keel::kNaN;
            }
        }
        return Error::ok();
    }

    bool p_done = false;
    bool has_nij = false;
    Array<usize> nij(sa);

    if (rows_mode == 2) {
        // Pairwise deletion
        if (kind == 0) {
            has_nij = true;
            nij.assign(p1 * p2, 0u);
            for (usize i = 0u; i < p1; ++i) {
                const usize j1 = same_xy ? i : p2;
                for (usize j = 0u; j < j1; ++j) {
                    usize m = 0u;
                    f64 sw = 0.0;
                    f64 sai = 0.0;
                    f64 sbj = 0.0;
                    for (usize k = 0u; k < nn; ++k) {
                        const f64 a = xe(k, i);
                        const f64 b = ye(k, j);
                        if (is_nan(a) || is_nan(b)) continue;
                        const f64 w = weighted ? we[k] : 1.0;
                        sw += w;
                        sai += w * a;
                        sbj += w * b;
                        ++m;
                    }
                    nij[i + j * p1] = m;
                    f64 rij = keel::kNaN;
                    if (m >= 1u && sw > 0.0) {
                        const f64 ma = sai / sw;
                        const f64 mb = sbj / sw;
                        f64 sab = 0.0;
                        f64 saa = 0.0;
                        f64 sbb = 0.0;
                        for (usize k = 0u; k < nn; ++k) {
                            const f64 a = xe(k, i);
                            const f64 b = ye(k, j);
                            if (is_nan(a) || is_nan(b)) continue;
                            const f64 w = weighted ? we[k] : 1.0;
                            const f64 da = a - ma;
                            const f64 db = b - mb;
                            sab += w * da * db;
                            saa += w * da * da;
                            sbb += w * db * db;
                        }
                        const f64 den = keel::sqrt(saa * sbb);
                        if (den > 0.0) {
                            rij = sab / den;
                            if (keel::abs(rij) > 1.0) rij /= keel::abs(rij);
                        }
                    }
                    out_r(i, j) = rij;
                }
                if (same_xy) {
                    usize m = 0u;
                    for (usize k = 0u; k < nn; ++k) {
                        if (!is_nan(xe(k, i))) ++m;
                    }
                    nij[i + i * p1] = m;
                    out_r(i, i) = (m >= 1u) ? 1.0 : keel::kNaN;
                }
            }
            if (same_xy) {
                for (usize i = 0u; i < p1; ++i) {
                    for (usize j = 0u; j < i; ++j) {
                        out_r(j, i) = out_r(i, j);
                        nij[j + i * p1] = nij[i + j * p1];
                    }
                }
            }
        } else if (kind == 1) {
            has_nij = true;
            nij.assign(p1 * p2, 0u);
            Array<f64> xa(nn, 0.0, sa);
            Array<f64> yb(nn, 0.0, sa);
            Array<f64> wa(weighted ? nn : 0u, 0.0, sa);
            for (usize i = 0u; i < p1; ++i) {
                const usize j1 = same_xy ? (i + 1u) : p2;
                for (usize j = 0u; j < j1; ++j) {
                    usize m = 0u;
                    for (usize k = 0u; k < nn; ++k) {
                        const f64 a = xe(k, i);
                        const f64 b = ye(k, j);
                        if (!is_nan(a) && !is_nan(b)) {
                            xa[m] = a;
                            yb[m] = b;
                            if (weighted) wa[m] = we[k];
                            ++m;
                        }
                    }
                    nij[i + j * p1] = m;
                    if (m < 2u) {
                        out_r(i, j) = keel::kNaN;
                        continue;
                    }
                    const f64 tau = kendall_tau_b(ArrayRef<f64>(xa.data(), m),
                                                  ArrayRef<f64>(yb.data(), m),
                                                  weighted ? ArrayRef<f64>(wa.data(), m)
                                                           : ArrayRef<f64>{});
                    out_r(i, j) = (same_xy && i == j && !is_nan(tau)) ? 1.0 : tau;
                }
            }
            if (same_xy) {
                for (usize i = 0u; i < p1; ++i) {
                    for (usize j = 0u; j < i; ++j) {
                        out_r(j, i) = out_r(i, j);
                        nij[j + i * p1] = nij[i + j * p1];
                    }
                }
            }
        } else {
            // Pairwise Spearman
            p_done = want_p;
            Array<f64> xa(nn, 0.0, sa);
            Array<f64> yb(nn, 0.0, sa);
            Array<f64> wa(weighted ? nn : 0u, 0.0, sa);
            Array<f64> rx(nn, 0.0, sa);
            Array<f64> ry(nn, 0.0, sa);
            f64 r1_buf[1]{};
            f64 p1_buf[1]{};
            MutMatRef<f64> r1_mat(MutArrayRef<f64>(r1_buf, 1u), 1u, 1u);
            MutMatRef<f64> p1_mat(MutArrayRef<f64>(p1_buf, 1u), 1u, 1u);
            for (usize i = 0u; i < p1; ++i) {
                const usize j1 = same_xy ? (i + 1u) : p2;
                for (usize j = 0u; j < j1; ++j) {
                    usize m = 0u;
                    for (usize k = 0u; k < nn; ++k) {
                        const f64 a = xe(k, i);
                        const f64 b = ye(k, j);
                        if (!is_nan(a) && !is_nan(b)) {
                            xa[m] = a;
                            yb[m] = b;
                            if (weighted) wa[m] = we[k];
                            ++m;
                        }
                    }
                    if (m < 2u) {
                        out_r(i, j) = keel::kNaN;
                        if (want_p) out_p(i, j) = keel::kNaN;
                        continue;
                    }
                    if (weighted) {
                        const ArrayRef<f64> wa_ref(wa.data(), m);
                        keel::discard(weighted_midranks(ArrayRef<f64>(xa.data(), m), wa_ref,
                                                MutArrayRef<f64>(rx.data(), m), sa));
                        const bool same_col = same_xy && (i == j);
                        if (!same_col) {
                            keel::discard(weighted_midranks(ArrayRef<f64>(yb.data(), m), wa_ref,
                                                    MutArrayRef<f64>(ry.data(), m), sa));
                        }
                        const MatRef<f64> rx_m(ArrayRef<f64>(rx.data(), m), m, 1u);
                        const MatRef<f64> ry_m(ArrayRef<f64>(same_col ? rx.data() : ry.data(), m),
                                               m, 1u);
                        pearson_matrix_full(rx_m, ry_m, wa_ref, same_col, r1_mat, sa);
                        out_r(i, j) = r1_buf[0];
                        if (want_p) out_p(i, j) = keel::kNaN;
                    } else {
                        const MatRef<f64> xa_m(ArrayRef<f64>(xa.data(), m), m, 1u);
                        const MatRef<f64> yb_m(ArrayRef<f64>(yb.data(), m), m, 1u);
                        spearman_full_mat(xa_m, yb_m, same_xy && (i == j), tail_enum, want_p,
                                          r1_mat, p1_mat, sa);
                        out_r(i, j) = r1_buf[0];
                        if (want_p) out_p(i, j) = p1_buf[0];
                    }
                }
            }
            if (same_xy) {
                for (usize i = 0u; i < p1; ++i) {
                    for (usize j = 0u; j < i; ++j) {
                        out_r(j, i) = out_r(i, j);
                        if (want_p) out_p(j, i) = out_p(i, j);
                    }
                }
            }
        }
    } else if (kind == 2) {
        // Spearman (All / Complete)
        if (weighted) {
            Array<f64> xr(nn * p1, 0.0, sa);
            for (usize c = 0u; c < p1; ++c) {
                keel::discard(weighted_midranks(ArrayRef<f64>(&xe(0u, c), nn), we,
                                        MutArrayRef<f64>(xr.data() + c * nn, nn), sa));
            }
            Array<f64> yr(sa);
            const f64* yr_ptr = xr.data();
            if (!same_xy) {
                yr.assign(nn * p2, 0.0);
                for (usize c = 0u; c < p2; ++c) {
                    keel::discard(weighted_midranks(ArrayRef<f64>(&ye(0u, c), nn), we,
                                            MutArrayRef<f64>(yr.data() + c * nn, nn), sa));
                }
                yr_ptr = yr.data();
            }
            pearson_matrix_full(MatRef<f64>(xr.as_ref(), nn, p1),
                                MatRef<f64>(ArrayRef<f64>(yr_ptr, nn * p2), nn, p2), we, same_xy,
                                out_r, sa);
        } else {
            spearman_full_mat(xe, ye, same_xy, tail_enum, want_p, out_r, out_p, sa);
            p_done = want_p;
        }
    } else if (kind == 1) {
        // Kendall (All / Complete)
        for (usize j = 0u; j < p2; ++j) {
            for (usize i = 0u; i < p1; ++i) {
                out_r(i, j) = kendall_tau_b(ArrayRef<f64>(&xe(0u, i), nn),
                                            ArrayRef<f64>(&ye(0u, j), nn), we);
            }
        }
    } else {
        // Pearson (All / Complete)
        pearson_matrix_full(xe, ye, we, same_xy, out_r, sa);
    }

    if (want_p && !p_done) {
        if (weighted) {
            for (usize j = 0u; j < p2; ++j) {
                for (usize i = 0u; i < p1; ++i) out_p(i, j) = keel::kNaN;
            }
        } else {
            for (usize j = 0u; j < p2; ++j) {
                for (usize i = 0u; i < p1; ++i) {
                    const f64 rij = out_r(i, j);
                    if (same_xy && i == j) {
                        out_p(i, j) = is_nan(rij) ? keel::kNaN : 1.0;
                        continue;
                    }
                    const usize n_eff = has_nij ? nij[i + j * p1] : nn;
                    if (kind == 0) {
                        out_p(i, j) = corr_pearson_pval(tail_enum, rij, n_eff);
                    } else if (kind == 1 && n_eff <= 100u) {
                        const auto lu = corr_kendall_exact_lu(rij, n_eff, sa);
                        out_p(i, j) =
                            lu.is_ok() ? rank_tail_from_lu(tail_enum, lu->lower, lu->upper) : keel::kNaN;
                    } else {
                        out_p(i, j) = corr_kendall_normal_pval(tail_enum, rij, n_eff);
                    }
                }
            }
        }
    }
    return Error::ok();
}

// ============================================================================
// 8. Sample Autocorrelation, Cross-Correlation & Partial Autocorrelation
// ============================================================================

Error autocorr_1d(ArrayRef<f64> y, usize k_lags, MutArrayRef<f64> out_acf, Allocator* alloc) {
    const usize n = y.size();
    if (n == 0u || out_acf.size() <= k_lags) return Error{ErrorCode::InvalidArgument};

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> yc(n, 0.0, scratch.allocator());
    const f64 m = slice_mean(y.data(), n);
    f64 c0 = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 d = y[i] - m;
        yc[i] = d;
        c0 += d * d;
    }
    c0 /= as<f64>(n);

    for (usize k = 0u; k <= k_lags; ++k) {
        f64 ck = 0.0;
        for (usize t = 0u; t + k < n; ++t) ck += yc[t] * yc[t + k];
        ck /= as<f64>(n);
        out_acf[k] = (c0 != 0.0) ? (ck / c0) : (k == 0u ? 1.0 : 0.0);
    }
    return Error::ok();
}

Error crosscorr_1d(ArrayRef<f64> y1, ArrayRef<f64> y2, usize k_lags, MutArrayRef<f64> out_ccf,
                   Allocator* alloc) {
    const usize n = y1.size();
    if (n == 0u || y2.size() != n || k_lags > (Limits<usize>::kMax - 1u) / 2u ||
        out_ccf.size() < 2u * k_lags + 1u) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> c1(n, 0.0, sa);
    Array<f64> c2(n, 0.0, sa);
    const f64 m1 = slice_mean(y1.data(), n);
    const f64 m2 = slice_mean(y2.data(), n);
    f64 v1 = 0.0;
    f64 v2 = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 d1 = y1[i] - m1;
        const f64 d2 = y2[i] - m2;
        c1[i] = d1;
        c2[i] = d2;
        v1 += d1 * d1;
        v2 += d2 * d2;
    }
    v1 /= as<f64>(n);
    v2 /= as<f64>(n);
    const f64 denom = keel::sqrt(v1 * v2);

    const i64 kl = as<i64>(k_lags);
    const i64 nl = as<i64>(n);
    for (i64 k = -kl; k <= kl; ++k) {
        f64 s = 0.0;
        const i64 t0 = max(i64{0}, -k);
        const i64 t1 = min(nl, nl - k);
        for (i64 t = t0; t < t1; ++t) {
            s += c1[as<usize>(t)] * c2[as<usize>(t + k)];
        }
        s /= as<f64>(n);
        const usize idx = as<usize>(k + kl);
        out_ccf[idx] = (denom != 0.0) ? (s / denom) : 0.0;
    }
    return Error::ok();
}

Error parcorr_1d(ArrayRef<f64> y, usize k_lags, MutArrayRef<f64> out_pacf, Allocator* alloc) {
    const usize n = y.size();
    if (n == 0u || out_pacf.size() <= k_lags) return Error{ErrorCode::InvalidArgument};

    out_pacf[0] = 1.0;
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> x_mat(sa);
    Array<f64> rhs(sa);
    Array<f64> beta(sa);

    for (usize k = 1u; k <= k_lags; ++k) {
        if (n <= 2u * k) {
            out_pacf[k] = 0.0;
            continue;
        }
        const usize rows = n - k;
        const usize p = k + 1u;
        if (mul_overflows(rows, p)) return Error{ErrorCode::InvalidArgument};
        x_mat.assign(rows * p, 0.0);
        rhs.assign(rows, 0.0);
        beta.assign(p, 0.0);
        for (usize r = 0u; r < rows; ++r) {
            const usize t = k + r;
            x_mat[r] = 1.0;
            for (usize j = 1u; j <= k; ++j) x_mat[r + j * rows] = y[t - j];
            rhs[r] = y[t];
        }
        const Error err = linalg::lstsq(MatRef<f64>(x_mat.as_ref(), rows, p), rhs.as_ref(),
                                        beta.as_mut_ref(), sa);
        out_pacf[k] = err.is_ok() ? beta[p - 1u] : 0.0;
    }
    return Error::ok();
}

// ============================================================================
// 9. NaN-Omitted Skewness & Kurtosis
// ============================================================================

f64 moments_skewness_1d(ArrayRef<f64> slice, i32 norm_flag, Allocator* alloc) {
    if (norm_flag != 0 && norm_flag != 1) return keel::kNaN;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> clean(scratch.allocator());
    clean.reserve(slice.size());
    for (usize i = 0u; i < slice.size(); ++i) {
        if (!is_nan(slice[i])) clean.push_back(slice[i]);
    }
    const usize k = clean.size();
    if (k < 2u) return keel::kNaN;
    const f64 mean_v = slice_mean(clean.data(), k);
    f64 m2 = 0.0;
    f64 m3 = 0.0;
    for (usize i = 0u; i < k; ++i) {
        const f64 d = clean[i] - mean_v;
        const f64 d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
    }
    const f64 kd = as<f64>(k);
    m2 /= kd;
    m3 /= kd;
    if (m2 <= 0.0) return keel::kNaN;
    f64 y = m3 / keel::pow(m2, 1.5);
    if (norm_flag == 0) {
        if (k < 3u) return keel::kNaN;
        y *= keel::sqrt(kd * (kd - 1.0)) / (kd - 2.0);
    }
    return y;
}

f64 moments_kurtosis_1d(ArrayRef<f64> slice, i32 norm_flag, Allocator* alloc) {
    if (norm_flag != 0 && norm_flag != 1) return keel::kNaN;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> clean(scratch.allocator());
    clean.reserve(slice.size());
    for (usize i = 0u; i < slice.size(); ++i) {
        if (!is_nan(slice[i])) clean.push_back(slice[i]);
    }
    const usize k = clean.size();
    if (k < 2u) return keel::kNaN;
    const f64 mean_v = slice_mean(clean.data(), k);
    f64 m2 = 0.0;
    f64 m4 = 0.0;
    for (usize i = 0u; i < k; ++i) {
        const f64 d = clean[i] - mean_v;
        const f64 d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    const f64 kd = as<f64>(k);
    m2 /= kd;
    m4 /= kd;
    if (m2 <= 0.0) return keel::kNaN;
    f64 y = m4 / (m2 * m2);
    if (norm_flag == 0) {
        if (k < 4u) return keel::kNaN;
        y = ((kd - 1.0) / ((kd - 2.0) * (kd - 3.0))) * ((kd + 1.0) * y - 3.0 * (kd - 1.0)) + 3.0;
    }
    return y;
}

// ============================================================================
// 10. 1-D Normalization
// ============================================================================

Error normalize_1d(ArrayRef<f64> src, i32 method, f64 param1, f64 param2, MutArrayRef<f64> dst,
                   f64& out_c, f64& out_s, Allocator* alloc) {
    return normalize_1d_impl<f64>(src, method, param1, param2, dst, out_c, out_s, alloc);
}

Error normalize_1d_f32(ArrayRef<f32> src, i32 method, f64 param1, f64 param2, MutArrayRef<f32> dst,
                       f32& out_c, f32& out_s, Allocator* alloc) {
    return normalize_1d_impl<f32>(src, method, param1, param2, dst, out_c, out_s, alloc);
}

// ============================================================================
// 11. Error Metrics (RMSE, MAPE)
// ============================================================================

Error rmse_1d(ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> w, bool omit_nan,
              f64& out_err) noexcept {
    if (f.empty() && a.empty()) {
        out_err = keel::kNaN;
        return Error::ok();
    }
    if (f.empty() || a.empty()) return Error{ErrorCode::InvalidArgument};
    if (f.size() != a.size() && f.size() != 1u && a.size() != 1u) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = max(f.size(), a.size());
    if (!w.empty()) {
        if (w.size() != n) return Error{ErrorCode::InvalidArgument};
        for (usize i = 0u; i < n; ++i) {
            if (omit_nan ? (w[i] < 0.0) : !(w[i] >= 0.0)) return Error{ErrorCode::InvalidArgument};
        }
    }

    f64 sw = 0.0;
    f64 sx = 0.0;
    usize cnt = 0u;
    for (usize i = 0u; i < n; ++i) {
        const f64 fi = f[f.size() == 1u ? 0u : i];
        const f64 ai = a[a.size() == 1u ? 0u : i];
        const f64 d = ai - fi;
        const f64 x = d * d;
        if (omit_nan && is_nan(x)) continue;
        const f64 wi = w.empty() ? 1.0 : w[i];
        if (omit_nan && is_nan(wi)) continue;
        sw += wi;
        sx += wi * x;
        ++cnt;
    }
    if (cnt == 0u || sw == 0.0) {
        out_err = keel::kNaN;
        return Error::ok();
    }
    out_err = keel::sqrt(sx / sw);
    return Error::ok();
}

Error mape_1d(ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> w, bool omit_nan, bool omit_zero,
              f64& out_err) noexcept {
    if (f.empty() && a.empty()) {
        out_err = keel::kNaN;
        return Error::ok();
    }
    if (f.empty() || a.empty()) return Error{ErrorCode::InvalidArgument};
    if (f.size() != a.size() && f.size() != 1u && a.size() != 1u) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = max(f.size(), a.size());
    if (!w.empty()) {
        if (w.size() != n) return Error{ErrorCode::InvalidArgument};
        for (usize i = 0u; i < n; ++i) {
            if (omit_nan ? (w[i] < 0.0) : !(w[i] >= 0.0)) return Error{ErrorCode::InvalidArgument};
        }
    }

    const bool omit = omit_nan || omit_zero;
    f64 sw = 0.0;
    f64 sx = 0.0;
    usize cnt = 0u;
    bool any_nan = false;
    bool any_made_nan = false;

    for (usize i = 0u; i < n; ++i) {
        const f64 fi = f[f.size() == 1u ? 0u : i];
        const f64 ai = a[a.size() == 1u ? 0u : i];
        f64 x = keel::abs(ai - fi) / keel::abs(ai);
        if (omit_zero && !is_finite(x) && is_finite(ai - fi)) {
            x = keel::kNaN;
            any_made_nan = true;
        }
        if (is_nan(x)) any_nan = true;
        if (omit && is_nan(x)) continue;
        const f64 wi = w.empty() ? 1.0 : w[i];
        if (omit && is_nan(wi)) continue;
        sw += wi;
        sx += wi * x;
        ++cnt;
    }

    if (!omit && any_nan) {
        out_err = keel::kNaN;
        return Error::ok();
    }
    if (cnt == 0u || sw == 0.0) {
        out_err = keel::kNaN;
        return Error::ok();
    }
    const f64 r = sx / sw;
    if (omit && any_made_nan && is_nan(r)) {
        out_err = keel::kNaN;
        return Error::ok();
    }
    out_err = r * 100.0;
    return Error::ok();
}

// ============================================================================
// 12. NaN-Omitted Covariance Matrix
// ============================================================================

Error nan_cov_matrix(MatRef<f64> x, i32 norm_flag, MutMatRef<f64> out_cov, Allocator* alloc) {
    return cov_matrix_real_impl<f64>(x, norm_flag, true, out_cov, alloc);
}

Error cov_matrix_f32(MatRef<f32> x, i32 norm_flag, bool omit_rows, MutMatRef<f32> out_cov,
                     Allocator* alloc) {
    return cov_matrix_real_impl<f32>(x, norm_flag, omit_rows, out_cov, alloc);
}

Error cov_matrix_f64(MatRef<f64> x, i32 norm_flag, bool omit_rows, MutMatRef<f64> out_cov,
                     Allocator* alloc) {
    return cov_matrix_real_impl<f64>(x, norm_flag, omit_rows, out_cov, alloc);
}

Error complex_cov_matrix_c32(MatRef<c32> x, i32 norm_flag, bool omit_rows, MutMatRef<c32> out_cov,
                             Allocator* alloc) {
    return complex_cov_matrix_impl<c32>(x, norm_flag, omit_rows, out_cov, alloc);
}

Error complex_cov_matrix_c64(MatRef<c64> x, i32 norm_flag, bool omit_rows, MutMatRef<c64> out_cov,
                             Allocator* alloc) {
    return complex_cov_matrix_impl<c64>(x, norm_flag, omit_rows, out_cov, alloc);
}

Error corrcoef_matrix_f32(MatRef<f32> x, bool omit_rows, MutMatRef<f32> out_r, Allocator* alloc) {
    return corrcoef_matrix_impl<f32>(x, omit_rows, out_r, alloc);
}

Error corrcoef_matrix_f64(MatRef<f64> x, bool omit_rows, MutMatRef<f64> out_r, Allocator* alloc) {
    return corrcoef_matrix_impl<f64>(x, omit_rows, out_r, alloc);
}

// ============================================================================
// 13. Kruskal Group Stats, Dummy Variables, NaN Row Filter & K-Means++ Init
// ============================================================================

Error kruskal_group_stats(ArrayRef<f64> y, ArrayRef<f64> g, MutArrayRef<f64> out_gnames,
                          MutArrayRef<usize> out_counts, MutArrayRef<f64> out_mean_ranks,
                          usize& out_k, f64& out_sumt, Allocator* alloc) {
    const usize n_all = y.size();
    if (g.size() != n_all) return Error{ErrorCode::InvalidArgument};

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    struct Item {
        f64 v;
        f64 g;
    };
    Array<Item> items(sa);
    items.reserve(n_all);
    for (usize i = 0u; i < n_all; ++i) {
        if (!is_nan(y[i]) && !is_nan(g[i])) items.push_back(Item{y[i], g[i]});
    }

    const usize m = items.size();
    if (m == 0u) {
        out_k = 0u;
        out_sumt = 0.0;
        return Error::ok();
    }

    Array<usize> ord(m, 0u, sa);
    for (usize i = 0u; i < m; ++i) ord[i] = i;
    keel::sort(ord.begin(), ord.end(),
               [&](usize a, usize b) noexcept { return items[a].v < items[b].v; });

    Array<f64> rk(m, 0.0, sa);
    f64 sumt = 0.0;
    usize i = 0u;
    while (i < m) {
        usize j = i + 1u;
        while (j < m && items[ord[j]].v == items[ord[i]].v) ++j;
        const f64 avg = as<f64>(i + j + 1u) / 2.0;
        for (usize k = i; k < j; ++k) rk[ord[k]] = avg;
        if (j - i > 1u) {
            const f64 td = as<f64>(j - i);
            sumt += td * td * td - td;
        }
        i = j;
    }

    Array<f64> uniq(m, 0.0, sa);
    for (usize k = 0u; k < m; ++k) uniq[k] = items[k].g;
    keel::sort(uniq.begin(), uniq.end());
    const usize k_groups = as<usize>(keel::unique(uniq.begin(), uniq.end()) - uniq.begin());
    uniq.resize(k_groups);

    if (out_gnames.size() < k_groups || out_counts.size() < k_groups ||
        out_mean_ranks.size() < k_groups) {
        return Error{ErrorCode::InvalidArgument};
    }

    Array<usize> counts(k_groups, 0u, sa);
    Array<f64> sum_r(k_groups, 0.0, sa);
    for (usize k = 0u; k < m; ++k) {
        const usize gi = keel::lower_bound(uniq.as_ref(), items[k].g);
        counts[gi] += 1u;
        sum_r[gi] += rk[k];
    }

    for (usize k = 0u; k < k_groups; ++k) {
        out_gnames[k] = uniq[k];
        out_counts[k] = counts[k];
        out_mean_ranks[k] = (counts[k] > 0u) ? (sum_r[k] / as<f64>(counts[k])) : 0.0;
    }
    out_k = k_groups;
    out_sumt = sumt;
    return Error::ok();
}

void dummyvar_from_indices(ArrayRef<i32> group_1based, usize k_cols, MutMatRef<f64> out_cm) noexcept {
    const usize n = group_1based.size();
    if (out_cm.rows() != n || out_cm.cols() != k_cols) return;
    for (usize j = 0u; j < k_cols; ++j) {
        for (usize i = 0u; i < n; ++i) out_cm(i, j) = 0.0;
    }
    for (usize i = 0u; i < n; ++i) {
        const i32 g = group_1based[i];
        if (g >= 1 && as<usize>(g) <= k_cols) {
            out_cm(i, as<usize>(g) - 1u) = 1.0;
        } else if (g == 0) {
            for (usize j = 0u; j < k_cols; ++j) out_cm(i, j) = keel::kNaN;
        }
    }
}

Error filter_nan_rows(ArrayRef<f64> y, MatRef<f64> x, Array<f64>& out_y, Array<f64>& out_x,
                      Allocator* alloc) {
    const usize n = y.size();
    const usize p = x.cols();
    if ((p > 0u && x.rows() != n) || (p == 0u && !x.empty() && x.rows() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<usize> keep(scratch.allocator());
    keep.reserve(n);
    for (usize i = 0u; i < n; ++i) {
        if (is_nan(y[i])) continue;
        bool ok = true;
        for (usize j = 0u; j < p; ++j) {
            if (is_nan(x(i, j))) {
                ok = false;
                break;
            }
        }
        if (ok) keep.push_back(i);
    }

    const usize m = keep.size();
    if (mul_overflows(m, p)) return Error{ErrorCode::Overflow};

    if (alloc) {
        out_y = Array<f64>(m, 0.0, alloc);
        out_x = Array<f64>(m * p, 0.0, alloc);
    } else {
        out_y.assign(m, 0.0);
        out_x.assign(m * p, 0.0);
    }
    for (usize k = 0u; k < m; ++k) {
        const usize rk = keep[k];
        out_y[k] = y[rk];
        for (usize j = 0u; j < p; ++j) out_x[k + j * m] = x(rk, j);
    }
    return Error::ok();
}

Error kmeans_pp_init(MatRef<f64> x_row_major, i32 k, RngStreams rng,
                     MutArrayRef<f64> out_centers_row_major, Allocator* alloc) {
    const usize n = x_row_major.rows();
    const usize d = x_row_major.cols();
    if (k <= 0 || n == 0u || d == 0u || as<usize>(k) > n || !rng.next_uniform) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize ku = as<usize>(k);
    if (mul_overflows(ku, d) || out_centers_row_major.size() < ku * d) {
        return Error{ErrorCode::InvalidArgument};
    }

    const f64* const x_ptr = x_row_major.data();
    f64* const c_ptr = out_centers_row_major.data();

    auto sample_uniform_idx = [&](usize count) -> usize {
        f64 u = rng.next_uniform();
        if (!is_finite(u) || u < 0.0) u = 0.0;
        if (u >= 1.0) return count - 1u;
        const usize idx = as<usize>(u * as<f64>(count));
        return (idx < count) ? idx : (count - 1u);
    };

    const usize i0 = sample_uniform_idx(n);
    keel::copy_n(x_ptr + i0 * d, d, c_ptr);

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> dist(n, keel::kInf, scratch.allocator());

    for (usize c = 1u; c < ku; ++c) {
        const f64* const cprev = c_ptr + (c - 1u) * d;
        for (usize i = 0u; i < n; ++i) {
            const f64* const xi = x_ptr + i * d;
            f64 sq = 0.0;
            for (usize j = 0u; j < d; ++j) {
                const f64 diff = xi[j] - cprev[j];
                sq += diff * diff;
            }
            if (sq < dist[i]) dist[i] = sq;
        }

        f64 total = 0.0;
        for (usize i = 0u; i < n; ++i) total += dist[i];

        usize pick = 0u;
        if (!(total > 0.0) || !is_finite(total)) {
            pick = sample_uniform_idx(n);
        } else {
            f64 u = rng.next_uniform();
            if (!is_finite(u) || u < 0.0) u = 0.0;
            if (u > 1.0) u = 1.0;
            const f64 r = u * total;
            f64 acc = 0.0;
            pick = n - 1u;
            for (usize i = 0u; i < n; ++i) {
                acc += dist[i];
                if (acc >= r) {
                    pick = i;
                    break;
                }
            }
        }
        keel::copy_n(x_ptr + pick * d, d, c_ptr + c * d);
    }
    return Error::ok();
}

} // namespace stem::stats
