#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/linalg.h"
#include "keel/math.h"

using namespace keel;

namespace stem::stats {

namespace {

inline bool mul_overflows(usize a, usize b) noexcept {
    return a != 0u && b > Limits<usize>::kMax / a;
}

f64 ad_pvalue_estimated_params(f64 a2star) noexcept {
    f64 p = 0.0;
    if (a2star < 0.200) {
        p = 1.0 - keel::exp(-13.436 + 101.14 * a2star - 223.73 * a2star * a2star);
    } else if (a2star < 0.340) {
        p = 1.0 - keel::exp(-8.318 + 42.796 * a2star - 59.938 * a2star * a2star);
    } else if (a2star < 0.600) {
        p = keel::exp(0.9177 - 4.279 * a2star - 1.38 * a2star * a2star);
    } else if (a2star < 13.0) {
        p = keel::exp(1.2937 - 5.709 * a2star + 0.0186 * a2star * a2star);
    } else {
        p = 0.0;
    }
    return clamp(p, 0.0, 1.0);
}

// Invert monotonically decreasing ad_pvalue_estimated_params(a2star) == alpha via bisection.
f64 ad_critical_value(f64 alpha) noexcept {
    f64 lo = 0.0;
    f64 hi = 13.0;
    for (i32 it = 0; it < 80; ++it) {
        const f64 mid = 0.5 * (lo + hi);
        if (ad_pvalue_estimated_params(mid) > alpha) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

bool invert_small_row(Array<f64>& A, usize d, Allocator* alloc) {
    if (d == 0) return true;
    if (mul_overflows(d, 2 * d)) return false;
    Array<f64> aug(d * 2 * d, 0.0, alloc);
    for (usize r = 0; r < d; ++r) {
        for (usize c = 0; c < d; ++c) aug[r * 2 * d + c] = A[r * d + c];
        aug[r * 2 * d + d + r] = 1.0;
    }
    for (usize kk = 0; kk < d; ++kk) {
        usize piv = kk;
        f64 pmax = keel::abs(aug[kk * 2 * d + kk]);
        for (usize r = kk + 1; r < d; ++r) {
            const f64 v = keel::abs(aug[r * 2 * d + kk]);
            if (v > pmax) {
                pmax = v;
                piv = r;
            }
        }
        if (!(pmax >= 1e-14)) return false;
        if (piv != kk) {
            for (usize c = 0; c < 2 * d; ++c) {
                keel::swap(aug[kk * 2 * d + c], aug[piv * 2 * d + c]);
            }
        }
        const f64 inv = 1.0 / aug[kk * 2 * d + kk];
        for (usize c = 0; c < 2 * d; ++c) aug[kk * 2 * d + c] *= inv;
        for (usize r = 0; r < d; ++r) {
            if (r == kk) continue;
            const f64 f = aug[r * 2 * d + kk];
            if (f == 0.0) continue;
            for (usize c = 0; c < 2 * d; ++c) aug[r * 2 * d + c] -= f * aug[kk * 2 * d + c];
        }
    }
    for (usize r = 0; r < d; ++r) {
        for (usize c = 0; c < d; ++c) A[r * d + c] = aug[r * 2 * d + d + c];
    }
    return true;
}

f64 imhof_integrand(f64 u, ArrayRef<f64> h) noexcept {
    if (u <= 0.0) {
        f64 s = 0.0;
        for (usize i = 0; i < h.size(); ++i) s += h[i];
        return 0.5 * s;
    }
    f64 theta = 0.0;
    f64 logrho = 0.0;
    for (usize i = 0; i < h.size(); ++i) {
        const f64 hu = h[i] * u;
        theta += keel::atan(hu);
        logrho += 0.25 * keel::log1p(hu * hu);
    }
    theta *= 0.5;
    if (logrho > 709.0) return 0.0;
    return keel::sin(theta) / (u * keel::exp(logrho));
}

f64 imhof_p_left(ArrayRef<f64> h) noexcept {
    const usize m = h.size();
    if (m == 0) return 0.5;
    if (m == 1) return (h[0] < 0.0) ? 1.0 : ((h[0] > 0.0) ? 0.0 : 0.5);

    constexpr i32 kPanels = 6000;
    auto ft = [&](f64 t) noexcept -> f64 {
        if (t >= 1.0) return 0.0;
        const f64 u = t / (1.0 - t);
        const f64 w = 1.0 / ((1.0 - t) * (1.0 - t));
        return imhof_integrand(u, h) * w;
    };
    f64 s = ft(0.0) + ft(1.0);
    const f64 step = 1.0 / as<f64>(kPanels);
    for (i32 i = 1; i < kPanels; ++i) {
        const f64 t = as<f64>(i) * step;
        s += ((i & 1) ? 4.0 : 2.0) * ft(t);
    }
    const f64 integral = s * step / 3.0;
    return clamp(0.5 - integral / kPi, 0.0, 1.0);
}

struct AdTablePt {
    f64 stat;
    f64 p;
};

f64 ad_table_p(f64 stat_star, const AdTablePt* tbl, usize count) noexcept {
    if (stat_star <= tbl[0].stat) return tbl[0].p;
    for (usize k = 1; k < count; ++k) {
        if (stat_star <= tbl[k].stat) {
            const f64 frac = (stat_star - tbl[k - 1].stat) / (tbl[k].stat - tbl[k - 1].stat);
            return keel::exp(keel::log(tbl[k - 1].p) +
                             frac * (keel::log(tbl[k].p) - keel::log(tbl[k - 1].p)));
        }
    }
    return tbl[count - 1].p;
}

f64 ad_table_cv(f64 alpha, const AdTablePt* tbl, usize count) noexcept {
    if (alpha >= tbl[0].p) return tbl[0].stat;
    const f64 la = keel::log(alpha);
    for (usize k = 1; k < count; ++k) {
        if (alpha >= tbl[k].p) {
            const f64 lp_hi = keel::log(tbl[k - 1].p);
            const f64 lp_lo = keel::log(tbl[k].p);
            const f64 frac = (lp_hi - la) / (lp_hi - lp_lo);
            return tbl[k - 1].stat + frac * (tbl[k].stat - tbl[k - 1].stat);
        }
    }
    return tbl[count - 1].stat;
}

template <typename Fn>
f64 ad_sum_from_log_cdf(usize n, Fn&& log_cdf_pair) noexcept {
    f64 sum = 0.0;
    for (usize i = 0; i < n; ++i) {
        const auto [ln_lo, ln_hi] = log_cdf_pair(i, n - 1 - i);
        sum += (2.0 * as<f64>(i) + 1.0) * (ln_lo + ln_hi);
    }
    const f64 nf = as<f64>(n);
    return -nf - sum / nf;
}

} // namespace

Result<AdTestResult> adtest(ArrayRef<f64> x, f64 alpha, Allocator* alloc, GofDist dist) {
    if (!(alpha > 0.0) || !(alpha < 1.0)) return Error{ErrorCode::InvalidArgument};

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> v(scratch.allocator());
    v.reserve(x.size());
    for (usize i = 0; i < x.size(); ++i) {
        if (is_nan(x[i])) continue;
        if (!is_finite(x[i])) return Error{ErrorCode::InvalidArgument};
        v.push_back(x[i]);
    }
    const usize n = v.size();
    if (n < 4) return Error{ErrorCode::InvalidArgument};

    if (dist == GofDist::Lognormal || dist == GofDist::Weibull) {
        for (usize i = 0; i < n; ++i) {
            if (!(v[i] > 0.0)) return Error{ErrorCode::InvalidArgument};
            v[i] = keel::log(v[i]);
        }
        dist = (dist == GofDist::Lognormal) ? GofDist::Normal : GofDist::ExtremeValue;
    }

    const f64 nf = as<f64>(n);
    AdTestResult out{};

    if (dist == GofDist::Normal) {
        f64 m = 0.0;
        for (usize i = 0; i < n; ++i) m += v[i];
        m /= nf;
        f64 s2 = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 d = v[i] - m;
            s2 += d * d;
        }
        s2 /= as<f64>(n - 1);
        const f64 sd = keel::sqrt(s2);
        if (!(sd > 0.0)) return Error{ErrorCode::Singular};

        for (usize i = 0; i < n; ++i) v[i] = (v[i] - m) / sd;
        keel::sort(v);

        const f64 a2 = ad_sum_from_log_cdf(n, [&](usize ilo, usize ihi) noexcept {
            const f64 phi_lo = norm_cdf(v[ilo], 0.0, 1.0);
            const f64 surv_hi = norm_cdf(-v[ihi], 0.0, 1.0);
            struct Pair { f64 a; f64 b; };
            return Pair{keel::log(max(phi_lo, 1e-300)), keel::log(max(surv_hi, 1e-300))};
        });
        const f64 mod = 1.0 + 0.75 / nf + 2.25 / (nf * nf);
        const f64 a2star = a2 * mod;
        const f64 p = ad_pvalue_estimated_params(a2star);
        out.h = (p < alpha) ? 1 : 0;
        out.p = p;
        out.adstat = a2;
        out.cv = ad_critical_value(alpha) / mod;
        return out;
    }

    if (dist == GofDist::Exponential) {
        f64 m = 0.0;
        for (usize i = 0; i < n; ++i) {
            if (v[i] < 0.0) return Error{ErrorCode::InvalidArgument};
            m += v[i];
        }
        m /= nf;
        if (!(m > 0.0)) return Error{ErrorCode::Singular};
        keel::sort(v);

        const f64 a2 = ad_sum_from_log_cdf(n, [&](usize ilo, usize ihi) noexcept {
            const f64 cdf_lo = -keel::expm1(-v[ilo] / m);
            struct Pair { f64 a; f64 b; };
            return Pair{keel::log(max(cdf_lo, 1e-300)), -v[ihi] / m};
        });
        const f64 mod = 1.0 + 0.6 / nf;
        static constexpr AdTablePt kExpTbl[] = {
            {0.35, 0.75},   {0.50, 0.50},  {0.736, 0.25}, {0.816, 0.20},
            {0.916, 0.15},  {1.062, 0.10}, {1.321, 0.05}, {1.591, 0.025},
            {1.959, 0.01},  {2.244, 0.005}, {2.534, 0.0025}, {4.50, 1e-5},
        };
        constexpr usize kExpLen = sizeof(kExpTbl) / sizeof(kExpTbl[0]);
        const f64 p = clamp(ad_table_p(a2 * mod, kExpTbl, kExpLen), 0.0, 1.0);
        out.h = (p < alpha) ? 1 : 0;
        out.p = p;
        out.adstat = a2;
        out.cv = ad_table_cv(alpha, kExpTbl, kExpLen) / mod;
        return out;
    }

    // GofDist::ExtremeValue
    const auto fit = evfit(v.as_ref(), {}, {}, 0.05, false);
    if (!fit) return fit.error();
    const f64 mu = fit.value().p1;
    const f64 sig = fit.value().p2;
    if (!(sig > 0.0) || !is_finite(mu) || !is_finite(sig)) return Error{ErrorCode::Singular};
    keel::sort(v);

    const f64 a2 = ad_sum_from_log_cdf(n, [&](usize ilo, usize ihi) noexcept {
        const f64 zlo = clamp((v[ilo] - mu) / sig, -700.0, 700.0);
        const f64 zhi = clamp((v[ihi] - mu) / sig, -700.0, 700.0);
        const f64 cdf_lo = -keel::expm1(-keel::exp(zlo));
        struct Pair { f64 a; f64 b; };
        return Pair{keel::log(max(cdf_lo, 1e-300)), -keel::exp(zhi)};
    });
    const f64 mod = 1.0 + 0.2 / keel::sqrt(nf);
    static constexpr AdTablePt kEvTbl[] = {
        {0.20, 0.90}, {0.35, 0.50}, {0.474, 0.25}, {0.637, 0.10},
        {0.757, 0.05}, {0.877, 0.025}, {1.038, 0.01}, {1.30, 0.002}, {2.00, 1e-5},
    };
    constexpr usize kEvLen = sizeof(kEvTbl) / sizeof(kEvTbl[0]);
    const f64 p = clamp(ad_table_p(a2 * mod, kEvTbl, kEvLen), 0.0, 1.0);
    out.h = (p < alpha) ? 1 : 0;
    out.p = p;
    out.adstat = a2;
    out.cv = ad_table_cv(alpha, kEvTbl, kEvLen) / mod;
    return out;
}

Result<DwTestResult> dwtest(MatRef<f64> x, ArrayRef<f64> r, bool exact, Allocator* alloc) {
    const usize n = r.size();
    const usize k = x.cols();
    if (n < 3 || k == 0 || x.rows() != n || k >= n || mul_overflows(n, n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        if (!is_finite(r[i])) return Error{ErrorCode::InvalidArgument};
    }
    const ArrayRef<f64> x_flat = x.flat();
    for (usize i = 0; i < x_flat.size(); ++i) {
        if (!is_finite(x_flat[i])) return Error{ErrorCode::InvalidArgument};
    }

    f64 num = 0.0;
    f64 den = 0.0;
    for (usize i = 0; i < n; ++i) den += r[i] * r[i];
    for (usize i = 1; i < n; ++i) {
        const f64 d = r[i] - r[i - 1];
        num += d * d;
    }
    if (!(den > 0.0)) return Error{ErrorCode::InvalidArgument};

    const f64 dw = num / den;
    f64 p_left = 0.5;
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    if (exact) {
        Array<f64> xtx(k * k, 0.0, sa);
        for (usize a = 0; a < k; ++a) {
            for (usize b = 0; b < k; ++b) {
                f64 sab = 0.0;
                for (usize i = 0; i < n; ++i) {
                    sab += x(i, a) * x(i, b);
                }
                xtx[a * k + b] = sab;
            }
        }
        if (!invert_small_row(xtx, k, sa)) return Error{ErrorCode::Singular};

        Array<f64> P(n * k, 0.0, sa);
        for (usize i = 0; i < n; ++i) {
            for (usize a = 0; a < k; ++a) {
                f64 s = 0.0;
                for (usize b = 0; b < k; ++b) s += x(i, b) * xtx[b * k + a];
                P[i * k + a] = s;
            }
        }
        Array<f64> M(n * n, 0.0, sa);
        for (usize i = 0; i < n; ++i) {
            for (usize j = 0; j < n; ++j) {
                f64 s = 0.0;
                for (usize a = 0; a < k; ++a) s += P[i * k + a] * x(j, a);
                M[i * n + j] = (i == j ? 1.0 : 0.0) - s;
            }
        }
        Array<f64> AM(n * n, 0.0, sa);
        for (usize i = 0; i < n; ++i) {
            for (usize j = 0; j < n; ++j) {
                f64 v = (i == 0 || i + 1 == n ? 1.0 : 2.0) * M[i * n + j];
                if (i > 0) v -= M[(i - 1) * n + j];
                if (i + 1 < n) v -= M[(i + 1) * n + j];
                AM[i * n + j] = v;
            }
        }
        Array<f64> S(n * n, 0.0, sa);
        for (usize i = 0; i < n; ++i) {
            for (usize j = 0; j < n; ++j) {
                f64 s = 0.0;
                for (usize l = 0; l < n; ++l) s += M[i * n + l] * AM[l * n + j];
                S[j * n + i] = s; // column-major
            }
        }
        for (usize j = 0; j < n; ++j) {
            for (usize i = j + 1; i < n; ++i) {
                const f64 sym = 0.5 * (S[i + j * n] + S[j + i * n]);
                S[i + j * n] = sym;
                S[j + i * n] = sym;
            }
        }
        Array<f64> V(n * n, 0.0, sa);
        Array<f64> eig(n, 0.0, sa);
        KEEL_TRY(linalg::eig_sym(MatRef<f64>(S.as_ref(), n, n),
                                 MutMatRef<f64>(V.as_mut_ref(), n, n), eig.as_mut_ref(), sa));
        keel::sort(eig);

        Array<f64> h(sa);
        h.reserve(n - k);
        for (usize i = k; i < n; ++i) h.push_back(eig[i] - dw);
        p_left = imhof_p_left(h.as_ref());
    } else {
        // Durbin-Watson normal approximation using exact mean and variance of r'Ar / r'r.
        Array<f64> xtx(k * k, 0.0, sa);
        for (usize a = 0; a < k; ++a) {
            for (usize b = 0; b < k; ++b) {
                f64 sab = 0.0;
                for (usize i = 0; i < n; ++i) {
                    sab += x(i, a) * x(i, b);
                }
                xtx[a * k + b] = sab;
            }
        }
        if (!invert_small_row(xtx, k, sa)) return Error{ErrorCode::Singular};

        // Compute A*X and X'*A*X and X'*A^2*X in O(n*k^2) without forming n x n matrices.
        Array<f64> ax(n * k, 0.0, sa);
        for (usize a = 0; a < k; ++a) {
            for (usize i = 0; i < n; ++i) {
                f64 v = (i == 0 || i + 1 == n ? 1.0 : 2.0) * x(i, a);
                if (i > 0) v -= x(i - 1, a);
                if (i + 1 < n) v -= x(i + 1, a);
                ax[a * n + i] = v;
            }
        }
        // B = (X'X)^{-1} (X' A X)
        Array<f64> xax(k * k, 0.0, sa);
        Array<f64> xa2x(k * k, 0.0, sa);
        for (usize a = 0; a < k; ++a) {
            for (usize b = 0; b < k; ++b) {
                f64 s1 = 0.0;
                f64 s2 = 0.0;
                for (usize i = 0; i < n; ++i) {
                    s1 += x(i, a) * ax[b * n + i];
                    s2 += ax[a * n + i] * ax[b * n + i];
                }
                xax[a * k + b] = s1;
                xa2x[a * k + b] = s2;
            }
        }
        Array<f64> B(k * k, 0.0, sa);
        f64 tr_b = 0.0;
        f64 tr_c = 0.0;
        for (usize a = 0; a < k; ++a) {
            for (usize b = 0; b < k; ++b) {
                f64 sb = 0.0;
                for (usize c = 0; c < k; ++c) sb += xtx[a * k + c] * xax[c * k + b];
                B[a * k + b] = sb;
                if (a == b) {
                    tr_b += sb;
                    f64 sc = 0.0;
                    for (usize c = 0; c < k; ++c) sc += xtx[a * k + c] * xa2x[c * k + b];
                    tr_c += sc;
                }
            }
        }
        f64 tr_b2 = 0.0;
        for (usize a = 0; a < k; ++a) {
            for (usize b = 0; b < k; ++b) tr_b2 += B[a * k + b] * B[b * k + a];
        }
        // tr(A) = 2*(n - 1), tr(A^2) = 2 + 6*(n - 2) + 2 = 6*n - 8 (for n >= 3).
        const f64 df = as<f64>(n - k);
        const f64 tr_ma = 2.0 * as<f64>(n - 1) - tr_b;
        const f64 tr_ma2 = (6.0 * as<f64>(n) - 8.0) - 2.0 * tr_c + tr_b2;
        const f64 mu = tr_ma / df;
        const f64 var = 2.0 * (tr_ma2 - mu * tr_ma) / (df * (df + 2.0));
        if (var > 0.0) {
            p_left = norm_cdf((dw - mu) / keel::sqrt(var), 0.0, 1.0);
        } else {
            p_left = (dw < mu) ? 0.0 : ((dw > mu) ? 1.0 : 0.5);
        }
    }

    DwTestResult out{};
    out.dw = dw;
    out.p_left = p_left;
    out.p_both = min(1.0, 2.0 * min(p_left, 1.0 - p_left));
    return out;
}

} // namespace stem::stats
