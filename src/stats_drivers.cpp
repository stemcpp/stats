#include "stem/stats.h"
#include "stem/specfun.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/core.h"
#include "keel/math.h"

using namespace keel;

namespace stem::stats {

Error anova1_from_arrays(ArrayRef<f64> y, ArrayRef<f64> g, Anova1Result& out_res,
                          Array<f64>* out_gnames, Array<f64>* out_counts,
                          Array<f64>* out_means, f64* out_s_pooled,
                          Allocator* alloc) {
    if (y.size() != g.size()) {
        return Error{ErrorCode::InvalidArgument};
    }
    struct Item {
        f64 g;
        f64 v;
    };
    Array<Item> items(alloc);
    items.reserve(y.size());
    for (usize i = 0; i < y.size(); ++i) {
        if (!is_nan(y[i]) && !is_nan(g[i])) {
            items.push_back(Item{g[i], y[i]});
        }
    }
    if (items.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return a.g < b.g;
    });

    Array<f64> vals(alloc);
    vals.reserve(items.size());
    Array<usize> offsets(alloc);
    offsets.push_back(usize{0});

    Array<f64> gnames(alloc);
    Array<f64> counts(alloc);
    Array<f64> means(alloc);

    f64 sse = 0.0;
    usize i = 0;
    while (i < items.size()) {
        usize j = i + 1;
        f64 sum = items[i].v;
        vals.push_back(items[i].v);
        while (j < items.size() && items[j].g == items[i].g) {
            sum += items[j].v;
            vals.push_back(items[j].v);
            ++j;
        }
        const usize ng = j - i;
        const f64 mean_g = sum / as<f64>(ng);
        for (usize k = i; k < j; ++k) {
            const f64 d = items[k].v - mean_g;
            sse += d * d;
        }
        gnames.push_back(items[i].g);
        counts.push_back(as<f64>(ng));
        means.push_back(mean_g);
        offsets.push_back(vals.size());
        i = j;
    }

    auto res = anova1_grouped(vals.as_ref(), offsets.as_ref());
    if (!res.is_ok()) {
        return res.error();
    }
    out_res = *res;
    if (out_s_pooled) {
        const usize K = gnames.size();
        const usize total = items.size();
        *out_s_pooled = (total > K) ? sqrt(sse / as<f64>(total - K)) : keel::kNaN;
    }
    if (out_gnames) {
        out_gnames->assign(gnames.as_ref());
    }
    if (out_counts) {
        out_counts->assign(counts.as_ref());
    }
    if (out_means) {
        out_means->assign(means.as_ref());
    }
    return Error{};
}

Error anova2_replicated_compute(MatRef<f64> y, usize reps, Anova2RepResult& out_res,
                                Array<f64>* out_row_means,
                                Array<f64>* out_col_means, Allocator* alloc) {
    const usize M = y.rows();
    const usize c = y.cols();
    if (reps < usize{1} || c < usize{2} || M < usize{2} * reps || (M % reps) != usize{0}) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize r = M / reps;
    Array<f64> row_mean(r, 0.0, alloc);
    Array<f64> col_mean(c, 0.0, alloc);
    f64 grand_sum = 0.0;
    for (usize j = 0; j < c; ++j) {
        for (usize i = 0; i < r; ++i) {
            for (usize k = 0; k < reps; ++k) {
                const f64 v = y.data()[(i * reps + k) + j * M];
                row_mean[i] += v;
                col_mean[j] += v;
                grand_sum += v;
            }
        }
    }
    const f64 grand_mean = grand_sum / as<f64>(r * c * reps);
    for (usize i = 0; i < r; ++i) {
        row_mean[i] /= as<f64>(c * reps);
    }
    for (usize j = 0; j < c; ++j) {
        col_mean[j] /= as<f64>(r * reps);
    }

    out_res = Anova2RepResult{};
    out_res.p_cols = keel::kNaN;
    out_res.p_rows = keel::kNaN;
    out_res.p_inter = keel::kNaN;
    out_res.f_cols = keel::kNaN;
    out_res.f_rows = keel::kNaN;
    out_res.f_inter = keel::kNaN;

    if (reps == usize{1}) {
        auto r2 = anova2(y, alloc);
        if (!r2.is_ok()) {
            return r2.error();
        }
        out_res.p_cols = r2->p_cols;
        out_res.p_rows = r2->p_rows;
        out_res.f_cols = r2->f_cols;
        out_res.f_rows = r2->f_rows;
        out_res.df_cols = r2->df_cols;
        out_res.df_rows = r2->df_rows;
        out_res.df_err = r2->df_err;
        out_res.ss_cols = r2->ss_cols;
        out_res.ss_rows = r2->ss_rows;
        out_res.ss_err = r2->ss_err;
    } else {
        Array<f64> cell_mean(r * c, 0.0, alloc);
        for (usize j = 0; j < c; ++j) {
            for (usize i = 0; i < r; ++i) {
                f64 s = 0.0;
                for (usize k = 0; k < reps; ++k) {
                    s += y.data()[(i * reps + k) + j * M];
                }
                cell_mean[i + j * r] = s / as<f64>(reps);
            }
        }
        for (usize i = 0; i < r; ++i) {
            const f64 d = row_mean[i] - grand_mean;
            out_res.ss_rows += as<f64>(c * reps) * d * d;
        }
        for (usize j = 0; j < c; ++j) {
            const f64 d = col_mean[j] - grand_mean;
            out_res.ss_cols += as<f64>(r * reps) * d * d;
        }
        for (usize j = 0; j < c; ++j) {
            for (usize i = 0; i < r; ++i) {
                const f64 cm = cell_mean[i + j * r];
                const f64 di = cm - row_mean[i] - col_mean[j] + grand_mean;
                out_res.ss_inter += as<f64>(reps) * di * di;
                for (usize k = 0; k < reps; ++k) {
                    const f64 de = y.data()[(i * reps + k) + j * M] - cm;
                    out_res.ss_err += de * de;
                }
            }
        }
        out_res.df_cols = as<f64>(c - 1);
        out_res.df_rows = as<f64>(r - 1);
        out_res.df_inter = as<f64>((r - 1) * (c - 1));
        out_res.df_err = as<f64>(r * c * (reps - 1));
        const f64 ms_e = (out_res.df_err > 0.0) ? (out_res.ss_err / out_res.df_err) : keel::kNaN;
        if (ms_e > 0.0) {
            out_res.f_cols = (out_res.ss_cols / out_res.df_cols) / ms_e;
            out_res.f_rows = (out_res.ss_rows / out_res.df_rows) / ms_e;
            out_res.f_inter = (out_res.ss_inter / out_res.df_inter) / ms_e;
            out_res.p_cols = max(0.0, 1.0 - f_cdf(out_res.f_cols, out_res.df_cols, out_res.df_err));
            out_res.p_rows = max(0.0, 1.0 - f_cdf(out_res.f_rows, out_res.df_rows, out_res.df_err));
            out_res.p_inter = max(0.0, 1.0 - f_cdf(out_res.f_inter, out_res.df_inter, out_res.df_err));
        } else if (ms_e == 0.0) {
            const f64 inf = Limits<f64>::infinity();
            out_res.f_cols = inf;
            out_res.f_rows = inf;
            out_res.f_inter = inf;
            out_res.p_cols = 0.0;
            out_res.p_rows = 0.0;
            out_res.p_inter = 0.0;
        }
    }
    if (out_row_means) {
        out_row_means->assign(row_mean.as_ref());
    }
    if (out_col_means) {
        out_col_means->assign(col_mean.as_ref());
    }
    return Error{};
}

void stack_cols_with_group(MatRef<f64> x, MutArrayRef<f64> out_y,
                           MutArrayRef<f64> out_g) noexcept {
    const usize R = x.rows();
    const usize C = x.cols();
    const usize n = min(R * C, min(out_y.size(), out_g.size()));
    for (usize c = 0; c < C; ++c) {
        const f64 grp = as<f64>(c + 1);
        for (usize r = 0; r < R; ++r) {
            const usize idx = c * R + r;
            if (idx >= n) {
                return;
            }
            out_y[idx] = x.data()[idx];
            out_g[idx] = grp;
        }
    }
}

void prepend_ones_col(MatRef<f64> x, MutArrayRef<f64> out_x_aug) noexcept {
    const usize n = x.rows();
    const usize p = x.cols();
    if (out_x_aug.size() < n * (p + 1)) {
        return;
    }
    for (usize i = 0; i < n; ++i) {
        out_x_aug[i] = 1.0;
    }
    for (usize j = 0; j < p; ++j) {
        for (usize i = 0; i < n; ++i) {
            out_x_aug[(j + 1) * n + i] = x.data()[j * n + i];
        }
    }
}

Error chi2gof_auto_bin_and_test(
    ArrayRef<f64> x, ArrayRef<f64> edges_in, bool has_edges,
    ArrayRef<f64> ctrs_in, bool has_ctrs, i32 nbins, f64 emin,
    Array<f64>& out_O, Array<f64>& out_E, Array<f64>& out_edges,
    f64& out_chi2, f64& out_mean, f64& out_sd, Allocator* alloc,
    ArrayRef<f64> expected_in) {
    const usize N = x.size();
    if (N < usize{2}) {
        return Error{ErrorCode::InvalidArgument};
    }
    f64 mean = 0.0;
    for (usize i = 0; i < N; ++i) {
        mean += x[i];
    }
    mean /= as<f64>(N);
    f64 sq = 0.0;
    for (usize i = 0; i < N; ++i) {
        const f64 d = x[i] - mean;
        sq += d * d;
    }
    const f64 sd = sqrt(sq / as<f64>(N - 1));
    out_mean = mean;
    out_sd = sd;

    Array<f64> edges(alloc);
    if (has_edges) {
        if (edges_in.size() < usize{2}) {
            return Error{ErrorCode::InvalidArgument};
        }
        edges.assign(edges_in);
    } else if (has_ctrs) {
        if (ctrs_in.size() < usize{2}) {
            return Error{ErrorCode::InvalidArgument};
        }
        const usize M = ctrs_in.size();
        edges.resize(M + 1);
        edges[0] = ctrs_in[0] - 0.5 * (ctrs_in[1] - ctrs_in[0]);
        for (usize i = 0; i + 1 < M; ++i) {
            edges[i + 1] = 0.5 * (ctrs_in[i] + ctrs_in[i + 1]);
        }
        edges[M] = ctrs_in[M - 1] + 0.5 * (ctrs_in[M - 1] - ctrs_in[M - 2]);
    } else if (edges_in.size() >= usize{2}) {
        edges.assign(edges_in);
    } else {
        f64 xmin = x[0];
        f64 xmax = x[0];
        for (usize i = 1; i < N; ++i) {
            if (x[i] < xmin) xmin = x[i];
            if (x[i] > xmax) xmax = x[i];
        }
        const usize K = as<usize>(max(i32{2}, nbins));
        edges.resize(K + 1);
        for (usize i = 0; i <= K; ++i) {
            edges[i] = xmin + (xmax - xmin) * as<f64>(i) / as<f64>(K);
        }
    }

    const usize K0 = edges.size() - 1;
    Array<f64> O(K0, 0.0, alloc);
    for (usize i = 0; i < N; ++i) {
        const f64 v = x[i];
        if (v < edges[0] || v > edges[K0]) {
            continue;
        }
        for (usize b = 0; b < K0; ++b) {
            const bool in = has_edges
                ? ((b == K0 - 1) ? (v >= edges[b] && v <= edges[b + 1])
                                 : (v >= edges[b] && v < edges[b + 1]))
                : ((b == usize{0}) ? (v <= edges[1])
                                   : (v > edges[b] && v <= edges[b + 1]));
            if (in) {
                O[b] += 1.0;
                break;
            }
        }
    }

    Array<f64> E(K0, 0.0, alloc);
    if (!expected_in.empty()) {
        if (expected_in.size() != K0) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize b = 0; b < K0; ++b) {
            E[b] = expected_in[b];
        }
    } else {
        const f64 inv_sqrt2 = 1.0 / sqrt(2.0);
        for (usize b = 0; b < K0; ++b) {
            const f64 F_lo = (b == usize{0})
                ? 0.0
                : 0.5 * (1.0 + erf(((edges[b] - mean) / sd) * inv_sqrt2));
            const f64 F_hi = (b == K0 - 1)
                ? 1.0
                : 0.5 * (1.0 + erf(((edges[b + 1] - mean) / sd) * inv_sqrt2));
            E[b] = as<f64>(N) * (F_hi - F_lo);
        }
    }

    while (O.size() > usize{1} && E[0] < emin) {
        O[1] += O[0];
        E[1] += E[0];
        O.erase(usize{0});
        E.erase(usize{0});
        edges.erase(usize{1});
    }
    while (O.size() > usize{1} && E.back() < emin) {
        O[O.size() - 2] += O.back();
        E[E.size() - 2] += E.back();
        O.pop_back();
        E.pop_back();
        edges.erase(edges.size() - usize{2});
    }

    f64 chi2 = 0.0;
    for (usize b = 0; b < O.size(); ++b) {
        if (E[b] > 0.0) {
            const f64 d = O[b] - E[b];
            chi2 += d * d / E[b];
        }
    }
    out_chi2 = chi2;
    out_O.assign(O.as_ref());
    out_E.assign(E.as_ref());
    out_edges.assign(edges.as_ref());
    return Error{};
}

void chi2gof_default_edges(f64 x0, f64 xK, usize k_bins,
                           MutArrayRef<f64> out_edges) noexcept {
    const f64 dx = (k_bins > usize{1}) ? (xK - x0) / as<f64>(k_bins - 1) : 1.0;
    const usize limit = min(k_bins + 1, out_edges.size());
    for (usize i = 0; i < limit; ++i) {
        out_edges[i] = x0 + (as<f64>(i) - 0.5) * dx;
    }
}

f64 digamma_f64(f64 z) noexcept {
    return stem::specfun::psi(z);
}

void fill_fd_avar2(f64* p, f64 p0, f64 p1, f64 nL,
                   FunctionRef<f64(f64, f64)> eval_nL) noexcept {
    const f64 nanv = keel::kNaN;
    if (!is_finite(nL)) {
        p[0] = nanv; p[1] = nanv; p[2] = nanv; p[3] = nanv;
        return;
    }
    const f64 h0 = max(1e-4, 1e-4 * abs(p0));
    const f64 h1 = max(1e-4, 1e-4 * abs(p1));
    const f64 f_p0 = eval_nL(p0 + h0, p1);
    const f64 f_m0 = eval_nL(p0 - h0, p1);
    const f64 f_p1 = eval_nL(p0, p1 + h1);
    const f64 f_m1 = eval_nL(p0, p1 - h1);
    const f64 f_pp = eval_nL(p0 + h0, p1 + h1);
    const f64 f_pm = eval_nL(p0 + h0, p1 - h1);
    const f64 f_mp = eval_nL(p0 - h0, p1 + h1);
    const f64 f_mm = eval_nL(p0 - h0, p1 - h1);
    const f64 I00 = (f_p0 - 2.0 * nL + f_m0) / (h0 * h0);
    const f64 I11 = (f_p1 - 2.0 * nL + f_m1) / (h1 * h1);
    const f64 I01 = (f_pp - f_pm - f_mp + f_mm) / (4.0 * h0 * h1);
    const f64 det = I00 * I11 - I01 * I01;
    if (det == 0.0 || !is_finite(det)) {
        p[0] = nanv; p[1] = nanv; p[2] = nanv; p[3] = nanv;
    } else {
        const f64 inv = 1.0 / det;
        p[0] = I11 * inv;
        p[1] = -I01 * inv;
        p[2] = -I01 * inv;
        p[3] = I00 * inv;
    }
}

void fill_fd_avar3(f64* p, f64 p0, f64 p1, f64 p2, f64 nL,
                   FunctionRef<f64(f64, f64, f64)> eval_nL) noexcept {
    const f64 nanv = keel::kNaN;
    auto setNaN = [&]() {
        for (usize i = 0; i < 9; ++i) {
            p[i] = nanv;
        }
    };
    if (!is_finite(nL)) {
        setNaN();
        return;
    }
    const f64 h0 = max(1e-4, 1e-4 * abs(p0));
    const f64 h1 = max(1e-4, 1e-4 * abs(p1));
    const f64 h2 = max(1e-4, 1e-4 * abs(p2));
    const f64 H00 = (eval_nL(p0 + h0, p1, p2) - 2.0 * nL + eval_nL(p0 - h0, p1, p2)) / (h0 * h0);
    const f64 H11 = (eval_nL(p0, p1 + h1, p2) - 2.0 * nL + eval_nL(p0, p1 - h1, p2)) / (h1 * h1);
    const f64 H22 = (eval_nL(p0, p1, p2 + h2) - 2.0 * nL + eval_nL(p0, p1, p2 - h2)) / (h2 * h2);
    auto cross = [&](usize a, usize b) -> f64 {
        f64 da[3] = {0.0, 0.0, 0.0};
        f64 db[3] = {0.0, 0.0, 0.0};
        const f64 ha = (a == 0) ? h0 : ((a == 1) ? h1 : h2);
        const f64 hb = (b == 0) ? h0 : ((b == 1) ? h1 : h2);
        da[a] = ha;
        db[b] = hb;
        const f64 pp = eval_nL(p0 + da[0] + db[0], p1 + da[1] + db[1], p2 + da[2] + db[2]);
        const f64 pm = eval_nL(p0 + da[0] - db[0], p1 + da[1] - db[1], p2 + da[2] - db[2]);
        const f64 mp = eval_nL(p0 - da[0] + db[0], p1 - da[1] + db[1], p2 - da[2] + db[2]);
        const f64 mm = eval_nL(p0 - da[0] - db[0], p1 - da[1] - db[1], p2 - da[2] - db[2]);
        return (pp - pm - mp + mm) / (4.0 * ha * hb);
    };
    const f64 H01 = cross(0, 1);
    const f64 H02 = cross(0, 2);
    const f64 H12 = cross(1, 2);
    const f64 C00 = H11 * H22 - H12 * H12;
    const f64 C01 = -(H01 * H22 - H12 * H02);
    const f64 C02 = H01 * H12 - H11 * H02;
    const f64 C11 = H00 * H22 - H02 * H02;
    const f64 C12 = -(H00 * H12 - H01 * H02);
    const f64 C22 = H00 * H11 - H01 * H01;
    const f64 det = H00 * C00 + H01 * C01 + H02 * C02;
    if (det == 0.0 || !is_finite(det)) {
        setNaN();
        return;
    }
    const f64 inv = 1.0 / det;
    p[0] = C00 * inv; p[1] = C01 * inv; p[2] = C02 * inv;
    p[3] = C01 * inv; p[4] = C11 * inv; p[5] = C12 * inv;
    p[6] = C02 * inv; p[7] = C12 * inv; p[8] = C22 * inv;
}

void normlike_fisher_avar(f64 mu, f64 sigma, ArrayRef<f64> x,
                          ArrayRef<f64> cens, ArrayRef<f64> freq,
                          f64* out_avar_2x2) noexcept {
    const f64 nanv = keel::kNaN;
    const usize N = x.size();
    if (N == 0 || !(sigma > 0.0)) {
        out_avar_2x2[0] = nanv; out_avar_2x2[1] = nanv;
        out_avar_2x2[2] = nanv; out_avar_2x2[3] = nanv;
        return;
    }
    const bool useC = !cens.empty();
    const bool useF = !freq.empty();
    const f64 inv_s = 1.0 / sigma;
    const f64 inv_s2 = inv_s * inv_s;
    const f64 inv_s3 = inv_s2 * inv_s;
    const f64 inv_s4 = inv_s2 * inv_s2;
    const f64 sqrt2_inv = 1.0 / sqrt(2.0);
    f64 I00 = 0.0;
    f64 I01 = 0.0;
    f64 I11 = 0.0;
    bool nan_seen = false;
    for (usize i = 0; i < N; ++i) {
        const f64 w = useF ? freq[i] : 1.0;
        if (w == 0.0) {
            continue;
        }
        const f64 xi = x[i];
        if (is_nan(xi)) {
            nan_seen = true;
            break;
        }
        const f64 d = xi - mu;
        const f64 z = d * inv_s;
        const bool is_cens = useC && (cens[i] != 0.0);
        if (!is_cens) {
            I00 += w * inv_s2;
            I11 += w * (-inv_s2 + 3.0 * d * d * inv_s4);
            I01 += w * 2.0 * d * inv_s3;
        } else {
            const f64 phi = kInvSqrt2Pi * exp(-0.5 * z * z);
            const f64 S = 0.5 * erfc(z * sqrt2_inv);
            const f64 h = phi / S;
            const f64 hp = h * (h - z);
            I00 += w * hp * inv_s2;
            I11 += w * (2.0 * z * h + z * z * hp) * inv_s2;
            I01 += w * (z * hp + h) * inv_s2;
        }
    }
    const f64 det = I00 * I11 - I01 * I01;
    if (nan_seen || det == 0.0 || !is_finite(det)) {
        out_avar_2x2[0] = nanv; out_avar_2x2[1] = nanv;
        out_avar_2x2[2] = nanv; out_avar_2x2[3] = nanv;
        return;
    }
    const f64 inv = 1.0 / det;
    out_avar_2x2[0] = I11 * inv;
    out_avar_2x2[1] = -I01 * inv;
    out_avar_2x2[2] = -I01 * inv;
    out_avar_2x2[3] = I00 * inv;
}

Error runstest_ud_signs(ArrayRef<f64> x, Array<f64>& out_signs, Allocator* alloc) {
    out_signs = Array<f64>(alloc);
    if (x.size() < usize{2}) {
        return Error{};
    }
    out_signs.reserve(x.size() - 1);
    for (usize k = 1; k < x.size(); ++k) {
        const f64 xa = x[k - 1];
        const f64 xb = x[k];
        if (is_nan(xa) || is_nan(xb)) {
            continue;
        }
        out_signs.push_back((xb > xa) ? 1.0 : ((xb < xa) ? -1.0 : 0.0));
    }
    return Error{};
}

Error mode_ties_1d(ArrayRef<f64> x, usize stride, usize n, Array<f64>& out_tied,
                   Allocator* alloc) {
    out_tied = Array<f64>(alloc);
    Array<f64> v(alloc);
    v.reserve(n);
    for (usize k = 0; k < n; ++k) {
        const f64 d = x[k * stride];
        if (!is_nan(d)) {
            v.push_back(d);
        }
    }
    sort(v.begin(), v.end());
    const usize N = v.size();
    usize maxc = 0;
    for (usize i = 0; i < N;) {
        usize j = i;
        while (j < N && v[j] == v[i]) {
            ++j;
        }
        if (j - i > maxc) {
            maxc = j - i;
        }
        i = j;
    }
    for (usize i = 0; i < N;) {
        usize j = i;
        while (j < N && v[j] == v[i]) {
            ++j;
        }
        if (j - i == maxc) {
            out_tied.push_back(v[i]);
        }
        i = j;
    }
    return Error{};
}

void doubles_to_i32s(ArrayRef<f64> src, MutArrayRef<i32> dst) noexcept {
    const usize n = min(src.size(), dst.size());
    for (usize i = 0; i < n; ++i) {
        dst[i] = as<i32>(src[i]);
    }
}

Error sorted_unique_finite(ArrayRef<f64> x, Array<f64>& out_uniq,
                           Allocator* alloc) {
    out_uniq = Array<f64>(alloc);
    out_uniq.reserve(x.size());
    for (usize i = 0; i < x.size(); ++i) {
        if (!is_nan(x[i])) {
            out_uniq.push_back(x[i]);
        }
    }
    sort(out_uniq.begin(), out_uniq.end());
    out_uniq.resize(as<usize>(unique(out_uniq.begin(), out_uniq.end()) - out_uniq.begin()));
    return Error{};
}

Error grpstats_matrix(MatRef<f64> x, ArrayRef<f64> g, ArrayRef<i32> agg_codes,
                      Array<Array<f64>>& out_mats, Allocator* alloc) {
    const usize Nrows = x.rows();
    const usize Ncols = x.cols();
    if (g.size() != Nrows) {
        return Error{ErrorCode::InvalidArgument};
    }
    Array<f64> ugroups(alloc);
    Error err = sorted_unique_finite(g, ugroups, alloc);
    if (err.is_err()) {
        return err;
    }
    const usize K = ugroups.size();
    out_mats.clear();
    out_mats.reserve(agg_codes.size());
    for (usize f = 0; f < agg_codes.size(); ++f) {
        out_mats.push_back(Array<f64>(K * Ncols, keel::kNaN, alloc));
    }

    Array<f64> bucket_vals(alloc);
    for (usize gi = 0; gi < K; ++gi) {
        const f64 gv = ugroups[gi];
        for (usize col = 0; col < Ncols; ++col) {
            bucket_vals.clear();
            for (usize r = 0; r < Nrows; ++r) {
                if (g[r] == gv) {
                    const f64 val = x.data()[col * Nrows + r];
                    if (!is_nan(val)) {
                        bucket_vals.push_back(val);
                    }
                }
            }
            const usize cnt = bucket_vals.size();
            for (usize f = 0; f < agg_codes.size(); ++f) {
                const i32 code = agg_codes[f];
                f64 res = keel::kNaN;
                if (code == 3) {
                    res = as<f64>(cnt);
                } else if (code == 2) {
                    f64 s = 0.0;
                    for (usize k = 0; k < cnt; ++k) s += bucket_vals[k];
                    res = s;
                } else if (code == 4 && cnt > 0) {
                    f64 m = bucket_vals[0];
                    for (usize k = 1; k < cnt; ++k) m = min(m, bucket_vals[k]);
                    res = m;
                } else if (code == 5 && cnt > 0) {
                    f64 m = bucket_vals[0];
                    for (usize k = 1; k < cnt; ++k) m = max(m, bucket_vals[k]);
                    res = m;
                } else if (code == 0 && cnt > 0) {
                    f64 s = 0.0;
                    for (usize k = 0; k < cnt; ++k) s += bucket_vals[k];
                    res = s / as<f64>(cnt);
                } else if ((code == 1 || code == 6 || code == 7) && cnt >= usize{2}) {
                    f64 s = 0.0;
                    for (usize k = 0; k < cnt; ++k) s += bucket_vals[k];
                    const f64 m = s / as<f64>(cnt);
                    f64 ss = 0.0;
                    for (usize k = 0; k < cnt; ++k) {
                        const f64 d = bucket_vals[k] - m;
                        ss += d * d;
                    }
                    const f64 v = ss / as<f64>(cnt - 1);
                    if (code == 6) res = v;
                    else if (code == 1) res = sqrt(v);
                    else res = sqrt(v) / sqrt(as<f64>(cnt));
                } else if (code == 8 && cnt > 0) {
                    sort(bucket_vals.begin(), bucket_vals.end());
                    const usize mid = cnt / 2u;
                    res = (cnt % 2u == 1u) ? bucket_vals[mid] : (0.5 * (bucket_vals[mid - 1u] + bucket_vals[mid]));
                } else if (code == 9 && cnt > 0) {
                    f64 lo = bucket_vals[0], hi = bucket_vals[0];
                    for (usize k = 1; k < cnt; ++k) {
                        lo = min(lo, bucket_vals[k]);
                        hi = max(hi, bucket_vals[k]);
                    }
                    res = hi - lo;
                }
                out_mats[f][gi + col * K] = res;
            }
        }
    }
    return Error{};
}

Error bootstrp_run(
    RngStreams rng, ArrayRef<f64> x, usize rows, usize cols, usize nboot,
    FunctionRef<bool(ArrayRef<f64>, usize, usize, Array<f64>&)> eval_fn,
    Array<f64>& out_colmajor, usize& out_k, Allocator* alloc,
    Array<f64>* out_bootsam_cm) {
    if (rows == 0 || cols == 0 || nboot == 0 || x.size() < rows * cols) {
        return Error{ErrorCode::InvalidArgument};
    }
    Array<i32> idx(rows, 0, alloc);
    Array<f64> sample(rows * cols, 0.0, alloc);
    auto draw = [&]() {
        for (usize i = 0; i < rows; ++i) {
            const f64 u = rng.next_uniform ? rng.next_uniform()
                                           : (as<f64>(rng.next_u32()) / 4294967296.0);
            i32 j = as<i32>(floor(u * as<f64>(rows)));
            if (j < 0) j = 0;
            if (j >= as<i32>(rows)) j = as<i32>(rows) - 1;
            idx[i] = j;
        }
        for (usize c = 0; c < cols; ++c) {
            for (usize i = 0; i < rows; ++i) {
                sample[i + c * rows] = x[as<usize>(idx[i]) + c * rows];
            }
        }
    };

    if (out_bootsam_cm) {
        out_bootsam_cm->assign(rows * nboot, 0.0);
    }
    auto record_sam = [&](usize b) {
        if (!out_bootsam_cm) return;
        for (usize i = 0; i < rows; ++i) {
            (*out_bootsam_cm)[i + b * rows] = as<f64>(idx[i] + 1);
        }
    };

    Array<f64> stat(alloc);
    draw();
    record_sam(0);
    if (!eval_fn(sample.as_ref(), rows, cols, stat) || stat.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    out_k = stat.size();
    out_colmajor.assign(nboot * out_k, 0.0);
    for (usize j = 0; j < out_k; ++j) {
        out_colmajor[j * nboot] = stat[j];
    }
    for (usize b = 1; b < nboot; ++b) {
        draw();
        record_sam(b);
        stat.clear();
        if (!eval_fn(sample.as_ref(), rows, cols, stat) || stat.size() != out_k) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize j = 0; j < out_k; ++j) {
            out_colmajor[b + j * nboot] = stat[j];
        }
    }
    return Error{};
}

Error jackknife_run(
    ArrayRef<f64> x, usize rows, usize cols,
    FunctionRef<bool(ArrayRef<f64>, usize, usize, Array<f64>&)> eval_fn,
    Array<f64>& out_colmajor, usize& out_k, Allocator* alloc) {
    if (rows == 0 || cols == 0 || x.size() < rows * cols) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize srows = rows - 1;
    Array<f64> sample(srows * cols, 0.0, alloc);
    auto fill_loo = [&](usize skip) {
        for (usize c = 0; c < cols; ++c) {
            usize out_i = 0;
            for (usize i = 0; i < rows; ++i) {
                if (i == skip) continue;
                sample[out_i + c * srows] = x[i + c * rows];
                ++out_i;
            }
        }
    };

    Array<f64> stat(alloc);
    fill_loo(0);
    if (!eval_fn(sample.as_ref(), srows, cols, stat) || stat.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    out_k = stat.size();
    out_colmajor.assign(rows * out_k, 0.0);
    for (usize j = 0; j < out_k; ++j) {
        out_colmajor[j * rows] = stat[j];
    }
    for (usize s = 1; s < rows; ++s) {
        fill_loo(s);
        stat.clear();
        if (!eval_fn(sample.as_ref(), srows, cols, stat) || stat.size() != out_k) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize j = 0; j < out_k; ++j) {
            out_colmajor[s + j * rows] = stat[j];
        }
    }
    return Error{};
}

Error crossval_run(
    ArrayRef<f64> x, usize rows, usize xcols, ArrayRef<f64> y, usize ycols,
    usize k_folds,
    FunctionRef<f64(ArrayRef<f64>, usize, ArrayRef<f64>,
                    ArrayRef<f64>, usize, ArrayRef<f64>)> eval_fn,
    f64& out_mean_loss, Allocator* alloc) {
    if (rows < 2 || k_folds < 2 || k_folds > rows || x.size() < rows * xcols || y.size() < rows * ycols) {
        return Error{ErrorCode::InvalidArgument};
    }
    Array<usize> fold(rows, 0, alloc);
    for (usize i = 0; i < rows; ++i) {
        fold[i] = (i * k_folds) / rows;
    }
    Array<f64> xtr(alloc), ytr(alloc), xte(alloc), yte(alloc);
    f64 total_loss = 0.0;
    for (usize k = 0; k < k_folds; ++k) {
        usize ntr = 0;
        usize nte = 0;
        for (usize i = 0; i < rows; ++i) {
            if (fold[i] == k) ++nte;
            else ++ntr;
        }
        xtr.resize(ntr * xcols);
        ytr.resize(ntr * ycols);
        xte.resize(nte * xcols);
        yte.resize(nte * ycols);
        for (usize j = 0; j < xcols; ++j) {
            usize atr = 0, ate = 0;
            for (usize i = 0; i < rows; ++i) {
                if (fold[i] == k) xte[(ate++) + j * nte] = x[i + j * rows];
                else xtr[(atr++) + j * ntr] = x[i + j * rows];
            }
        }
        for (usize j = 0; j < ycols; ++j) {
            usize atr = 0, ate = 0;
            for (usize i = 0; i < rows; ++i) {
                if (fold[i] == k) yte[(ate++) + j * nte] = y[i + j * rows];
                else ytr[(atr++) + j * ntr] = y[i + j * rows];
            }
        }
        const f64 loss = eval_fn(xtr.as_ref(), ntr, ytr.as_ref(),
                                 xte.as_ref(), nte, yte.as_ref());
        if (is_nan(loss)) {
            return Error{ErrorCode::InvalidArgument};
        }
        total_loss += loss;
    }
    out_mean_loss = total_loss / as<f64>(k_folds);
    return Error{};
}

Error fillmissing_knn_run(
    ArrayRef<f64> in_re, ArrayRef<f64> in_im, bool is_complex,
    usize rows, usize cols, bool along2, usize k_nn, i32 dist_mode,
    FunctionRef<f64(ArrayRef<f64>, ArrayRef<f64>, ArrayRef<u8>)> custom_dist,
    MutArrayRef<f64> out_re, MutArrayRef<f64> out_im,
    ArrayRef<u8> miss_in, MutArrayRef<u8> out_filled, Allocator* alloc) {
    const usize n_total = rows * cols;
    if (in_re.size() < n_total || out_re.size() < n_total || miss_in.size() < n_total) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n_total; ++i) {
        out_re[i] = in_re[i];
        if (is_complex && !out_im.empty()) {
            out_im[i] = in_im[i];
        }
        if (!out_filled.empty()) {
            out_filled[i] = u8{0};
        }
    }
    const usize M = along2 ? cols : rows;
    const usize N = along2 ? rows : cols;
    auto linAt = [&](usize r, usize c) -> usize {
        return along2 ? (c + r * rows) : (r + c * rows);
    };
    Array<f64> scale(N, 1.0, alloc);
    if (dist_mode == 1) {
        for (usize col = 0; col < N; ++col) {
            f64 mRe = 0.0, mIm = 0.0;
            usize cnt = 0;
            for (usize row = 0; row < M; ++row) {
                const usize lin = linAt(row, col);
                if (!miss_in[lin]) {
                    mRe += in_re[lin];
                    if (is_complex) mIm += in_im[lin];
                    ++cnt;
                }
            }
            if (cnt < usize{2}) {
                scale[col] = 0.0;
            } else {
                mRe /= as<f64>(cnt);
                mIm /= as<f64>(cnt);
                f64 ss = 0.0;
                for (usize row = 0; row < M; ++row) {
                    const usize lin = linAt(row, col);
                    if (!miss_in[lin]) {
                        const f64 dr = in_re[lin] - mRe;
                        const f64 di = is_complex ? (in_im[lin] - mIm) : 0.0;
                        ss += dr * dr + di * di;
                    }
                }
                scale[col] = sqrt(ss / as<f64>(cnt - 1));
            }
        }
    }

    const f64 nanv = keel::kNaN;
    Array<f64> dists(M, nanv, alloc);
    Array<usize> ord(alloc);
    ord.reserve(M);
    Array<f64> pair_re(usize{2} * N, 0.0, alloc);
    Array<f64> pair_im(is_complex ? (usize{2} * N) : usize{0}, 0.0, alloc);
    Array<u8> pair_miss(usize{2} * N, u8{0}, alloc);

    for (usize ii = 0; ii < M; ++ii) {
        bool any_miss = false;
        bool all_miss = true;
        for (usize col = 0; col < N; ++col) {
            if (miss_in[linAt(ii, col)]) any_miss = true;
            else all_miss = false;
        }
        if (!any_miss || all_miss) {
            continue;
        }
        for (usize jj = 0; jj < M; ++jj) {
            if (jj == ii) {
                dists[jj] = nanv;
                continue;
            }
            if (dist_mode == 2) {
                for (usize col = 0; col < N; ++col) {
                    const usize li = linAt(ii, col);
                    const usize lj = linAt(jj, col);
                    pair_re[col * 2] = in_re[li];
                    pair_re[col * 2 + 1] = in_re[lj];
                    if (is_complex) {
                        pair_im[col * 2] = in_im[li];
                        pair_im[col * 2 + 1] = in_im[lj];
                    }
                    pair_miss[col * 2] = miss_in[li];
                    pair_miss[col * 2 + 1] = miss_in[lj];
                }
                const f64 dv = custom_dist(pair_re.as_ref(), pair_im.as_ref(), pair_miss.as_ref());
                if (is_nan(dv) && dist_mode == 2) {
                    // custom distance might return NaN or throw via exception; keep NaN
                }
                dists[jj] = dv;
            } else {
                f64 sumSq = 0.0;
                for (usize col = 0; col < N; ++col) {
                    const usize li = linAt(ii, col);
                    const usize lj = linAt(jj, col);
                    if (miss_in[li]) continue;
                    if (miss_in[lj]) {
                        sumSq = nanv;
                        break;
                    }
                    const f64 dr = in_re[li] - in_re[lj];
                    const f64 di = is_complex ? (in_im[li] - in_im[lj]) : 0.0;
                    const f64 d2 = dr * dr + di * di;
                    if (dist_mode == 1) {
                        const f64 sc = scale[col];
                        sumSq += d2 / (sc * sc);
                    } else {
                        sumSq += d2;
                    }
                }
                dists[jj] = sqrt(sumSq);
            }
        }
        ord.clear();
        for (usize jj = 0; jj < M; ++jj) {
            if (!is_nan(dists[jj])) {
                ord.push_back(jj);
            }
        }
        stable_sort(ord.begin(), ord.end(), [&](usize a, usize b) {
            return dists[a] < dists[b];
        });
        if (ord.empty()) {
            continue;
        }
        for (usize col = 0; col < N; ++col) {
            const usize dst_lin = linAt(ii, col);
            if (!miss_in[dst_lin]) continue;
            f64 sumRe = 0.0, sumIm = 0.0;
            usize used = 0;
            for (usize cand_idx = 0; cand_idx < ord.size(); ++cand_idx) {
                const usize lcand = linAt(ord[cand_idx], col);
                if (!miss_in[lcand]) {
                    sumRe += in_re[lcand];
                    if (is_complex) sumIm += in_im[lcand];
                    if (++used == k_nn) break;
                }
            }
            if (used > 0) {
                out_re[dst_lin] = sumRe / as<f64>(used);
                if (is_complex && !out_im.empty()) {
                    out_im[dst_lin] = sumIm / as<f64>(used);
                }
                if (!out_filled.empty()) {
                    out_filled[dst_lin] = u8{1};
                }
            }
        }
    }
    return Error{};
}

Error fillmissing_series_run(
    ArrayRef<f64> in_re, ArrayRef<f64> in_im, bool is_complex,
    usize rows, usize cols, bool along2, ArrayRef<u8> miss_in,
    i32 method_code, ArrayRef<f64> const_re, ArrayRef<f64> const_im,
    i32 end_mode, ArrayRef<f64> end_re, ArrayRef<f64> end_im,
    ArrayRef<f64> sample_pts, f64 max_gap, i64 hb, i64 hf,
    f64 hb_span, f64 hf_span, bool win_two_elem, bool fn_two_elem,
    f64 fn_a, f64 fn_b,
    FunctionRef<bool(ArrayRef<f64>, ArrayRef<f64>, ArrayRef<f64>,
                     ArrayRef<f64>, Array<f64>&, Array<f64>&)> custom_fill,
    FunctionRef<bool(i32, ArrayRef<f64>, ArrayRef<f64>,
                     ArrayRef<f64>, Array<f64>&)> shape_interp,
    MutArrayRef<f64> out_re, MutArrayRef<f64> out_im,
    MutArrayRef<u8> out_filled, Allocator* alloc) {
    const usize run_len = along2 ? cols : rows;
    const usize n_runs = along2 ? rows : cols;
    const bool use_sp = !sample_pts.empty();
    Array<f64> s_vec(run_len, 0.0, alloc);
    for (usize j = 0; j < run_len; ++j) {
        s_vec[j] = use_sp ? sample_pts[j] : as<f64>(j + 1);
    }
    const f64* sp_ptr = use_sp ? s_vec.data() : nullptr;

    Array<f64> re(run_len, 0.0, alloc), im(run_len, 0.0, alloc);
    Array<f64> orig_re(run_len, 0.0, alloc), orig_im(run_len, 0.0, alloc);
    Array<u8> ma(run_len, u8{0}, alloc), ma_before(run_len, u8{0}, alloc);
    Array<u8> orig_miss(run_len, u8{0}, alloc);
    const f64 nanv = keel::kNaN;

    auto fill_interp = [&](Array<f64>& work) {
        if (method_code == 6 || method_code == 7 || method_code == 8) {
            if (!shape_interp) return;
            Array<f64> xg(alloc), yg(alloc), xq(alloc), yq(alloc);
            Array<usize> miss_idx(alloc);
            for (usize j = 0; j < run_len; ++j) {
                if (is_nan(work[j])) {
                    miss_idx.push_back(j);
                    xq.push_back(s_vec[j]);
                } else {
                    xg.push_back(s_vec[j]);
                    yg.push_back(work[j]);
                }
            }
            if (xg.size() >= usize{2} && !miss_idx.empty()
                && shape_interp(method_code, xg.as_ref(), yg.as_ref(), xq.as_ref(), yq)
                && yq.size() == miss_idx.size()) {
                for (usize q = 0; q < miss_idx.size(); ++q) {
                    work[miss_idx[q]] = yq[q];
                }
            }
            return;
        }
        FillMissingMethod fm = FillMissingMethod::Linear;
        if (method_code == 2) fm = FillMissingMethod::Previous;
        else if (method_code == 3) fm = FillMissingMethod::Next;
        else if (method_code == 4) fm = FillMissingMethod::Nearest;
        ArrayRef<f64> sp_arg = sp_ptr ? s_vec.as_ref() : ArrayRef<f64>{};
        keel::discard(fill_missing_1d(work.as_mut_ref(), fm, 0.0, sp_arg, alloc));
    };

    for (usize k = 0; k < n_runs; ++k) {
        const f64 cv = (const_re.size() > 1) ? const_re[k] : (const_re.empty() ? 0.0 : const_re[0]);
        const f64 cim = (is_complex && const_im.size() > 1)
            ? const_im[k]
            : ((is_complex && !const_im.empty()) ? const_im[0] : 0.0);
        const f64 ev_re = (end_re.size() > 1) ? end_re[k] : (end_re.empty() ? 0.0 : end_re[0]);
        const f64 ev_im = (is_complex && end_im.size() > 1)
            ? end_im[k]
            : ((is_complex && !end_im.empty()) ? end_im[0] : 0.0);

        usize non_miss = 0;
        for (usize j = 0; j < run_len; ++j) {
            const usize lin = along2 ? (k + j * rows) : (k * run_len + j);
            re[j] = in_re[lin];
            im[j] = is_complex ? in_im[lin] : 0.0;
            orig_re[j] = re[j];
            orig_im[j] = im[j];
            orig_miss[j] = miss_in[lin];
            ma[j] = miss_in[lin];
            if (!ma[j]) ++non_miss;
        }

        if (non_miss == 0) {
            if (!is_finite(max_gap)) {
                if (method_code == 11 && end_mode == 0) {
                    Array<f64> empty_f(alloc), out_y_re(alloc), out_y_im(alloc);
                    if (!custom_fill(empty_f.as_ref(), empty_f.as_ref(),
                                     empty_f.as_ref(), s_vec.as_ref(),
                                     out_y_re, out_y_im)) {
                        return Error{ErrorCode::InvalidArgument};
                    }
                    for (usize j = 0; j < run_len; ++j) {
                        const usize yi = (out_y_re.size() == 1) ? 0 : j;
                        re[j] = out_y_re[yi];
                        if (!out_y_im.empty()) im[j] = out_y_im[yi];
                    }
                } else if (end_mode == 5) {
                    for (usize j = 0; j < run_len; ++j) { re[j] = ev_re; im[j] = ev_im; }
                } else if (method_code == 1 && end_mode == 0) {
                    for (usize j = 0; j < run_len; ++j) { re[j] = cv; im[j] = cim; }
                } else {
                    fill_n(ma.begin(), ma.size(), u8{0});
                }
            } else {
                fill_n(ma.begin(), ma.size(), u8{0});
            }
            for (usize j = 0; j < run_len; ++j) {
                const usize lin = along2 ? (k + j * rows) : (k * run_len + j);
                out_re[lin] = re[j];
                if (is_complex && !out_im.empty()) out_im[lin] = im[j];
                if (!out_filled.empty()) {
                    const bool still_nan = is_nan(re[j]) || (is_complex && is_nan(im[j]));
                    out_filled[lin] = (ma[j] && !still_nan) ? u8{1} : u8{0};
                }
            }
            continue;
        }

        if (is_finite(max_gap) && run_len > 0) {
            usize j = 0;
            while (j < run_len) {
                if (!ma[j]) { ++j; continue; }
                usize e = j;
                while (e + 1 < run_len && ma[e + 1]) ++e;
                const f64 leftX = (j == 0) ? s_vec[0] : s_vec[j - 1];
                const f64 rightX = (e + 1 == run_len) ? s_vec[run_len - 1] : s_vec[e + 1];
                if (!(leftX + max_gap >= rightX)) {
                    for (usize q = j; q <= e; ++q) ma[q] = 0;
                }
                j = e + 1;
            }
        }

        ma_before.assign(ma.as_ref());
        usize indBeg = 0;
        while (indBeg < run_len && ma_before[indBeg]) ++indBeg;
        usize indEnd = (run_len > 0) ? (run_len - 1) : 0;
        if (run_len > 0 && ma_before[run_len - 1]) {
            while (indEnd > 0 && ma_before[indEnd]) --indEnd;
        }

        if (method_code == 11) {
            if (end_mode != 0) {
                for (usize j = 0; j < indBeg; ++j) ma[j] = 0;
                for (usize j = indEnd + 1; j < run_len; ++j) ma[j] = 0;
            }
            const f64 aSpan = fn_two_elem ? fn_a : (use_sp ? 0.5 * fn_a : floor(0.5 * fn_a));
            const f64 bSpan = fn_two_elem ? fn_b : (use_sp ? 0.5 * fn_b : floor(0.5 * fn_b));
            usize j0 = 0;
            while (j0 < run_len) {
                if (!ma[j0]) { ++j0; continue; }
                usize j1 = j0;
                while (j1 + 1 < run_len && ma[j1 + 1]) ++j1;
                Array<f64> xs_re(alloc), xs_im(alloc), ts(alloc), tq(alloc);
                for (usize q = 0; q < run_len; ++q) {
                    if (orig_miss[q]) continue;
                    bool inW = false;
                    if (use_sp) {
                        inW = ((s_vec[q] >= s_vec[j0] - aSpan) && (s_vec[q] < s_vec[j0])) ||
                              ((s_vec[q] > s_vec[j1]) && (s_vec[q] <= s_vec[j1] + bSpan));
                    } else {
                        const f64 q1 = as<f64>(q + 1);
                        const f64 g0 = as<f64>(j0 + 1);
                        const f64 g1 = as<f64>(j1 + 1);
                        inW = (q1 >= ceil(g0 - aSpan) && q1 <= g0 - 1.0) ||
                              (q1 >= g1 + 1.0 && q1 <= floor(g1 + bSpan));
                    }
                    if (inW) {
                        xs_re.push_back(orig_re[q]);
                        if (is_complex) xs_im.push_back(orig_im[q]);
                        ts.push_back(s_vec[q]);
                    }
                }
                const usize gap_len = j1 - j0 + 1;
                tq.reserve(gap_len);
                for (usize q = 0; q < gap_len; ++q) tq.push_back(s_vec[j0 + q]);
                Array<f64> y_re(alloc), y_im(alloc);
                if (!custom_fill(xs_re.as_ref(), xs_im.as_ref(), ts.as_ref(),
                                 tq.as_ref(), y_re, y_im)) {
                    return Error{ErrorCode::InvalidArgument};
                }
                for (usize q = 0; q < gap_len; ++q) {
                    const usize yi = (y_re.size() == 1) ? 0 : q;
                    re[j0 + q] = y_re[yi];
                    if (!y_im.empty()) im[j0 + q] = y_im[yi];
                }
                j0 = j1 + 1;
            }
        } else if (method_code == 1) {
            for (usize j = 0; j < run_len; ++j) {
                if (ma[j]) { re[j] = cv; im[j] = cim; }
            }
        } else if (method_code == 9 || method_code == 10) {
            const bool is_mean = (method_code == 9);
            Array<f64> winRe(alloc), winIm(alloc);
            for (usize j = 0; j < run_len; ++j) {
                if (!ma[j]) continue;
                winRe.clear();
                winIm.clear();
                if (use_sp) {
                    const f64 loS = s_vec[j] - hb_span;
                    const f64 hiS = s_vec[j] + hf_span;
                    for (usize q = 0; q < run_len; ++q) {
                        const bool inW = win_two_elem
                            ? (s_vec[q] >= loS && s_vec[q] <= hiS)
                            : (s_vec[q] >= loS && s_vec[q] < hiS);
                        if (inW && !orig_miss[q]) {
                            winRe.push_back(orig_re[q]);
                            if (is_complex) winIm.push_back(orig_im[q]);
                        }
                    }
                } else {
                    i64 lo = as<i64>(j) - hb;
                    if (lo < 0) lo = 0;
                    i64 hi = as<i64>(j) + hf;
                    if (hi > as<i64>(run_len) - 1) hi = as<i64>(run_len) - 1;
                    for (i64 q = lo; q <= hi; ++q) {
                        const usize qi = as<usize>(q);
                        if (!orig_miss[qi]) {
                            winRe.push_back(orig_re[qi]);
                            if (is_complex) winIm.push_back(orig_im[qi]);
                        }
                    }
                }
                if (winRe.empty()) continue;
                if (is_mean) {
                    f64 s = 0.0;
                    for (usize q = 0; q < winRe.size(); ++q) s += winRe[q];
                    re[j] = s / as<f64>(winRe.size());
                    if (is_complex) {
                        f64 si = 0.0;
                        for (usize q = 0; q < winIm.size(); ++q) si += winIm[q];
                        im[j] = si / as<f64>(winIm.size());
                    }
                } else {
                    sort(winRe.begin(), winRe.end());
                    const usize k2 = winRe.size();
                    re[j] = ((k2 % 2) == 1) ? winRe[k2 / 2]
                                            : 0.5 * (winRe[k2 / 2 - 1] + winRe[k2 / 2]);
                    if (is_complex) {
                        sort(winIm.begin(), winIm.end());
                        im[j] = ((k2 % 2) == 1) ? winIm[k2 / 2]
                                                : 0.5 * (winIm[k2 / 2 - 1] + winIm[k2 / 2]);
                    }
                }
            }
        } else {
            Array<f64> workRe(run_len, 0.0, alloc), workIm(run_len, 0.0, alloc);
            for (usize j = 0; j < run_len; ++j) {
                workRe[j] = orig_miss[j] ? nanv : orig_re[j];
                if (is_complex) workIm[j] = orig_miss[j] ? nanv : orig_im[j];
            }
            fill_interp(workRe);
            if (is_complex) fill_interp(workIm);
            for (usize j = 0; j < run_len; ++j) {
                if (ma[j]) {
                    re[j] = workRe[j];
                    if (is_complex) im[j] = workIm[j];
                }
            }
        }

        if (end_mode != 0 && (indBeg > 0 || indEnd + 1 < run_len)) {
            auto applyEnd = [&](usize j, bool leading) {
                if (end_mode == 1) {
                    re[j] = orig_re[j]; im[j] = orig_im[j]; ma[j] = 0;
                } else if (end_mode == 2) {
                    const usize src = leading ? indBeg : indEnd;
                    re[j] = orig_re[src]; im[j] = orig_im[src]; ma[j] = 1;
                } else if (end_mode == 3) {
                    if (leading) { re[j] = orig_re[j]; im[j] = orig_im[j]; ma[j] = 0; }
                    else { re[j] = orig_re[indEnd]; im[j] = orig_im[indEnd]; ma[j] = 1; }
                } else if (end_mode == 4) {
                    if (leading) { re[j] = orig_re[indBeg]; im[j] = orig_im[indBeg]; ma[j] = 1; }
                    else { re[j] = orig_re[j]; im[j] = orig_im[j]; ma[j] = 0; }
                } else if (end_mode == 5) {
                    re[j] = ev_re; im[j] = ev_im; ma[j] = 1;
                }
            };
            for (usize j = 0; j < indBeg; ++j) applyEnd(j, true);
            for (usize j = indEnd + 1; j < run_len; ++j) applyEnd(j, false);
        }

        for (usize j = 0; j < run_len; ++j) {
            const usize lin = along2 ? (k + j * rows) : (k * run_len + j);
            out_re[lin] = re[j];
            if (is_complex && !out_im.empty()) out_im[lin] = im[j];
            if (!out_filled.empty()) {
                const bool still_nan = is_nan(re[j]) || (is_complex && is_nan(im[j]));
                out_filled[lin] = (ma[j] && !still_nan) ? u8{1} : u8{0};
            }
        }
    }
    return Error{};
}

Error fillmissing_index_plan(usize rows, usize cols, bool along2, ArrayRef<u8> miss_in,
                             i32 method_code, i32 end_mode, ArrayRef<f64> sample_pts, f64 max_gap,
                             MutArrayRef<i64> out_src_lin, MutArrayRef<u8> out_fill_kind,
                             Allocator* alloc) {
    const usize run_len = along2 ? cols : rows;
    const usize n_runs = along2 ? rows : cols;
    const usize total = rows * cols;
    if (miss_in.size() != total || out_src_lin.size() != total || out_fill_kind.size() != total) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (total == 0u || run_len == 0u || n_runs == 0u) return Error{};

    const bool use_sp = !sample_pts.empty();
    Array<f64> s_vec(run_len, 0.0, alloc);
    for (usize j = 0u; j < run_len; ++j) {
        s_vec[j] = use_sp ? sample_pts[j] : as<f64>(j + 1u);
    }

    Array<u8> ma(run_len, u8{0}, alloc), orig_miss(run_len, u8{0}, alloc);
    Array<i64> prev_idx(run_len, i64{-1}, alloc), next_idx(run_len, i64{-1}, alloc);
    Array<i64> src_lin(run_len, i64{-1}, alloc);
    Array<u8> fill_kind(run_len, u8{0}, alloc);

    for (usize k = 0u; k < n_runs; ++k) {
        auto lin_at = [&](usize j) noexcept -> usize {
            return along2 ? (k + j * rows) : (k * run_len + j);
        };
        usize non_miss = 0u;
        for (usize j = 0u; j < run_len; ++j) {
            const usize lin = lin_at(j);
            orig_miss[j] = miss_in[lin];
            ma[j] = miss_in[lin];
            src_lin[j] = as<i64>(lin);
            fill_kind[j] = u8{0};
            if (!ma[j]) ++non_miss;
        }

        if (non_miss == 0u) {
            if (!is_finite(max_gap)) {
                if (end_mode == 5) {
                    for (usize j = 0u; j < run_len; ++j) fill_kind[j] = u8{2};
                } else if (method_code == 1 && end_mode == 0) {
                    for (usize j = 0u; j < run_len; ++j) fill_kind[j] = u8{1};
                }
            }
        } else {
            if (is_finite(max_gap)) {
                usize j = 0u;
                while (j < run_len) {
                    if (!ma[j]) { ++j; continue; }
                    usize e = j;
                    while (e + 1u < run_len && ma[e + 1u]) ++e;
                    const f64 left_x = (j == 0u) ? s_vec[0] : s_vec[j - 1u];
                    const f64 right_x = (e + 1u == run_len) ? s_vec[run_len - 1u] : s_vec[e + 1u];
                    if (!(left_x + max_gap >= right_x)) {
                        for (usize q = j; q <= e; ++q) ma[q] = u8{0};
                    }
                    j = e + 1u;
                }
            }

            usize ind_beg = 0u;
            while (ind_beg < run_len && ma[ind_beg]) ++ind_beg;
            usize ind_end = run_len - 1u;
            if (ma[run_len - 1u]) {
                while (ind_end > 0u && ma[ind_end]) --ind_end;
            }

            if (method_code == 1) {
                for (usize j = 0u; j < run_len; ++j) {
                    if (ma[j]) fill_kind[j] = u8{1};
                }
            } else {
                i64 last_good = -1;
                for (usize j = 0u; j < run_len; ++j) {
                    if (!orig_miss[j]) last_good = as<i64>(j);
                    prev_idx[j] = last_good;
                }
                i64 next_good = -1;
                for (usize j = run_len; j > 0u; --j) {
                    const usize jj = j - 1u;
                    if (!orig_miss[jj]) next_good = as<i64>(jj);
                    next_idx[jj] = next_good;
                }
                for (usize j = 0u; j < run_len; ++j) {
                    if (!ma[j]) continue;
                    i64 chosen = -1;
                    if (method_code == 2) chosen = prev_idx[j];
                    else if (method_code == 3) chosen = next_idx[j];
                    else {
                        const i64 pi = prev_idx[j], ni = next_idx[j];
                        if (pi >= 0 && ni >= 0) {
                            const f64 dp = s_vec[j] - s_vec[as<usize>(pi)];
                            const f64 dn = s_vec[as<usize>(ni)] - s_vec[j];
                            chosen = (dn <= dp) ? ni : pi;
                        } else {
                            chosen = (pi >= 0) ? pi : ni;
                        }
                    }
                    if (chosen >= 0) src_lin[j] = as<i64>(lin_at(as<usize>(chosen)));
                }
            }

            if (end_mode != 0 && (ind_beg > 0u || ind_end + 1u < run_len)) {
                auto apply_end = [&](usize j, bool leading) {
                    if (!ma[j] && !orig_miss[j]) return;
                    if (end_mode == 1) {
                        src_lin[j] = as<i64>(lin_at(j));
                        fill_kind[j] = u8{0};
                    } else if (end_mode == 2) {
                        src_lin[j] = as<i64>(lin_at(leading ? ind_beg : ind_end));
                        fill_kind[j] = u8{0};
                    } else if (end_mode == 3) {
                        src_lin[j] = as<i64>(lin_at(leading ? j : ind_end));
                        fill_kind[j] = u8{0};
                    } else if (end_mode == 4) {
                        src_lin[j] = as<i64>(lin_at(leading ? ind_beg : j));
                        fill_kind[j] = u8{0};
                    } else if (end_mode == 5) {
                        fill_kind[j] = u8{2};
                    }
                };
                for (usize j = 0u; j < ind_beg; ++j) apply_end(j, true);
                for (usize j = ind_end + 1u; j < run_len; ++j) apply_end(j, false);
            }
        }

        for (usize j = 0u; j < run_len; ++j) {
            const usize lin = lin_at(j);
            out_src_lin[lin] = src_lin[j];
            out_fill_kind[lin] = fill_kind[j];
        }
    }
    return Error{};
}

} // namespace stem::stats
