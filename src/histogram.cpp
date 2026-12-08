#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/memory.h"

using namespace keel;

namespace stem::stats {

namespace {

void append_colon(Array<f64>& e, f64 lo, f64 step, f64 hi) {
    if (step <= 0.0 || !is_finite(step)) {
        e.push_back(lo);
        return;
    }
    const f64 span = (hi - lo) / step;
    const f64 tol = 4.0 * Limits<f64>::kEpsilon * max(abs(span), 1.0);
    const i64 n = as<i64>(floor(span + tol));
    for (i64 i = 0; i <= n; ++i) {
        e.push_back(lo + as<f64>(i) * step);
    }
}

Array<f64> linspace_edges(f64 a, f64 b, i64 nbins, Allocator* alloc) {
    if (nbins < 1) nbins = 1;
    Array<f64> e(as<usize>(nbins) + 1u, alloc);
    for (i64 i = 0; i <= nbins; ++i) {
        e[as<usize>(i)] = a + (b - a) * (as<f64>(i) / as<f64>(nbins));
    }
    e[0u] = a;
    e[as<usize>(nbins)] = b;
    return e;
}

Array<f64> nice_edges(f64 left_edge, f64 bin_width, f64 right_edge, i64 nbins, Allocator* alloc) {
    if (nbins < 1) nbins = 1;
    if (!is_finite(bin_width)) {
        return linspace_edges(left_edge, right_edge, nbins, alloc);
    }
    Array<f64> e(as<usize>(nbins) + 1u, alloc);
    e[0u] = left_edge;
    for (i64 i = 1; i < nbins; ++i) {
        e[as<usize>(i)] = left_edge + as<f64>(i) * bin_width;
    }
    e[as<usize>(nbins)] = right_edge;
    return e;
}

Array<f64> binpicker(f64 xmin, f64 xmax, bool have_nbins, f64 nbins, f64 raw_bin_width,
                     Allocator* alloc) {
    static const f64 kSqrtEps = keel::sqrt(Limits<f64>::kEpsilon);
    const f64 dmax = Limits<f64>::kMax;
    const f64 xscale = max(abs(xmin), abs(xmax));
    const f64 xrange = xmax - xmin;
    raw_bin_width = max(raw_bin_width, keel::ulp(xscale));

    if (xrange > max(kSqrtEps * xscale, Limits<f64>::kMin)) {
        const f64 pow_of_ten = keel::pow(10.0, keel::floor(keel::log10(raw_bin_width)));
        const f64 rel_size = raw_bin_width / pow_of_ten;
        f64 bin_width = 0.0;
        f64 left_edge = 0.0;
        f64 right_edge = 0.0;
        f64 nbins_actual = 0.0;
        if (!have_nbins) {
            if      (rel_size < 1.5) bin_width = 1.0  * pow_of_ten;
            else if (rel_size < 2.5) bin_width = 2.0  * pow_of_ten;
            else if (rel_size < 4.0) bin_width = 3.0  * pow_of_ten;
            else if (rel_size < 7.5) bin_width = 5.0  * pow_of_ten;
            else                     bin_width = 10.0 * pow_of_ten;
            left_edge = max(min(bin_width * keel::floor(xmin / bin_width), xmin), -dmax);
            nbins_actual = max(1.0, keel::ceil((xmax - left_edge) / bin_width));
            right_edge = min(max(left_edge + nbins_actual * bin_width, xmax), dmax);
        } else {
            bin_width = pow_of_ten * keel::floor(rel_size);
            left_edge = max(min(bin_width * keel::floor(xmin / bin_width), xmin), -dmax);
            if (nbins > 1.0) {
                const f64 ll = (xmax - left_edge) / nbins;
                const f64 ul = (xmax - left_edge) / (nbins - 1.0);
                const f64 p10 = keel::pow(10.0, keel::floor(keel::log10(ul - ll)));
                bin_width = p10 * keel::ceil(ll / p10);
            }
            nbins_actual = nbins;
            right_edge = min(max(left_edge + nbins_actual * bin_width, xmax), dmax);
        }
        return nice_edges(left_edge, bin_width, right_edge, as<i64>(nbins_actual), alloc);
    }

    const f64 nb = have_nbins ? nbins : 1.0;
    const f64 bin_range = max(1.0, keel::ceil(nb * keel::ulp(xscale)));
    const f64 left_edge = keel::floor(2.0 * (xmin - bin_range / 4.0)) / 2.0;
    const f64 right_edge = keel::ceil(2.0 * (xmax + bin_range / 4.0)) / 2.0;
    return nice_edges(left_edge, (right_edge - left_edge) / nb, right_edge, as<i64>(nb), alloc);
}

Array<f64> binpickerbl(f64 dmin, f64 dmax, f64 minlimit, f64 maxlimit, f64 binwidth,
                       Allocator* alloc) {
    static const f64 kSqrtEps = keel::sqrt(Limits<f64>::kEpsilon);
    const f64 xscale = max(abs(dmin), abs(dmax));
    const f64 xrange = dmax - dmin;
    binwidth = max(binwidth, keel::ulp(xscale));
    if (xrange > max(kSqrtEps * xscale, Limits<f64>::kMin)) {
        const i64 nbins = max(i64{1}, as<i64>(keel::ceil((maxlimit - minlimit) / binwidth)));
        return linspace_edges(minlimit, maxlimit, nbins, alloc);
    }
    return Array<f64>({minlimit, maxlimit}, alloc);
}

Array<f64> integer_rule(f64 minx, f64 maxx, f64 data_min, f64 data_max, f64 data_scale,
                        bool hard_limits, f64 maximum_bins, Allocator* alloc) {
    const f64 data_range = data_max - data_min;
    f64 bw = 1.0;
    if (data_range > maximum_bins) {
        bw = keel::pow(10.0, keel::ceil(keel::log10(data_range / maximum_bins)));
    } else if (keel::ulp(data_scale) > 1.0) {
        bw = keel::pow(10.0, keel::ceil(keel::log10(keel::ulp(data_scale))));
    }

    Array<f64> e(alloc);
    if (!hard_limits) {
        const f64 mn = bw * keel::round(minx / bw);
        const f64 mx = bw * keel::round(maxx / bw);
        append_colon(e, keel::floor(mn) - 0.5 * bw, bw, keel::ceil(mx) + 0.5 * bw);
    } else {
        e.push_back(minx);
        append_colon(e, bw * keel::ceil(minx / bw) + 0.5, bw, bw * keel::floor(maxx / bw) - 0.5);
        e.push_back(maxx);
    }
    return e;
}

Array<f64> apply_bin_method(HistBinMethod m, ArrayRef<f64> xc, f64 minx, f64 maxx, bool hard,
                            f64 dmin, f64 dmax, Allocator* alloc) {
    const f64 data_scale = max(abs(dmin), abs(dmax));
    const f64 maxbins = 65536.0;
    const f64 n = as<f64>(xc.size());

    HistBinMethod eff = m;
    if (m == HistBinMethod::Auto) {
        bool integer_like = !xc.empty() && (maxx - minx) <= 50.0 &&
                            maxx <= 4503599627370496.0 && minx >= -4503599627370496.0;
        if (integer_like) {
            for (usize i = 0u; i < xc.size(); ++i) {
                if (keel::round(xc[i]) != xc[i]) {
                    integer_like = false;
                    break;
                }
            }
        }
        eff = integer_like ? HistBinMethod::Integers : HistBinMethod::Scott;
    }

    switch (eff) {
    case HistBinMethod::Integers:
        return integer_rule(minx, maxx, dmin, dmax, data_scale, hard, maxbins, alloc);
    case HistBinMethod::Scott: {
        const f64 sd = (xc.size() < 2u) ? 0.0 : stddev(xc, false);
        const f64 bw = 3.5 * sd / keel::pow(n, 1.0 / 3.0);
        return hard ? binpickerbl(dmin, dmax, minx, maxx, bw, alloc)
                    : binpicker(minx, maxx, false, 0.0, bw, alloc);
    }
    case HistBinMethod::Fd: {
        f64 bw = 1.0;
        if (xc.size() > 1u) {
            const auto iq_res = iqr(xc, alloc);
            const f64 iq_val = iq_res ? *iq_res : 0.0;
            const f64 iq = max(iq_val, (dmax - dmin) / 10.0);
            bw = 2.0 * iq * keel::pow(n, -1.0 / 3.0);
        }
        return hard ? binpickerbl(dmin, dmax, minx, maxx, bw, alloc)
                    : binpicker(minx, maxx, false, 0.0, bw, alloc);
    }
    case HistBinMethod::Sturges: {
        const i64 nb = max(i64{1}, as<i64>(keel::ceil(keel::log2(n) + 1.0)));
        if (hard) return linspace_edges(minx, maxx, nb, alloc);
        const f64 bw = (maxx - minx) / as<f64>(nb);
        return is_finite(bw) ? binpicker(minx, maxx, false, 0.0, bw, alloc)
                             : binpicker(minx, maxx, true, as<f64>(nb), bw, alloc);
    }
    case HistBinMethod::Sqrt: {
        const i64 nb = max(i64{1}, as<i64>(keel::ceil(keel::sqrt(n))));
        if (hard) return linspace_edges(minx, maxx, nb, alloc);
        const f64 bw = (maxx - minx) / as<f64>(nb);
        return is_finite(bw) ? binpicker(minx, maxx, false, 0.0, bw, alloc)
                             : binpicker(minx, maxx, true, as<f64>(nb), bw, alloc);
    }
    default:
        return binpicker(minx, maxx, false, 0.0, 0.0, alloc);
    }
}

bool edges_uniform(const f64* edges, usize n_edges, f64& out_step) noexcept {
    if (n_edges < 3u) return false;
    const f64 step = edges[1] - edges[0];
    if (!(step > 0.0)) return false;
    const f64 tol = abs(step) * 1e-12;
    for (usize i = 2u; i < n_edges; ++i) {
        if (abs((edges[i] - edges[i - 1u]) - step) > tol) return false;
    }
    out_step = step;
    return true;
}

[[nodiscard]] inline usize find_bin_uniform(f64 v, const f64* e, usize n_bins, f64 e0,
                                            f64 e_last, f64 inv_step) noexcept {
    if (v == e_last) return n_bins - 1u;
    usize bin = as<usize>((v - e0) * inv_step);
    if (bin >= n_bins) bin = n_bins - 1u;
    while (bin + 1u < n_bins && e[bin + 1u] <= v) ++bin;
    while (bin > 0u && v < e[bin]) --bin;
    return bin;
}

[[nodiscard]] inline usize find_bin_general(f64 v, const f64* e, usize n_edges, usize n_bins,
                                            f64 e_last) noexcept {
    if (v == e_last) return n_bins - 1u;
    if (n_bins <= 8u) {
        usize bin = 0u;
        while (bin + 1u < n_bins && e[bin + 1u] <= v) ++bin;
        return bin;
    }
    const f64* it = keel::upper_bound(e, e + n_edges, v);
    return as<usize>(it - e) - 1u;
}

[[nodiscard]] inline usize histc_bin(f64 v, const f64* e, usize n_edges) noexcept {
    if (is_nan(v) || v < e[0] || v > e[n_edges - 1u]) {
        return Limits<usize>::kMax;
    }
    if (v == e[n_edges - 1u]) return n_edges - 1u;
    const f64* it = keel::upper_bound(e, e + n_edges, v);
    return as<usize>(it - e) - 1u;
}

} // namespace

bool is_nondecreasing(ArrayRef<f64> x) noexcept {
    if (x.empty()) return true;
    if (is_nan(x[0])) return false;
    for (usize i = 1u; i < x.size(); ++i) {
        if (!(x[i] >= x[i - 1u])) return false;
    }
    return true;
}

Array<f64> hist_auto_edges(ArrayRef<f64> x, const HistBinSpec& spec, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<f64> xc(sa);
    xc.reserve(x.size());
    bool any = false;
    f64 dmin = 0.0;
    f64 dmax = 0.0;
    for (usize k = 0u; k < x.size(); ++k) {
        const f64 v = x[k];
        if (!is_finite(v)) continue;
        xc.push_back(v);
        if (!any) {
            dmin = dmax = v;
            any = true;
        } else {
            if (v < dmin) dmin = v;
            if (v > dmax) dmax = v;
        }
    }

    Array<f64> edges(sa);
    if (spec.has_bin_limits) {
        const f64 lo = spec.lim_lo;
        const f64 hi = spec.lim_hi;
        if (spec.has_num_bins) {
            const i64 n = max(i64{1}, as<i64>(spec.num_bins));
            edges.resize(as<usize>(n) + 1u);
            const f64 w = (hi - lo) / as<f64>(n);
            for (i64 i = 0; i < n; ++i) edges[as<usize>(i)] = lo + as<f64>(i) * w;
            edges[as<usize>(n)] = hi;
        } else if (spec.has_bin_width) {
            const f64 bw = max(spec.bin_width, (hi - lo) / 65536.0);
            append_colon(edges, lo, bw, hi);
            if (edges.empty() || edges.back() < hi || edges.size() == 1u) edges.push_back(hi);
        } else {
            Array<f64> xr(sa);
            f64 rmin = lo;
            f64 rmax = hi;
            for (usize i = 0u; i < xc.size(); ++i) {
                const f64 v = xc[i];
                if (v >= lo && v <= hi) {
                    xr.push_back(v);
                    if (xr.size() == 1u) {
                        rmin = rmax = v;
                    } else {
                        if (v < rmin) rmin = v;
                        if (v > rmax) rmax = v;
                    }
                }
            }
            edges = apply_bin_method(spec.method, xr.as_ref(), lo, hi, true, rmin, rmax, sa);
        }
    } else if (spec.has_num_bins) {
        const i64 n = max(i64{1}, as<i64>(spec.num_bins));
        if (!any) {
            edges.resize(as<usize>(n) + 1u);
            for (i64 i = 0; i <= n; ++i) edges[as<usize>(i)] = as<f64>(i);
        } else {
            edges = binpicker(dmin, dmax, true, as<f64>(n), (dmax - dmin) / as<f64>(n), sa);
        }
    } else if (spec.has_bin_width) {
        const f64 bw = spec.bin_width;
        if (!any) {
            edges = Array<f64>({0.0, bw}, sa);
        } else {
            const f64 xrange = dmax - dmin;
            f64 bin_width = bw;
            f64 left_edge = bin_width * keel::floor(dmin / bin_width);
            i64 nbins = max(i64{1}, as<i64>(keel::ceil((dmax - left_edge) / bin_width)));
            const f64 maxbins = 65536.0;
            if (as<f64>(nbins) > maxbins) {
                nbins = as<i64>(maxbins);
                bin_width = xrange / (maxbins - 1.0);
                left_edge = bin_width * keel::floor(dmin / bin_width);
                if (dmax <= left_edge + as<f64>(nbins - 1) * bin_width) {
                    bin_width = xrange / maxbins;
                    left_edge = dmin;
                }
            }
            edges.resize(as<usize>(nbins) + 1u);
            for (i64 i = 0; i <= nbins; ++i) edges[as<usize>(i)] = left_edge + as<f64>(i) * bin_width;
            if (edges.back() < dmax) edges.back() = dmax;
        }
    } else {
        if (!any) {
            edges = (spec.method == HistBinMethod::Integers) ? Array<f64>({-0.5, 0.5}, sa)
                                                             : Array<f64>({0.0, 1.0}, sa);
        } else {
            edges = apply_bin_method(spec.method, xc.as_ref(), dmin, dmax, false, dmin, dmax, sa);
        }
    }

    return Array<f64>(edges.as_ref(), alloc);
}

Error histcounts_1d(ArrayRef<f64> x, ArrayRef<f64> edges, HistNorm norm,
                    MutArrayRef<f64> out_counts, MutArrayRef<f64> out_bin_1based) noexcept {
    const usize n_edges = edges.size();
    if (n_edges < 2u || !is_nondecreasing(edges)) return Error{ErrorCode::InvalidArgument};
    const usize n_bins = n_edges - 1u;
    if (out_counts.size() != n_bins) return Error{ErrorCode::InvalidArgument};
    if (!out_bin_1based.empty() && out_bin_1based.size() != x.size()) {
        return Error{ErrorCode::InvalidArgument};
    }

    f64* c = out_counts.data();
    fill_n(c, n_bins, 0.0);

    const usize n = x.size();
    const f64* xp = x.data();
    const f64* e = edges.data();
    const f64 e0 = e[0];
    const f64 e_last = e[n_bins];
    f64* bp = out_bin_1based.empty() ? nullptr : out_bin_1based.data();

    if (n > 0u) {
        f64 step = 0.0;
        if (edges_uniform(e, n_edges, step)) {
            const f64 inv_step = 1.0 / step;
            for (usize i = 0u; i < n; ++i) {
                const f64 v = xp[i];
                if (v >= e0 && v <= e_last) {
                    const usize bin = find_bin_uniform(v, e, n_bins, e0, e_last, inv_step);
                    c[bin] += 1.0;
                    if (bp != nullptr) bp[i] = as<f64>(bin + 1u);
                } else if (bp != nullptr) {
                    bp[i] = 0.0;
                }
            }
        } else {
            for (usize i = 0u; i < n; ++i) {
                const f64 v = xp[i];
                if (v >= e0 && v <= e_last) {
                    const usize bin = find_bin_general(v, e, n_edges, n_bins, e_last);
                    c[bin] += 1.0;
                    if (bp != nullptr) bp[i] = as<f64>(bin + 1u);
                } else if (bp != nullptr) {
                    bp[i] = 0.0;
                }
            }
        }
    }

    const f64 nf = as<f64>(n);
    switch (norm) {
    case HistNorm::Count:
        break;
    case HistNorm::Probability:
        if (n > 0u) {
            for (usize i = 0u; i < n_bins; ++i) c[i] /= nf;
        }
        break;
    case HistNorm::CountDensity:
        for (usize i = 0u; i < n_bins; ++i) c[i] /= (e[i + 1u] - e[i]);
        break;
    case HistNorm::Pdf:
        if (n > 0u) {
            for (usize i = 0u; i < n_bins; ++i) c[i] /= (nf * (e[i + 1u] - e[i]));
        }
        break;
    case HistNorm::CumCount: {
        f64 acc = 0.0;
        for (usize i = 0u; i < n_bins; ++i) {
            acc += c[i];
            c[i] = acc;
        }
        break;
    }
    case HistNorm::Cdf: {
        f64 acc = 0.0;
        for (usize i = 0u; i < n_bins; ++i) {
            acc += c[i];
            c[i] = (n > 0u) ? (acc / nf) : 0.0;
        }
        break;
    }
    }
    return Error::ok();
}

Error discretize_1d(ArrayRef<f64> x, ArrayRef<f64> edges,
                    MutArrayRef<f64> out_bins_1based) noexcept {
    const usize n_edges = edges.size();
    if (n_edges < 2u || !is_nondecreasing(edges)) return Error{ErrorCode::InvalidArgument};
    if (out_bins_1based.size() != x.size()) return Error{ErrorCode::InvalidArgument};
    const usize n = x.size();
    if (n == 0u) return Error::ok();

    const usize n_bins = n_edges - 1u;
    const f64* xp = x.data();
    const f64* e = edges.data();
    const f64 e0 = e[0];
    const f64 e_last = e[n_bins];
    f64* dst = out_bins_1based.data();

    f64 step = 0.0;
    if (edges_uniform(e, n_edges, step)) {
        const f64 inv_step = 1.0 / step;
        for (usize i = 0u; i < n; ++i) {
            const f64 v = xp[i];
            dst[i] = (v >= e0 && v <= e_last)
                         ? as<f64>(find_bin_uniform(v, e, n_bins, e0, e_last, inv_step) + 1u)
                         : kNaN;
        }
    } else {
        for (usize i = 0u; i < n; ++i) {
            const f64 v = xp[i];
            dst[i] = (v >= e0 && v <= e_last)
                         ? as<f64>(find_bin_general(v, e, n_edges, n_bins, e_last) + 1u)
                         : kNaN;
        }
    }
    return Error::ok();
}

Error histc_1d(ArrayRef<f64> x, ArrayRef<f64> edges, MutArrayRef<f64> out_counts,
               MutArrayRef<f64> out_bin_1based) noexcept {
    const usize n_edges = edges.size();
    if (n_edges < 2u || !is_nondecreasing(edges)) return Error{ErrorCode::InvalidArgument};
    if (out_counts.size() != n_edges) return Error{ErrorCode::InvalidArgument};
    if (!out_bin_1based.empty() && out_bin_1based.size() != x.size()) {
        return Error{ErrorCode::InvalidArgument};
    }

    f64* dst = out_counts.data();
    fill_n(dst, n_edges, 0.0);
    const f64* e = edges.data();
    const f64* xp = x.data();
    f64* bp = out_bin_1based.empty() ? nullptr : out_bin_1based.data();
    for (usize i = 0u; i < x.size(); ++i) {
        const usize b = histc_bin(xp[i], e, n_edges);
        if (b != Limits<usize>::kMax) {
            dst[b] += 1.0;
            if (bp != nullptr) bp[i] = as<f64>(b + 1u);
        } else if (bp != nullptr) {
            bp[i] = 0.0;
        }
    }
    return Error::ok();
}

Error histc_2d(MatRef<f64> x, ArrayRef<f64> edges, i32 dim, MutMatRef<f64> out_counts,
               MutArrayRef<f64> out_bin_1based) noexcept {
    const usize n_edges = edges.size();
    if (n_edges < 2u || !is_nondecreasing(edges)) return Error{ErrorCode::InvalidArgument};
    if (dim != 1 && dim != 2) return Error{ErrorCode::InvalidArgument};
    const usize rows = x.rows();
    const usize cols = x.cols();
    const usize expected_r = (dim == 2) ? rows : n_edges;
    const usize expected_c = (dim == 2) ? n_edges : cols;
    if (out_counts.rows() != expected_r || out_counts.cols() != expected_c) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize total_in = rows * cols;
    if (!out_bin_1based.empty() && out_bin_1based.size() != total_in) {
        return Error{ErrorCode::InvalidArgument};
    }

    f64* dst = out_counts.data();
    const usize total_out = expected_r * expected_c;
    if (total_out > 0u) fill_n(dst, total_out, 0.0);
    if (total_in == 0u) return Error::ok();

    const f64* xp = x.data();
    const f64* e = edges.data();
    f64* bp = out_bin_1based.empty() ? nullptr : out_bin_1based.data();
    if (dim == 2) {
        for (usize c = 0u; c < cols; ++c) {
            for (usize r = 0u; r < rows; ++r) {
                const usize lin = c * rows + r;
                const usize b = histc_bin(xp[lin], e, n_edges);
                if (b != Limits<usize>::kMax) {
                    dst[b * rows + r] += 1.0;
                    if (bp != nullptr) bp[lin] = as<f64>(b + 1u);
                } else if (bp != nullptr) {
                    bp[lin] = 0.0;
                }
            }
        }
    } else {
        for (usize c = 0u; c < cols; ++c) {
            for (usize r = 0u; r < rows; ++r) {
                const usize lin = c * rows + r;
                const usize b = histc_bin(xp[lin], e, n_edges);
                if (b != Limits<usize>::kMax) {
                    dst[c * n_edges + b] += 1.0;
                    if (bp != nullptr) bp[lin] = as<f64>(b + 1u);
                } else if (bp != nullptr) {
                    bp[lin] = 0.0;
                }
            }
        }
    }
    return Error::ok();
}

Error histc_strided(ArrayRef<f64> x, ArrayRef<f64> edges,
                    usize outer, usize dim_len, usize inner,
                    MutArrayRef<f64> out_counts,
                    MutArrayRef<f64> out_bin_1based) noexcept {
    const usize n_edges = edges.size();
    if (n_edges < 2u || !is_nondecreasing(edges)) return Error{ErrorCode::InvalidArgument};
    const usize total_in = outer * dim_len * inner;
    const usize total_out = outer * n_edges * inner;
    if (x.size() != total_in || out_counts.size() != total_out) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_bin_1based.empty() && out_bin_1based.size() != total_in) {
        return Error{ErrorCode::InvalidArgument};
    }

    f64* dst = out_counts.data();
    if (total_out > 0u) fill_n(dst, total_out, 0.0);
    if (total_in == 0u) return Error::ok();

    const f64* xp = x.data();
    const f64* e = edges.data();
    f64* bp = out_bin_1based.empty() ? nullptr : out_bin_1based.data();
    for (usize o = 0u; o < outer; ++o) {
        const usize in_base = o * dim_len * inner;
        const usize out_base = o * n_edges * inner;
        for (usize d = 0u; d < dim_len; ++d) {
            for (usize i = 0u; i < inner; ++i) {
                const usize lin = in_base + d * inner + i;
                const usize b = histc_bin(xp[lin], e, n_edges);
                if (b != Limits<usize>::kMax) {
                    dst[out_base + b * inner + i] += 1.0;
                    if (bp != nullptr) bp[lin] = as<f64>(b + 1u);
                } else if (bp != nullptr) {
                    bp[lin] = 0.0;
                }
            }
        }
    }
    return Error::ok();
}

namespace {

[[nodiscard]] inline usize find_bin_general_right(f64 v, const f64* e, usize n_edges,
                                                  usize n_bins, f64 e0) noexcept {
    if (v == e0) return usize{0};
    if (n_bins <= 8u) {
        usize bin = 0u;
        while (bin + 1u < n_bins && e[bin + 1u] < v) ++bin;
        return bin;
    }
    const f64* it = keel::lower_bound(e, e + n_edges, v);
    const usize pos = as<usize>(it - e);
    return (pos > 0u) ? (pos - 1u) : usize{0};
}

[[nodiscard]] inline usize find_bin_uniform_right(f64 v, const f64* e, usize n_bins,
                                                  f64 e0, f64 inv_step) noexcept {
    if (v == e0) return usize{0};
    usize bin = as<usize>((v - e0) * inv_step);
    if (bin >= n_bins) bin = n_bins - 1u;
    while (bin + 1u < n_bins && e[bin + 1u] < v) ++bin;
    while (bin > 0u && v <= e[bin]) --bin;
    return bin;
}

} // namespace

Error discretize_1d_ex(ArrayRef<f64> x, ArrayRef<f64> edges, bool included_right,
                       MutArrayRef<f64> out_bins_1based) noexcept {
    if (!included_right) {
        return discretize_1d(x, edges, out_bins_1based);
    }
    const usize n_edges = edges.size();
    if (n_edges < 2u || !is_nondecreasing(edges)) return Error{ErrorCode::InvalidArgument};
    if (out_bins_1based.size() != x.size()) return Error{ErrorCode::InvalidArgument};
    const usize n = x.size();
    if (n == 0u) return Error::ok();

    const usize n_bins = n_edges - 1u;
    const f64* xp = x.data();
    const f64* e = edges.data();
    const f64 e0 = e[0];
    const f64 e_last = e[n_bins];
    f64* dst = out_bins_1based.data();

    f64 step = 0.0;
    if (edges_uniform(e, n_edges, step)) {
        const f64 inv_step = 1.0 / step;
        for (usize i = 0u; i < n; ++i) {
            const f64 v = xp[i];
            dst[i] = (v >= e0 && v <= e_last)
                         ? as<f64>(find_bin_uniform_right(v, e, n_bins, e0, inv_step) + 1u)
                         : kNaN;
        }
    } else {
        for (usize i = 0u; i < n; ++i) {
            const f64 v = xp[i];
            dst[i] = (v >= e0 && v <= e_last)
                         ? as<f64>(find_bin_general_right(v, e, n_edges, n_bins, e0) + 1u)
                         : kNaN;
        }
    }
    return Error::ok();
}

Array<f64> discretize_auto_edges(ArrayRef<f64> x, usize n_bins, Allocator* alloc) {
    HistBinSpec spec;
    spec.has_num_bins = true;
    spec.num_bins = as<f64>(max<usize>(n_bins, 1u));
    return hist_auto_edges(x, spec, alloc);
}

Error discretize_values_f64(ArrayRef<f64> bins_1based, ArrayRef<f64> values,
                            MutArrayRef<f64> out) noexcept {
    if (bins_1based.size() != out.size()) return Error{ErrorCode::InvalidArgument};
    const usize n = bins_1based.size();
    const usize nv = values.size();
    for (usize i = 0u; i < n; ++i) {
        const f64 b = bins_1based[i];
        if (is_nan(b)) {
            out[i] = kNaN;
        } else {
            const usize idx = as<usize>(b);
            if (idx == 0u || idx > nv) return Error{ErrorCode::InvalidArgument};
            out[i] = values[idx - 1u];
        }
    }
    return Error::ok();
}

Error histcounts2_auto_edges(ArrayRef<f64> x, ArrayRef<f64> y,
                             const Hist2BinSpec& spec,
                             Array<f64>& out_xedges,
                             Array<f64>& out_yedges,
                             Allocator* alloc) {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    HistBinSpec sx;
    sx.method = spec.x_method;
    sx.has_num_bins = spec.has_num_bins;
    sx.num_bins = spec.num_bins_x;
    sx.has_bin_width = spec.has_bin_width;
    sx.bin_width = spec.bin_width_x;
    sx.has_bin_limits = spec.has_x_limits;
    sx.lim_lo = spec.x_lim_lo;
    sx.lim_hi = spec.x_lim_hi;

    HistBinSpec sy;
    sy.method = spec.y_method;
    sy.has_num_bins = spec.has_num_bins;
    sy.num_bins = spec.num_bins_y;
    sy.has_bin_width = spec.has_bin_width;
    sy.bin_width = spec.bin_width_y;
    sy.has_bin_limits = spec.has_y_limits;
    sy.lim_lo = spec.y_lim_lo;
    sy.lim_hi = spec.y_lim_hi;

    out_xedges = hist_auto_edges(x, sx, alloc);
    out_yedges = hist_auto_edges(y, sy, alloc);
    return Error::ok();
}

Error histcounts2_2d(ArrayRef<f64> x, ArrayRef<f64> y,
                     ArrayRef<f64> xedges, ArrayRef<f64> yedges,
                     HistNorm norm,
                     MutMatRef<f64> out_counts,
                     MutArrayRef<f64> out_binx_1based,
                     MutArrayRef<f64> out_biny_1based) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    const usize nxe = xedges.size();
    const usize nye = yedges.size();
    if (nxe < 2u || nye < 2u || !is_nondecreasing(xedges) || !is_nondecreasing(yedges)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize nx = nxe - 1u;
    const usize ny = nye - 1u;
    if (out_counts.rows() != nx || out_counts.cols() != ny) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = x.size();
    if (!out_binx_1based.empty() && out_binx_1based.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_biny_1based.empty() && out_biny_1based.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }

    f64* c = out_counts.data();
    fill_n(c, nx * ny, 0.0);

    const f64* xp = x.data();
    const f64* yp = y.data();
    const f64* xe = xedges.data();
    const f64* ye = yedges.data();
    const f64 xe0 = xe[0];
    const f64 xe_last = xe[nx];
    const f64 ye0 = ye[0];
    const f64 ye_last = ye[ny];
    f64* bxp = out_binx_1based.empty() ? nullptr : out_binx_1based.data();
    f64* byp = out_biny_1based.empty() ? nullptr : out_biny_1based.data();

    f64 xstep = 0.0;
    f64 ystep = 0.0;
    const bool x_uni = edges_uniform(xe, nxe, xstep);
    const bool y_uni = edges_uniform(ye, nye, ystep);
    const f64 x_inv = x_uni ? (1.0 / xstep) : 0.0;
    const f64 y_inv = y_uni ? (1.0 / ystep) : 0.0;

    for (usize i = 0u; i < n; ++i) {
        const f64 vx = xp[i];
        const f64 vy = yp[i];
        const bool x_ok = (vx >= xe0 && vx <= xe_last);
        const bool y_ok = (vy >= ye0 && vy <= ye_last);
        if (x_ok && y_ok) {
            const usize bx = x_uni ? find_bin_uniform(vx, xe, nx, xe0, xe_last, x_inv)
                                   : find_bin_general(vx, xe, nxe, nx, xe_last);
            const usize by = y_uni ? find_bin_uniform(vy, ye, ny, ye0, ye_last, y_inv)
                                   : find_bin_general(vy, ye, nye, ny, ye_last);
            c[bx + by * nx] += 1.0;
            if (bxp != nullptr) bxp[i] = as<f64>(bx + 1u);
            if (byp != nullptr) byp[i] = as<f64>(by + 1u);
        } else {
            if (bxp != nullptr) bxp[i] = 0.0;
            if (byp != nullptr) byp[i] = 0.0;
        }
    }

    const f64 nf = as<f64>(n);
    switch (norm) {
    case HistNorm::Count:
        break;
    case HistNorm::Probability:
        if (n > 0u) {
            for (usize i = 0u; i < nx * ny; ++i) c[i] /= nf;
        }
        break;
    case HistNorm::CountDensity:
        for (usize j = 0u; j < ny; ++j) {
            const f64 dy = ye[j + 1u] - ye[j];
            for (usize i = 0u; i < nx; ++i) {
                c[i + j * nx] /= ((xe[i + 1u] - xe[i]) * dy);
            }
        }
        break;
    case HistNorm::Pdf:
        if (n > 0u) {
            for (usize j = 0u; j < ny; ++j) {
                const f64 dy = ye[j + 1u] - ye[j];
                for (usize i = 0u; i < nx; ++i) {
                    c[i + j * nx] /= (nf * (xe[i + 1u] - xe[i]) * dy);
                }
            }
        }
        break;
    case HistNorm::CumCount:
    case HistNorm::Cdf: {
        for (usize j = 0u; j < ny; ++j) {
            for (usize i = 1u; i < nx; ++i) {
                c[i + j * nx] += c[(i - 1u) + j * nx];
            }
        }
        for (usize j = 1u; j < ny; ++j) {
            for (usize i = 0u; i < nx; ++i) {
                c[i + j * nx] += c[i + (j - 1u) * nx];
            }
        }
        if (norm == HistNorm::Cdf) {
            for (usize i = 0u; i < nx * ny; ++i) {
                c[i] = (n > 0u) ? (c[i] / nf) : 0.0;
            }
        }
        break;
    }
    }
    return Error::ok();
}

} // namespace stem::stats
