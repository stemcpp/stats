#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/math.h"
#include "keel/random.h"

using namespace keel;

namespace stem::stats {

namespace {

inline bool mul_overflows(usize a, usize b) noexcept {
    return a != 0u && b > Limits<usize>::kMax / a;
}

inline f64 dist_pair_row(const f64* a, const f64* b, usize d, DistanceMetric m, f64 p) noexcept {
    switch (m) {
        case DistanceMetric::Euclidean: {
            f64 scale = 0.0;
            for (usize k = 0; k < d; ++k) {
                const f64 ad = keel::abs(a[k] - b[k]);
                if (is_nan(ad)) return Limits<f64>::quiet_nan();
                if (ad > scale) scale = ad;
            }
            if (scale == 0.0 || is_inf(scale)) return scale;
            const f64 inv_s = 1.0 / scale;
            f64 s = 0.0;
            for (usize k = 0; k < d; ++k) {
                const f64 diff = (a[k] - b[k]) * inv_s;
                s += diff * diff;
            }
            return scale * keel::sqrt(s);
        }
        case DistanceMetric::SqEuclidean: {
            f64 s = 0.0;
            for (usize k = 0; k < d; ++k) {
                const f64 diff = a[k] - b[k];
                s += diff * diff;
            }
            return s;
        }
        case DistanceMetric::Cityblock: {
            f64 s = 0.0;
            for (usize k = 0; k < d; ++k) s += keel::abs(a[k] - b[k]);
            return s;
        }
        case DistanceMetric::Chebychev: {
            f64 mv = 0.0;
            for (usize k = 0; k < d; ++k) {
                const f64 diff = keel::abs(a[k] - b[k]);
                if (is_nan(diff)) return Limits<f64>::quiet_nan();
                if (diff > mv) mv = diff;
            }
            return mv;
        }
        case DistanceMetric::Minkowski: {
            f64 scale = 0.0;
            for (usize k = 0; k < d; ++k) {
                const f64 ad = keel::abs(a[k] - b[k]);
                if (is_nan(ad)) return Limits<f64>::quiet_nan();
                if (ad > scale) scale = ad;
            }
            if (scale == 0.0 || is_inf(scale) || is_inf(p)) return scale;
            const f64 inv_s = 1.0 / scale;
            f64 s = 0.0;
            for (usize k = 0; k < d; ++k) s += keel::pow(keel::abs(a[k] - b[k]) * inv_s, p);
            return scale * keel::pow(s, 1.0 / p);
        }
        case DistanceMetric::Cosine: {
            f64 xy = 0.0;
            f64 xx = 0.0;
            f64 yy = 0.0;
            for (usize k = 0; k < d; ++k) {
                xy += a[k] * b[k];
                xx += a[k] * a[k];
                yy += b[k] * b[k];
            }
            const f64 denom = keel::sqrt(xx) * keel::sqrt(yy);
            if (!(denom > 0.0)) return Limits<f64>::quiet_nan();
            const f64 dist = 1.0 - xy / denom;
            return is_nan(dist) ? dist : clamp(dist, 0.0, 2.0);
        }
        case DistanceMetric::Correlation: {
            if (d == 0) return Limits<f64>::quiet_nan();
            f64 ma = 0.0;
            f64 mb = 0.0;
            for (usize k = 0; k < d; ++k) {
                ma += a[k];
                mb += b[k];
            }
            ma /= as<f64>(d);
            mb /= as<f64>(d);
            f64 ab = 0.0;
            f64 aa = 0.0;
            f64 bb = 0.0;
            for (usize k = 0; k < d; ++k) {
                const f64 da = a[k] - ma;
                const f64 db = b[k] - mb;
                ab += da * db;
                aa += da * da;
                bb += db * db;
            }
            const f64 denom = keel::sqrt(aa) * keel::sqrt(bb);
            if (!(denom > 0.0)) return Limits<f64>::quiet_nan();
            const f64 dist = 1.0 - ab / denom;
            return is_nan(dist) ? dist : clamp(dist, 0.0, 2.0);
        }
        case DistanceMetric::Hamming: {
            if (d == 0) return 0.0;
            usize diff = 0;
            for (usize k = 0; k < d; ++k) {
                if (a[k] != b[k]) ++diff;
            }
            return as<f64>(diff) / as<f64>(d);
        }
        case DistanceMetric::Jaccard: {
            usize diff = 0;
            usize considered = 0;
            for (usize k = 0; k < d; ++k) {
                if (is_nan(a[k]) || is_nan(b[k])) return Limits<f64>::quiet_nan();
                if (a[k] != 0.0 || b[k] != 0.0) {
                    ++considered;
                    if (a[k] != b[k]) ++diff;
                }
            }
            return (considered > 0) ? (as<f64>(diff) / as<f64>(considered))
                                    : Limits<f64>::quiet_nan();
        }
        default: {
            f64 s = 0.0;
            for (usize k = 0; k < d; ++k) {
                const f64 diff = a[k] - b[k];
                s += diff * diff;
            }
            return keel::sqrt(s);
        }
    }
}

void col_to_row_major(MatRef<f64> x, Array<f64>& out_row) {
    const usize n = x.rows();
    const usize d = x.cols();
    out_row.resize(n * d);
    for (usize r = 0; r < n; ++r) {
        for (usize c = 0; c < d; ++c) {
            out_row[r * d + c] = x(r, c);
        }
    }
}

} // namespace

Result<PamStepResult> kmedoids_pam_step(MatRef<f64> x, ArrayRef<i32> init_medoids, i32 max_iter,
                                        DistanceMetric metric, f64 minkowski_p,
                                        MutArrayRef<i32> out_idx, MutArrayRef<i32> out_medoids,
                                        MutArrayRef<f64> out_sumd, Allocator* alloc) {
    const usize n = x.rows();
    const usize d = x.cols();
    const usize k_cnt = init_medoids.size();
    if (n == 0 || d == 0 || k_cnt == 0 || k_cnt > n || out_idx.size() != n ||
        out_medoids.size() != k_cnt || out_sumd.size() != k_cnt) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (metric == DistanceMetric::Minkowski && !(minkowski_p > 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (max_iter <= 0) max_iter = 100;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> xv(sa);
    col_to_row_major(x, xv);

    for (usize k = 0; k < k_cnt; ++k) {
        if (init_medoids[k] < 0 || as<usize>(init_medoids[k]) >= n) {
            return Error{ErrorCode::InvalidArgument};
        }
        out_medoids[k] = init_medoids[k];
    }

    Array<i32> members(sa);
    members.reserve(n);
    i32 iters = 0;
    bool last_changed = false;

    for (i32 iter = 0; iter < max_iter; ++iter) {
        ++iters;
        for (usize k = 0; k < k_cnt; ++k) out_sumd[k] = 0.0;
        for (usize i = 0; i < n; ++i) {
            i32 best = 0;
            f64 bd = Limits<f64>::infinity();
            for (usize k = 0; k < k_cnt; ++k) {
                const f64 dist = dist_pair_row(&xv[i * d], &xv[as<usize>(out_medoids[k]) * d], d,
                                               metric, minkowski_p);
                if (dist < bd) {
                    bd = dist;
                    best = as<i32>(k);
                }
            }
            out_idx[i] = best;
            out_sumd[as<usize>(best)] += bd;
        }

        bool changed = false;
        for (usize k = 0; k < k_cnt; ++k) {
            members.clear();
            for (usize i = 0; i < n; ++i) {
                if (out_idx[i] == as<i32>(k)) members.push_back(as<i32>(i));
            }
            if (members.empty()) continue;

            i32 new_med = out_medoids[k];
            f64 best_sum = Limits<f64>::infinity();
            for (usize ci = 0; ci < members.size(); ++ci) {
                const i32 cand = members[ci];
                f64 s = 0.0;
                for (usize pi = 0; pi < members.size(); ++pi) {
                    const i32 pt = members[pi];
                    s += dist_pair_row(&xv[as<usize>(cand) * d], &xv[as<usize>(pt) * d], d, metric,
                                       minkowski_p);
                }
                if (s < best_sum) {
                    best_sum = s;
                    new_med = cand;
                }
            }
            if (new_med != out_medoids[k]) {
                out_medoids[k] = new_med;
                changed = true;
            }
        }
        last_changed = changed;
        if (!changed) break;
    }

    // Ensure final assignment matches final medoids if max_iter ended right after a swap.
    f64 total = 0.0;
    for (usize k = 0; k < k_cnt; ++k) out_sumd[k] = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (last_changed) {
            i32 best = 0;
            f64 bd = Limits<f64>::infinity();
            for (usize k = 0; k < k_cnt; ++k) {
                const f64 dist = dist_pair_row(&xv[i * d], &xv[as<usize>(out_medoids[k]) * d], d,
                                               metric, minkowski_p);
                if (dist < bd) {
                    bd = dist;
                    best = as<i32>(k);
                }
            }
            out_idx[i] = best;
            out_sumd[as<usize>(best)] += bd;
            total += bd;
        } else {
            const usize k = as<usize>(out_idx[i]);
            const f64 dist = dist_pair_row(&xv[i * d], &xv[as<usize>(out_medoids[k]) * d], d,
                                           metric, minkowski_p);
            out_sumd[k] += dist;
            total += dist;
        }
    }
    return PamStepResult{total, iters};
}

Error dbscan(MatRef<f64> x, f64 eps, i32 minpts, DistanceMetric metric, f64 minkowski_p,
             bool precomputed, MutArrayRef<i32> out_labels, MutArrayRef<u8> out_core,
             Allocator* alloc) {
    if (!(eps > 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!precomputed && metric == DistanceMetric::Minkowski && !(minkowski_p > 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (x.empty()) {
        return (out_labels.empty() && out_core.empty()) ? Error::ok()
                                                        : Error{ErrorCode::InvalidArgument};
    }
    const usize n = x.rows();
    const usize d = x.cols();
    if (out_labels.size() != n || out_core.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (precomputed && d != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (minpts <= 0) minpts = 1;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> xv(sa);
    if (!precomputed) col_to_row_major(x, xv);

    auto neighbours = [&](usize i, Array<i32>& out) {
        out.clear();
        for (usize j = 0; j < n; ++j) {
            if (j == i) {
                out.push_back(as<i32>(j));
                continue;
            }
            const f64 dist =
                precomputed ? x(i, j) : dist_pair_row(&xv[i * d], &xv[j * d], d, metric, minkowski_p);
            if (dist <= eps) out.push_back(as<i32>(j));
        }
    };

    constexpr i32 kUnvisited = -2;
    for (usize i = 0; i < n; ++i) {
        out_labels[i] = kUnvisited;
        out_core[i] = 0;
    }

    i32 next_cluster = 0;
    Array<i32> nbrs(sa);
    Array<i32> qn(sa);
    Array<i32> seeds(sa);
    Array<u8> in_seeds(n, u8{0}, sa);
    nbrs.reserve(64);
    qn.reserve(64);
    seeds.reserve(n);

    for (usize i = 0; i < n; ++i) {
        if (out_labels[i] != kUnvisited) continue;
        neighbours(i, nbrs);
        if (as<i32>(nbrs.size()) < minpts) {
            out_labels[i] = -1;
            continue;
        }
        const i32 cluster = next_cluster++;
        out_labels[i] = cluster;
        out_core[i] = 1;

        seeds.clear();
        for (usize m = 0; m < nbrs.size(); ++m) {
            const usize u = as<usize>(nbrs[m]);
            if (u != i && !in_seeds[u]) {
                in_seeds[u] = 1u;
                seeds.push_back(nbrs[m]);
            }
        }
        for (usize s = 0; s < seeds.size(); ++s) {
            const usize qu = as<usize>(seeds[s]);
            if (out_labels[qu] == -1) out_labels[qu] = cluster;
            if (out_labels[qu] != kUnvisited) continue;
            out_labels[qu] = cluster;
            neighbours(qu, qn);
            if (as<i32>(qn.size()) >= minpts) {
                out_core[qu] = 1;
                for (usize m = 0; m < qn.size(); ++m) {
                    const usize nbu = as<usize>(qn[m]);
                    if ((out_labels[nbu] == kUnvisited || out_labels[nbu] == -1) &&
                        !in_seeds[nbu]) {
                        in_seeds[nbu] = 1u;
                        seeds.push_back(qn[m]);
                    }
                }
            }
        }
        for (usize s = 0; s < seeds.size(); ++s) {
            in_seeds[as<usize>(seeds[s])] = 0u;
        }
    }
    return Error::ok();
}

Error silhouette(MatRef<f64> x, ArrayRef<i32> labels, DistanceMetric metric, f64 minkowski_p,
                 MutArrayRef<f64> out_s, Allocator* alloc) {
    if (x.empty()) {
        return (labels.empty() && out_s.empty()) ? Error::ok()
                                                 : Error{ErrorCode::InvalidArgument};
    }
    const usize n = x.rows();
    if (mul_overflows(n, n) || labels.size() != n || out_s.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> dist_buf(n * n, 0.0, sa);
    MutMatRef<f64> dist_mat(dist_buf.as_mut_ref(), n, n);
    const Error err = pdist2(x, x, metric, minkowski_p, {}, dist_mat, sa);
    if (err.is_err()) return err;

    // Group indices by sorted unique labels (CSR offsets).
    Array<i32> uniq(n, i32{0}, sa);
    for (usize i = 0; i < n; ++i) uniq[i] = labels[i];
    keel::sort(uniq);
    usize K = 0;
    for (usize i = 0; i < n; ++i) {
        if (K == 0 || uniq[i] != uniq[K - 1]) uniq[K++] = uniq[i];
    }
    uniq.resize(K);

    Array<usize> counts(K, usize{0}, sa);
    Array<usize> lbl_cid(n, usize{0}, sa);
    for (usize i = 0; i < n; ++i) {
        const usize cid = keel::lower_bound(uniq.as_ref(), labels[i]);
        lbl_cid[i] = cid;
        counts[cid]++;
    }
    Array<usize> offsets(K + 1, usize{0}, sa);
    for (usize c = 0; c < K; ++c) offsets[c + 1] = offsets[c] + counts[c];
    Array<usize> cursor(K, usize{0}, sa);
    for (usize c = 0; c < K; ++c) cursor[c] = offsets[c];
    Array<usize> members(n, usize{0}, sa);
    for (usize i = 0; i < n; ++i) {
        const usize cid = lbl_cid[i];
        members[cursor[cid]++] = i;
    }

    for (usize i = 0; i < n; ++i) {
        const usize my_c = lbl_cid[i];
        const usize my_sz = counts[my_c];
        if (my_sz <= 1) {
            out_s[i] = 0.0;
            continue;
        }
        f64 a = 0.0;
        for (usize pos = offsets[my_c]; pos < offsets[my_c + 1]; ++pos) {
            const usize j = members[pos];
            if (j != i) a += dist_mat(i, j);
        }
        a /= as<f64>(my_sz - 1);

        f64 b = Limits<f64>::infinity();
        bool b_nan = false;
        for (usize cid = 0; cid < K; ++cid) {
            if (cid == my_c) continue;
            f64 m = 0.0;
            for (usize pos = offsets[cid]; pos < offsets[cid + 1]; ++pos) {
                m += dist_mat(i, members[pos]);
            }
            m /= as<f64>(counts[cid]);
            if (is_nan(m)) {
                b_nan = true;
                break;
            }
            if (m < b) b = m;
        }
        if (is_nan(a) || b_nan || !is_finite(b)) {
            out_s[i] = Limits<f64>::quiet_nan();
            continue;
        }
        const f64 denom = max(a, b);
        out_s[i] = (denom > 0.0) ? ((b - a) / denom) : 0.0;
    }
    return Error::ok();
}

f64 eval_calinski_harabasz(MatRef<f64> x, ArrayRef<i32> labels_0based, i32 k, Allocator* alloc) {
    const usize n = x.rows();
    const usize d = x.cols();
    if (d == 0 || labels_0based.size() < n || k <= 1 || as<usize>(k) >= n) {
        return Limits<f64>::quiet_nan();
    }
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> grand(d, 0.0, sa);
    for (usize j = 0; j < d; ++j) {
        f64 s = 0.0;
        for (usize i = 0; i < n; ++i) s += x(i, j);
        grand[j] = s / as<f64>(n);
    }
    const usize ku = as<usize>(k);
    Array<usize> cnt(ku, usize{0}, sa);
    Array<f64> cent(ku * d, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        const i32 c = labels_0based[i];
        if (c < 0 || c >= k) continue;
        const usize cu = as<usize>(c);
        cnt[cu] += usize{1};
        for (usize j = 0; j < d; ++j) {
            cent[cu * d + j] += x(i, j);
        }
    }
    usize non_empty = 0;
    for (usize c = 0; c < ku; ++c) {
        if (cnt[c] > 0) {
            ++non_empty;
            const f64 inv_cnt = 1.0 / as<f64>(cnt[c]);
            for (usize j = 0; j < d; ++j) {
                cent[c * d + j] *= inv_cnt;
            }
        }
    }
    if (non_empty <= 1 || non_empty >= n) {
        return Limits<f64>::quiet_nan();
    }

    f64 ssb = 0.0;
    for (usize c = 0; c < ku; ++c) {
        if (cnt[c] == 0) continue;
        f64 dist2 = 0.0;
        for (usize j = 0; j < d; ++j) {
            const f64 diff = cent[c * d + j] - grand[j];
            dist2 += diff * diff;
        }
        ssb += as<f64>(cnt[c]) * dist2;
    }
    f64 ssw = 0.0;
    for (usize i = 0; i < n; ++i) {
        const i32 c = labels_0based[i];
        if (c < 0 || c >= k) continue;
        const usize cu = as<usize>(c);
        for (usize j = 0; j < d; ++j) {
            const f64 diff = x(i, j) - cent[cu * d + j];
            ssw += diff * diff;
        }
    }
    if (ssw <= 0.0) return Limits<f64>::infinity();
    return (ssb / as<f64>(non_empty - 1)) / (ssw / as<f64>(n - non_empty));
}

f64 eval_davies_bouldin(MatRef<f64> x, ArrayRef<i32> labels_0based, i32 k, Allocator* alloc) {
    const usize n = x.rows();
    const usize d = x.cols();
    if (d == 0 || labels_0based.size() < n || k <= 1 || as<usize>(k) >= n) {
        return Limits<f64>::quiet_nan();
    }
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    const usize ku = as<usize>(k);
    Array<usize> cnt(ku, usize{0}, sa);
    Array<f64> cent(ku * d, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        const i32 c = labels_0based[i];
        if (c < 0 || c >= k) continue;
        const usize cu = as<usize>(c);
        cnt[cu] += usize{1};
        for (usize j = 0; j < d; ++j) {
            cent[cu * d + j] += x(i, j);
        }
    }
    for (usize c = 0; c < ku; ++c) {
        if (cnt[c] > 0) {
            const f64 inv_cnt = 1.0 / as<f64>(cnt[c]);
            for (usize j = 0; j < d; ++j) {
                cent[c * d + j] *= inv_cnt;
            }
        }
    }
    Array<f64> disp(ku, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        const i32 c = labels_0based[i];
        if (c < 0 || c >= k) continue;
        const usize cu = as<usize>(c);
        f64 dist2 = 0.0;
        for (usize j = 0; j < d; ++j) {
            const f64 diff = x(i, j) - cent[cu * d + j];
            dist2 += diff * diff;
        }
        disp[cu] += keel::sqrt(dist2);
    }
    for (usize c = 0; c < ku; ++c) {
        if (cnt[c] > 0) disp[c] /= as<f64>(cnt[c]);
    }

    f64 sum_max = 0.0;
    usize active = 0;
    for (usize i = 0; i < ku; ++i) {
        if (cnt[i] == 0) continue;
        ++active;
        f64 mx = 0.0;
        for (usize j = 0; j < ku; ++j) {
            if (j == i || cnt[j] == 0) continue;
            f64 d2 = 0.0;
            for (usize c = 0; c < d; ++c) {
                const f64 diff = cent[i * d + c] - cent[j * d + c];
                d2 += diff * diff;
            }
            const f64 dij = keel::sqrt(d2);
            const f64 rij =
                (dij > 0.0) ? ((disp[i] + disp[j]) / dij) : Limits<f64>::infinity();
            if (rij > mx) mx = rij;
        }
        sum_max += mx;
    }
    if (active <= 1) return Limits<f64>::quiet_nan();
    return sum_max / as<f64>(active);
}

f64 eval_mean_silhouette(MatRef<f64> x, ArrayRef<i32> labels_0based, i32 k, Allocator* alloc) {
    const usize n = x.rows();
    const usize d = x.cols();
    if (d == 0 || labels_0based.size() < n || k <= 1 || as<usize>(k) >= n) {
        return Limits<f64>::quiet_nan();
    }
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    const usize ku = as<usize>(k);
    Array<usize> cnt(ku, usize{0}, sa);
    for (usize i = 0; i < n; ++i) {
        const i32 c = labels_0based[i];
        if (c >= 0 && c < k) cnt[as<usize>(c)] += usize{1};
    }
    f64 total = 0.0;
    Array<f64> dsum(ku, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        const i32 ci = labels_0based[i];
        if (ci < 0 || ci >= k) continue;
        for (usize c = 0; c < ku; ++c) dsum[c] = 0.0;
        for (usize j = 0; j < n; ++j) {
            if (j == i) continue;
            const i32 cj = labels_0based[j];
            if (cj < 0 || cj >= k) continue;
            f64 sq = 0.0;
            for (usize col = 0; col < d; ++col) {
                const f64 diff = x(i, col) - x(j, col);
                sq += diff * diff;
            }
            dsum[as<usize>(cj)] += keel::sqrt(sq);
        }
        const usize ciu = as<usize>(ci);
        if (cnt[ciu] <= 1) continue;
        const f64 a = dsum[ciu] / as<f64>(cnt[ciu] - 1);
        f64 b = Limits<f64>::infinity();
        for (usize c = 0; c < ku; ++c) {
            if (c == ciu || cnt[c] == 0) continue;
            const f64 avg = dsum[c] / as<f64>(cnt[c]);
            if (avg < b) b = avg;
        }
        const f64 denom = max(a, b);
        if (is_finite(b) && denom > 0.0) total += (b - a) / denom;
    }
    return total / as<f64>(n);
}

Result<FcmResult> fcm(MatRef<f64> data, usize cluster_n, const FcmOptions& opts, RngStreams rng,
                      Allocator* alloc) {
    const usize data_n = data.rows();
    const usize dim = data.cols();
    if (data_n == 0u || dim == 0u || cluster_n == 0u || !(opts.expo > 1.0) ||
        !is_finite(opts.expo) || opts.max_iter <= 0 || !(opts.min_impro >= 0.0) ||
        !is_finite(opts.min_impro) || mul_overflows(cluster_n, dim) ||
        mul_overflows(cluster_n, data_n)) {
        return Error{ErrorCode::InvalidArgument};
    }

    Allocator* const out_alloc = alloc ? alloc : default_allocator();
    ArenaTemp scratch = get_scratch(out_alloc);
    Allocator* const sa = scratch.allocator();

    FcmResult res(out_alloc);
    res.cluster_n = cluster_n;
    res.data_n = data_n;
    res.dim = dim;
    res.centers.resize(cluster_n * dim, 0.0);
    res.u.resize(cluster_n * data_n, 0.0);
    res.obj_fcn.reserve(as<usize>(opts.max_iter));

    random::Xoshiro256PlusPlus fallback_rng(0x9e3779b97f4a7c15ULL);
    auto next_u = [&]() noexcept -> f64 {
        if (rng.next_uniform) return rng.next_uniform();
        if (rng.next_u32) {
            const u64 hi = as<u64>(rng.next_u32());
            const u64 lo = as<u64>(rng.next_u32());
            return as<f64>(((hi << 32) | lo) >> 11) * (1.0 / 9007199254740992.0);
        }
        return random::uniform_f64(fallback_rng);
    };

    for (usize n = 0u; n < data_n; ++n) {
        f64 col_sum = 0.0;
        for (usize k = 0u; k < cluster_n; ++k) {
            const f64 v = max(0.0, next_u());
            res.u[k + n * cluster_n] = v;
            col_sum += v;
        }
        if (col_sum > 0.0 && is_finite(col_sum)) {
            const f64 inv = 1.0 / col_sum;
            for (usize k = 0u; k < cluster_n; ++k) {
                res.u[k + n * cluster_n] *= inv;
            }
        } else {
            const f64 eq = 1.0 / as<f64>(cluster_n);
            for (usize k = 0u; k < cluster_n; ++k) {
                res.u[k + n * cluster_n] = eq;
            }
        }
    }

    Array<f64> mf(cluster_n * data_n, 0.0, sa);
    Array<f64> dist(cluster_n * data_n, 0.0, sa);
    const f64 power_exp = -2.0 / (opts.expo - 1.0);

    for (i32 iter = 0; iter < opts.max_iter; ++iter) {
        for (usize idx = 0u; idx < cluster_n * data_n; ++idx) {
            mf[idx] = keel::pow(res.u[idx], opts.expo);
        }

        for (usize k = 0u; k < cluster_n; ++k) {
            f64 mf_sum = 0.0;
            for (usize n = 0u; n < data_n; ++n) {
                mf_sum += mf[k + n * cluster_n];
            }
            for (usize d = 0u; d < dim; ++d) {
                f64 num = 0.0;
                for (usize n = 0u; n < data_n; ++n) {
                    num += mf[k + n * cluster_n] * data(n, d);
                }
                res.centers[k + d * cluster_n] = (mf_sum > 0.0) ? (num / mf_sum) : 0.0;
            }
        }

        f64 obj = 0.0;
        for (usize n = 0u; n < data_n; ++n) {
            for (usize k = 0u; k < cluster_n; ++k) {
                f64 sq = 0.0;
                for (usize d = 0u; d < dim; ++d) {
                    const f64 diff = data(n, d) - res.centers[k + d * cluster_n];
                    sq += diff * diff;
                }
                const usize idx = k + n * cluster_n;
                dist[idx] = keel::sqrt(sq);
                obj += sq * mf[idx];
            }
        }
        res.obj_fcn.push_back(obj);

        for (usize n = 0u; n < data_n; ++n) {
            f64 col_sum = 0.0;
            for (usize k = 0u; k < cluster_n; ++k) {
                const usize idx = k + n * cluster_n;
                const f64 dk = max(dist[idx], 1e-12);
                const f64 tmp = keel::pow(dk, power_exp);
                res.u[idx] = tmp;
                col_sum += tmp;
            }
            if (col_sum > 0.0 && is_finite(col_sum)) {
                const f64 inv = 1.0 / col_sum;
                for (usize k = 0u; k < cluster_n; ++k) {
                    res.u[k + n * cluster_n] *= inv;
                }
            } else {
                const f64 eq = 1.0 / as<f64>(cluster_n);
                for (usize k = 0u; k < cluster_n; ++k) {
                    res.u[k + n * cluster_n] = eq;
                }
            }
        }

        if (iter > 0 && keel::abs(res.obj_fcn[as<usize>(iter)] -
                                  res.obj_fcn[as<usize>(iter - 1)]) < opts.min_impro) {
            break;
        }
    }
    return res;
}

} // namespace stem::stats
