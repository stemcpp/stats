#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/atomic.h"
#include "keel/bits.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/thread_pool.h"

using namespace keel;

namespace stem::stats {

namespace {

[[nodiscard]] AccumError to_sub_index(f64 v, usize max_allowed, usize& out_idx) noexcept {
    if (!is_finite(v) || v < 1.0) {
        return AccumError::SubRange;
    }
    const f64 rounded = round(v);
    if (abs(v - rounded) > 1e-9) {
        return AccumError::SubNotInteger;
    }
    if (rounded >= 18446744073709551616.0) {
        return (max_allowed > 0u) ? AccumError::SubOutOfBounds : AccumError::SubRange;
    }
    const usize idx = as<usize>(rounded);
    if (max_allowed > 0u && idx > max_allowed) {
        return AccumError::SubOutOfBounds;
    }
    out_idx = idx;
    return AccumError::Ok;
}

[[nodiscard]] inline AccumError to_sub_index_fast(f64 v, usize max_allowed, f64 max_allowed_f64,
                                                  usize& out_idx) noexcept {
    if (max_allowed > 0u && v >= 1.0 && v <= max_allowed_f64) [[likely]] {
        const usize idx = as<usize>(v);
        if (as<f64>(idx) == v) [[likely]] {
            out_idx = idx;
            return AccumError::Ok;
        }
    }
    return to_sub_index(v, max_allowed, out_idx);
}

[[nodiscard]] inline bool try_sub_index_no_err(f64 v, usize max_allowed, f64 max_allowed_f64,
                                               usize& out_zero_based) noexcept {
    if (v >= 1.0 && v <= max_allowed_f64) [[likely]] {
        const usize idx = as<usize>(v);
        if (as<f64>(idx) == v) [[likely]] {
            out_zero_based = idx - 1u;
            return true;
        }
    }
    if (!is_finite(v) || v < 1.0) {
        return false;
    }
    const f64 rounded = round(v);
    if (abs(v - rounded) > 1e-9 || rounded >= 18446744073709551616.0) {
        return false;
    }
    const usize idx = as<usize>(rounded);
    if (max_allowed > 0u && idx > max_allowed) {
        return false;
    }
    out_zero_based = idx - 1u;
    return true;
}

[[nodiscard]] constexpr f64 identity_for(AccumOp op) noexcept {
    switch (op) {
    case AccumOp::Sum:  return 0.0;
    case AccumOp::Mean: return 0.0;
    case AccumOp::Prod: return 1.0;
    case AccumOp::Max:  return -Limits<f64>::infinity();
    case AccumOp::Min:  return  Limits<f64>::infinity();
    case AccumOp::Any:  return 0.0;
    case AccumOp::All:  return 1.0;
    }
    return 0.0;
}

[[nodiscard]] inline f64 apply_reducer(AccumOp op, f64 acc, f64 v) noexcept {
    switch (op) {
    case AccumOp::Sum:
    case AccumOp::Mean: return acc + v;
    case AccumOp::Prod: return acc * v;
    case AccumOp::Max:  return (v > acc || is_nan(v)) ? v : acc;
    case AccumOp::Min:  return (v < acc || is_nan(v)) ? v : acc;
    case AccumOp::Any:  return (acc != 0.0 || v != 0.0) ? 1.0 : 0.0;
    case AccumOp::All:  return (acc != 0.0 && v != 0.0) ? 1.0 : 0.0;
    }
    return acc;
}

[[nodiscard]] inline bool nan_tail_less(f64 a, f64 b) noexcept {
    if (is_nan(b)) return !is_nan(a);
    if (is_nan(a)) return false;
    return a < b;
}

struct GroupBuckets {
    Array<f64> unique_vals;
    Array<Array<usize>> buckets;
    bool have_nan = false;

    explicit GroupBuckets(Allocator* alloc) noexcept
        : unique_vals(alloc), buckets(alloc) {}
};

GroupBuckets build_group_buckets(ArrayRef<f64> g, Allocator* scratch_alloc) {
    GroupBuckets gb(scratch_alloc);
    Array<usize> groups(scratch_alloc);
    group_assign_f64(g, groups, gb.unique_vals, scratch_alloc);

    usize nan_count = 0u;
    for (usize i = 0u; i < groups.size(); ++i) {
        if (groups[i] == 0u) ++nan_count;
    }
    gb.have_nan = (nan_count > 0u);
    const usize n_groups = gb.unique_vals.size() + (gb.have_nan ? 1u : 0u);

    gb.buckets.reserve(n_groups);
    for (usize i = 0u; i < n_groups; ++i) {
        gb.buckets.push_back(Array<usize>(scratch_alloc));
    }
    for (usize i = 0u; i < groups.size(); ++i) {
        const usize gi = (groups[i] == 0u) ? gb.unique_vals.size() : (groups[i] - 1u);
        gb.buckets[gi].push_back(i);
    }
    return gb;
}

} // namespace

AccumError accum_resolve_shape(MatRef<f64> subs, ArrayRef<usize> user_shape,
                               Array<usize>& out_shape) noexcept {
    const usize n = subs.rows();
    const usize d = subs.cols();
    if (!user_shape.empty()) {
        if (user_shape.size() < d) {
            return AccumError::SizeRank;
        }
        out_shape.assign(user_shape);
        return AccumError::Ok;
    }
    if (n == 0u) {
        out_shape = Array<usize>(keel::max<usize>(d, 1u), usize{0}, out_shape.allocator());
        return AccumError::Ok;
    }

    ArenaTemp scratch = get_scratch(out_shape.allocator());
    Array<usize> shape(d, scratch.allocator());
    const f64* p = subs.data();
    for (usize c = 0u; c < d; ++c) {
        f64 mx = 0.0;
        for (usize r = 0u; r < n; ++r) {
            const f64 v = p[c * n + r];
            if (v > mx) mx = v;
        }
        usize dim = 0u;
        const AccumError err = to_sub_index(mx, 0u, dim);
        if (err != AccumError::Ok) {
            return err;
        }
        shape[c] = dim;
    }
    out_shape.assign(shape.as_ref());
    return AccumError::Ok;
}

AccumError accumarray_f64(MatRef<f64> subs, ArrayRef<f64> vals,
                          bool val_is_scalar, f64 scalar_val,
                          ArrayRef<usize> shape, AccumOp op,
                          f64 fill_val, MutArrayRef<f64> out,
                          Allocator* scratch_alloc) {
    const usize n = subs.rows();
    const usize d = (subs.cols() == 0u) ? usize{1} : subs.cols();
    if (shape.size() < d) {
        return AccumError::SizeRank;
    }

    usize total = shape.empty() ? usize{0} : usize{1};
    for (usize i = 0u; i < shape.size(); ++i) {
        total *= shape[i];
    }
    if (total == 0u || out.empty()) {
        return AccumError::Ok;
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    const f64* sub_ptr = subs.data();
    f64* dst = out.data();

    if (d == 1u && op == AccumOp::Sum && fill_val == 0.0 && bit_cast<u64>(fill_val) == 0ULL) {
        const usize max_idx = shape[0];
        const f64 max_idx_f64 = as<f64>(max_idx);
        const u32 hw = hardware_concurrency();

        if (n >= 65536u && total <= 131072u && hw > 1u && !in_parallel_region()) {
            const u32 req_threads = keel::min<u32>(hw, 8u);
            Atomic<usize> first_bad_row{n};

            if (val_is_scalar && n <= 0xFFFFFFFFULL) {
                const usize stride = (total + 15u) & ~usize{15u};
                auto local_counts = scratch.zero_slice<u32>(as<usize>(req_threads) * stride, kCacheLineSize);
                u32* lc_base = local_counts.data();

                parallel_team(req_threads, [&](u32 tid, u32 nt, TeamBarrier& barrier) noexcept {
                    u32 sense = 0u;
                    const usize chunk = (n + as<usize>(nt) - 1u) / as<usize>(nt);
                    const usize r0 = keel::min(n, as<usize>(tid) * chunk);
                    const usize r1 = keel::min(n, r0 + chunk);
                    u32* my_hist = lc_base + as<usize>(tid) * stride;

                    for (usize r = r0; r < r1; ++r) {
                        usize bin = 0u;
                        if (!try_sub_index_no_err(sub_ptr[r], max_idx, max_idx_f64, bin)) [[unlikely]] {
                            usize cur = first_bad_row.load(MemoryOrder::Relaxed);
                            while (r < cur && !first_bad_row.compare_exchange_weak(cur, r, MemoryOrder::Relaxed)) {}
                            break;
                        }
                        my_hist[bin] += 1u;
                    }
                    barrier.wait(sense);
                    if (first_bad_row.load(MemoryOrder::Relaxed) < n) {
                        return;
                    }

                    const usize b_chunk = (total + as<usize>(nt) - 1u) / as<usize>(nt);
                    const usize b0 = keel::min(total, as<usize>(tid) * b_chunk);
                    const usize b1 = keel::min(total, b0 + b_chunk);
                    for (usize b = b0; b < b1; ++b) {
                        u64 cnt = 0u;
                        for (u32 t = 0u; t < nt; ++t) {
                            cnt += lc_base[as<usize>(t) * stride + b];
                        }
                        dst[b] = as<f64>(cnt) * scalar_val;
                    }
                });

                const usize bad = first_bad_row.load(MemoryOrder::Relaxed);
                if (bad < n) {
                    usize dummy = 0u;
                    return to_sub_index(sub_ptr[bad], max_idx, dummy);
                }
                return AccumError::Ok;
            }

            const f64* val_ptr = val_is_scalar ? nullptr : vals.data();
            const usize stride = (total + 7u) & ~usize{7u};
            auto local_sums = scratch.zero_slice<f64>(as<usize>(req_threads) * stride, kCacheLineSize);
            f64* ls_base = local_sums.data();

            parallel_team(req_threads, [&](u32 tid, u32 nt, TeamBarrier& barrier) noexcept {
                u32 sense = 0u;
                const usize chunk = (n + as<usize>(nt) - 1u) / as<usize>(nt);
                const usize r0 = keel::min(n, as<usize>(tid) * chunk);
                const usize r1 = keel::min(n, r0 + chunk);
                f64* my_hist = ls_base + as<usize>(tid) * stride;

                for (usize r = r0; r < r1; ++r) {
                    usize bin = 0u;
                    if (!try_sub_index_no_err(sub_ptr[r], max_idx, max_idx_f64, bin)) [[unlikely]] {
                        usize cur = first_bad_row.load(MemoryOrder::Relaxed);
                        while (r < cur && !first_bad_row.compare_exchange_weak(cur, r, MemoryOrder::Relaxed)) {}
                        break;
                    }
                    my_hist[bin] += val_is_scalar ? scalar_val : val_ptr[r];
                }
                barrier.wait(sense);
                if (first_bad_row.load(MemoryOrder::Relaxed) < n) {
                    return;
                }

                const usize b_chunk = (total + as<usize>(nt) - 1u) / as<usize>(nt);
                const usize b0 = keel::min(total, as<usize>(tid) * b_chunk);
                const usize b1 = keel::min(total, b0 + b_chunk);
                for (usize b = b0; b < b1; ++b) {
                    f64 acc = 0.0;
                    for (u32 t = 0u; t < nt; ++t) {
                        acc += ls_base[as<usize>(t) * stride + b];
                    }
                    dst[b] = acc;
                }
            });

            const usize bad = first_bad_row.load(MemoryOrder::Relaxed);
            if (bad < n) {
                usize dummy = 0u;
                return to_sub_index(sub_ptr[bad], max_idx, dummy);
            }
            return AccumError::Ok;
        }

        keel::fill(dst, dst + total, 0.0);
        if (val_is_scalar) {
            for (usize r = 0u; r < n; ++r) {
                usize s = 0u;
                const AccumError err = to_sub_index_fast(sub_ptr[r], max_idx, max_idx_f64, s);
                if (err != AccumError::Ok) return err;
                dst[s - 1u] += scalar_val;
            }
        } else {
            const f64* val_ptr = vals.data();
            for (usize r = 0u; r < n; ++r) {
                usize s = 0u;
                const AccumError err = to_sub_index_fast(sub_ptr[r], max_idx, max_idx_f64, s);
                if (err != AccumError::Ok) return err;
                dst[s - 1u] += val_ptr[r];
            }
        }
        return AccumError::Ok;
    }

    auto touched = scratch.zero_slice<u8>(total);
    const bool need_count = (op == AccumOp::Mean);
    MutArrayRef<usize> count{};
    if (need_count) {
        count = scratch.zero_slice<usize>(total);
    }

    const f64 init = identity_for(op);
    const f64* val_ptr = val_is_scalar ? nullptr : vals.data();

    for (usize r = 0u; r < n; ++r) {
        usize lin = 0u;
        usize stride = 1u;
        for (usize c = 0u; c < d; ++c) {
            usize s = 0u;
            const AccumError err = to_sub_index_fast(sub_ptr[c * n + r], shape[c], as<f64>(shape[c]), s);
            if (err != AccumError::Ok) return err;
            lin += (s - 1u) * stride;
            stride *= shape[c];
        }
        const f64 v = val_is_scalar ? scalar_val : val_ptr[r];
        if (!touched[lin]) {
            dst[lin] = apply_reducer(op, init, v);
            touched[lin] = u8{1};
        } else {
            dst[lin] = apply_reducer(op, dst[lin], v);
        }
        if (need_count) {
            ++count[lin];
        }
    }

    if (need_count) {
        for (usize i = 0u; i < total; ++i) {
            if (!touched[i]) {
                dst[i] = fill_val;
            } else if (count[i] > 0u) {
                dst[i] /= as<f64>(count[i]);
            }
        }
    } else {
        for (usize i = 0u; i < total; ++i) {
            if (!touched[i]) {
                dst[i] = fill_val;
            }
        }
    }

    return AccumError::Ok;
}

void group_assign_f64(ArrayRef<f64> g, Array<usize>& out_groups_1based,
                      Array<f64>& out_unique, Allocator* alloc) {
    const usize n = g.size();
    out_groups_1based.assign(n, usize{0});
    if (n == 0u) {
        out_unique.clear();
        return;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> sorted(scratch.allocator());
    sorted.reserve(n);
    for (usize i = 0u; i < n; ++i) {
        if (!is_nan(g[i])) {
            sorted.push_back(g[i]);
        }
    }
    keel::sort(sorted.begin(), sorted.end());
    f64* new_end = keel::unique(sorted.begin(), sorted.end(), [](f64 a, f64 b) noexcept {
        return a == b;
    });
    sorted.resize(as<usize>(new_end - sorted.begin()));

    for (usize i = 0u; i < n; ++i) {
        if (is_nan(g[i])) {
            out_groups_1based[i] = usize{0};
            continue;
        }
        const f64* it = keel::lower_bound(sorted.begin(), sorted.end(), g[i]);
        out_groups_1based[i] = as<usize>(it - sorted.begin()) + 1u;
    }
    out_unique.assign(sorted.as_ref());
}

GroupCountsResult groupcounts_f64(ArrayRef<f64> g, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Array<usize> groups(scratch.allocator());
    Array<f64> unique_vals(scratch.allocator());
    group_assign_f64(g, groups, unique_vals, scratch.allocator());

    usize nan_count = 0u;
    for (usize i = 0u; i < groups.size(); ++i) {
        if (groups[i] == 0u) ++nan_count;
    }
    const bool have_nan = (nan_count > 0u);
    const usize n_groups = unique_vals.size() + (have_nan ? 1u : 0u);

    GroupCountsResult r(alloc);
    if (n_groups == 0u) {
        return r;
    }

    Array<usize> counts(n_groups, usize{0}, scratch.allocator());
    for (usize i = 0u; i < groups.size(); ++i) {
        if (groups[i] == 0u) {
            ++counts[unique_vals.size()];
        } else {
            ++counts[groups[i] - 1u];
        }
    }

    r.counts.resize(n_groups);
    r.groups.resize(n_groups);
    r.percents.resize(n_groups);

    for (usize i = 0u; i < unique_vals.size(); ++i) {
        r.groups[i] = unique_vals[i];
    }
    if (have_nan) {
        r.groups[unique_vals.size()] = kNaN;
    }

    const f64 total = as<f64>(groups.size());
    for (usize i = 0u; i < n_groups; ++i) {
        r.counts[i] = as<f64>(counts[i]);
        r.percents[i] = (total > 0.0) ? 100.0 * as<f64>(counts[i]) / total : 0.0;
    }
    return r;
}

Result<GroupSummaryResult> groupsummary_f64(MatRef<f64> a, ArrayRef<f64> g,
                                            GroupSummaryOp op, Allocator* alloc) {
    const usize n_rows = a.rows();
    const usize n_cols = a.cols();
    if (g.size() != n_rows) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    GroupBuckets gb = build_group_buckets(g, scratch.allocator());
    const usize n_groups = gb.buckets.size();

    GroupSummaryResult res(alloc);
    res.n_groups = n_groups;
    res.n_cols = n_cols;
    res.values.resize(n_groups * n_cols);

    for (usize c = 0u; c < n_cols; ++c) {
        for (usize grp = 0u; grp < n_groups; ++grp) {
            const Array<usize>& rows = gb.buckets[grp];
            const usize kn = rows.size();
            f64 out = 0.0;

            switch (op) {
            case GroupSummaryOp::Sum: {
                for (usize i = 0u; i < kn; ++i) {
                    out += a(rows[i], c);
                }
                break;
            }
            case GroupSummaryOp::Mean: {
                if (kn == 0u) {
                    out = kNaN;
                } else {
                    f64 s = 0.0;
                    for (usize i = 0u; i < kn; ++i) {
                        s += a(rows[i], c);
                    }
                    out = s / as<f64>(kn);
                }
                break;
            }
            case GroupSummaryOp::Median: {
                if (kn == 0u) {
                    out = kNaN;
                } else {
                    Array<f64> v(scratch.allocator());
                    v.reserve(kn);
                    bool any_nan = false;
                    for (usize i = 0u; i < kn; ++i) {
                        const f64 x = a(rows[i], c);
                        if (is_nan(x)) any_nan = true;
                        v.push_back(x);
                    }
                    if (any_nan) {
                        out = kNaN;
                    } else {
                        keel::sort(v.begin(), v.end());
                        out = (kn % 2u == 1u) ? v[kn / 2u] : 0.5 * (v[kn / 2u - 1u] + v[kn / 2u]);
                    }
                }
                break;
            }
            case GroupSummaryOp::Max: {
                if (kn == 0u) {
                    out = kNaN;
                } else {
                    out = -Limits<f64>::infinity();
                    for (usize i = 0u; i < kn; ++i) {
                        const f64 v = a(rows[i], c);
                        if (v > out) out = v;
                    }
                }
                break;
            }
            case GroupSummaryOp::Min: {
                if (kn == 0u) {
                    out = kNaN;
                } else {
                    out = Limits<f64>::infinity();
                    for (usize i = 0u; i < kn; ++i) {
                        const f64 v = a(rows[i], c);
                        if (v < out) out = v;
                    }
                }
                break;
            }
            case GroupSummaryOp::Std:
            case GroupSummaryOp::Var: {
                if (kn < 2u) {
                    out = kNaN;
                } else {
                    f64 s = 0.0;
                    f64 ss = 0.0;
                    for (usize i = 0u; i < kn; ++i) {
                        const f64 v = a(rows[i], c);
                        s += v;
                        ss += v * v;
                    }
                    const f64 m = s / as<f64>(kn);
                    const f64 v = (ss - as<f64>(kn) * m * m) / as<f64>(kn - 1u);
                    if (is_nan(v)) {
                        out = kNaN;
                    } else {
                        const f64 clamped = keel::max(0.0, v);
                        out = (op == GroupSummaryOp::Var) ? clamped : keel::sqrt(clamped);
                    }
                }
                break;
            }
            case GroupSummaryOp::NumUnique: {
                Array<f64> v(scratch.allocator());
                v.reserve(kn);
                for (usize i = 0u; i < kn; ++i) {
                    v.push_back(a(rows[i], c));
                }
                keel::sort(v.begin(), v.end(), nan_tail_less);
                f64* new_end = keel::unique(v.begin(), v.end());
                out = as<f64>(new_end - v.begin());
                break;
            }
            case GroupSummaryOp::Nnz: {
                usize k = 0u;
                for (usize i = 0u; i < kn; ++i) {
                    if (a(rows[i], c) != 0.0) ++k;
                }
                out = as<f64>(k);
                break;
            }
            case GroupSummaryOp::Mode: {
                Array<f64> v(scratch.allocator());
                v.reserve(kn);
                for (usize i = 0u; i < kn; ++i) {
                    v.push_back(a(rows[i], c));
                }
                keel::sort(v.begin(), v.end(), nan_tail_less);
                usize best_run = 0u;
                usize cur_run = 0u;
                f64 best_val = kNaN;
                for (usize i = 0u; i < v.size(); ++i) {
                    if (i == 0u || v[i] != v[i - 1u]) {
                        cur_run = 1u;
                    } else {
                        ++cur_run;
                    }
                    if (cur_run > best_run) {
                        best_run = cur_run;
                        best_val = v[i];
                    }
                }
                out = best_val;
                break;
            }
            case GroupSummaryOp::All: {
                bool ok = true;
                for (usize i = 0u; i < kn; ++i) {
                    if (a(rows[i], c) == 0.0) {
                        ok = false;
                        break;
                    }
                }
                out = ok ? 1.0 : 0.0;
                break;
            }
            case GroupSummaryOp::Any: {
                bool ok = false;
                for (usize i = 0u; i < kn; ++i) {
                    if (a(rows[i], c) != 0.0) {
                        ok = true;
                        break;
                    }
                }
                out = ok ? 1.0 : 0.0;
                break;
            }
            }

            res.values[grp + c * n_groups] = out;
        }
    }

    res.groups.resize(n_groups);
    for (usize i = 0u; i < gb.unique_vals.size(); ++i) {
        res.groups[i] = gb.unique_vals[i];
    }
    if (gb.have_nan) {
        res.groups[gb.unique_vals.size()] = kNaN;
    }

    res.counts.resize(n_groups);
    for (usize grp = 0u; grp < n_groups; ++grp) {
        res.counts[grp] = as<f64>(gb.buckets[grp].size());
    }
    return res;
}

Error grouptransform_f64(MatRef<f64> a, ArrayRef<f64> g, GroupTransformOp op,
                         MutMatRef<f64> out, Allocator* scratch_alloc) {
    const usize n_rows = a.rows();
    const usize n_cols = a.cols();
    if (g.size() != n_rows || out.rows() != n_rows || out.cols() != n_cols) {
        return Error{ErrorCode::InvalidArgument};
    }

    f64* dst = out.data();
    keel::fill(dst, dst + n_rows * n_cols, kNaN);
    if (n_rows == 0u || n_cols == 0u) {
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    GroupBuckets gb = build_group_buckets(g, scratch.allocator());

    for (usize c = 0u; c < n_cols; ++c) {
        for (usize grp = 0u; grp < gb.buckets.size(); ++grp) {
            const Array<usize>& rows = gb.buckets[grp];
            const usize kn = rows.size();
            if (kn == 0u) continue;

            switch (op) {
            case GroupTransformOp::MeanCenter:
            case GroupTransformOp::ZScore:
            case GroupTransformOp::Norm: {
                f64 sum = 0.0;
                f64 sq = 0.0;
                usize k = 0u;
                for (usize i = 0u; i < kn; ++i) {
                    const f64 v = a(rows[i], c);
                    if (!is_nan(v)) {
                        sum += v;
                        sq += v * v;
                        ++k;
                    }
                }
                const f64 mean = (k > 0u) ? sum / as<f64>(k) : 0.0;
                if (op == GroupTransformOp::MeanCenter) {
                    for (usize i = 0u; i < kn; ++i) {
                        const usize r = rows[i];
                        dst[r + c * n_rows] = a(r, c) - mean;
                    }
                } else if (op == GroupTransformOp::ZScore) {
                    const f64 var = (k > 1u)
                        ? (sq - as<f64>(k) * mean * mean) / as<f64>(k - 1u)
                        : 0.0;
                    const f64 sd = keel::sqrt(keel::max(0.0, var));
                    for (usize i = 0u; i < kn; ++i) {
                        const usize r = rows[i];
                        dst[r + c * n_rows] = (sd > 0.0) ? (a(r, c) - mean) / sd : 0.0;
                    }
                } else {
                    const f64 nm = keel::sqrt(sq);
                    for (usize i = 0u; i < kn; ++i) {
                        const usize r = rows[i];
                        dst[r + c * n_rows] = (nm > 0.0) ? a(r, c) / nm : 0.0;
                    }
                }
                break;
            }
            case GroupTransformOp::Rescale: {
                f64 lo = Limits<f64>::infinity();
                f64 hi = -Limits<f64>::infinity();
                for (usize i = 0u; i < kn; ++i) {
                    const f64 v = a(rows[i], c);
                    if (is_nan(v)) continue;
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                const f64 range = hi - lo;
                for (usize i = 0u; i < kn; ++i) {
                    const usize r = rows[i];
                    const f64 v = a(r, c);
                    if (is_nan(v)) {
                        dst[r + c * n_rows] = v;
                    } else if (range == 0.0) {
                        dst[r + c * n_rows] = 0.0;
                    } else {
                        dst[r + c * n_rows] = (v - lo) / range;
                    }
                }
                break;
            }
            case GroupTransformOp::MeanFill: {
                f64 sum = 0.0;
                usize k = 0u;
                for (usize i = 0u; i < kn; ++i) {
                    const f64 v = a(rows[i], c);
                    if (!is_nan(v)) {
                        sum += v;
                        ++k;
                    }
                }
                const f64 mean = (k > 0u) ? sum / as<f64>(k) : kNaN;
                for (usize i = 0u; i < kn; ++i) {
                    const usize r = rows[i];
                    const f64 v = a(r, c);
                    dst[r + c * n_rows] = is_nan(v) ? mean : v;
                }
                break;
            }
            case GroupTransformOp::LinearFill: {
                Array<f64> vals(kn, scratch.allocator());
                Array<usize> good(scratch.allocator());
                good.reserve(kn);
                for (usize j = 0u; j < kn; ++j) {
                    vals[j] = a(rows[j], c);
                    if (!is_nan(vals[j])) {
                        good.push_back(j);
                    }
                }
                Array<f64> filled(vals.as_ref(), scratch.allocator());
                if (good.size() >= 2u) {
                    for (usize k = 0u; k + 1u < good.size(); ++k) {
                        const usize ia = good[k];
                        const usize ib = good[k + 1u];
                        if (ib == ia + 1u) continue;
                        const f64 slope = (vals[ib] - vals[ia]) / as<f64>(ib - ia);
                        for (usize j = ia + 1u; j < ib; ++j) {
                            filled[j] = vals[ia] + slope * as<f64>(j - ia);
                        }
                    }
                    if (good[0] > 0u) {
                        const usize ia = good[0];
                        const usize ib = good[1];
                        const f64 slope = (vals[ib] - vals[ia]) / as<f64>(ib - ia);
                        for (usize j = 0u; j < ia; ++j) {
                            filled[j] = vals[ia] - slope * as<f64>(ia - j);
                        }
                    }
                    if (good[good.size() - 1u] + 1u < kn) {
                        const usize ia = good[good.size() - 2u];
                        const usize ib = good[good.size() - 1u];
                        const f64 slope = (vals[ib] - vals[ia]) / as<f64>(ib - ia);
                        for (usize j = ib + 1u; j < kn; ++j) {
                            filled[j] = vals[ib] + slope * as<f64>(j - ib);
                        }
                    }
                }
                for (usize j = 0u; j < kn; ++j) {
                    dst[rows[j] + c * n_rows] = filled[j];
                }
                break;
            }
            }
        }
    }

    return Error::ok();
}

} // namespace stem::stats
