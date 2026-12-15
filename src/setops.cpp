#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/hash.h"
#include "keel/hash_map.h"
#include "keel/hash_set.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/radix_sort.h"
#include "keel/string.h"

using namespace keel;

namespace stem::stats {

namespace {

[[nodiscard]] inline bool cx_is_nan(c64 z) noexcept {
    return is_nan(z.real()) || is_nan(z.imag());
}

[[nodiscard]] inline bool cx_mag_angle_less(c64 a, c64 b) noexcept {
    const f64 ma = a.real() * a.real() + a.imag() * a.imag();
    const f64 mb = b.real() * b.real() + b.imag() * b.imag();
    if (ma != mb) return ma < mb;
    return atan2(a.imag(), a.real()) < atan2(b.imag(), b.real());
}

[[nodiscard]] inline bool cx_uniq_less(c64 a, c64 b) noexcept {
    const bool an = cx_is_nan(a);
    const bool bn = cx_is_nan(b);
    if (an || bn) return bn && !an; // non-NaN < NaN
    return cx_mag_angle_less(a, b);
}

[[nodiscard]] HashSet<f64> hash_set_no_nan(ArrayRef<f64> x, Allocator* alloc) {
    HashSet<f64> s(alloc);
    s.reserve(x.size() / 2u + 1u);
    for (usize i = 0u; i < x.size(); ++i) {
        if (!is_nan(x[i])) {
            s.insert(x[i]);
        }
    }
    return s;
}

void build_first_index_map(ArrayRef<f64> xv, HashMap<f64, usize>& m) {
    m.reserve(xv.size() / 2u + 1u);
    for (usize i = 0u; i < xv.size(); ++i) {
        const f64 v = xv[i];
        if (!is_nan(v)) {
            m.try_insert(v, i + 1u);
        }
    }
}

[[nodiscard]] usize setop_first_index(ArrayRef<f64> xv, const HashMap<f64, usize>& m, f64 v) noexcept {
    if (is_nan(v)) {
        for (usize i = 0u; i < xv.size(); ++i) {
            if (is_nan(xv[i])) return i + 1u;
        }
        return usize{0};
    }
    const usize* p = m.get(v);
    return p ? *p : usize{0};
}

using RowKey = Array<f64>;

[[nodiscard]] inline bool row_has_nan(const f64* p, usize rows, usize cols, usize r) noexcept {
    for (usize c = 0u; c < cols; ++c) {
        if (is_nan(p[c * rows + r])) return true;
    }
    return false;
}

[[nodiscard]] inline i32 cmp_rows_lex(const f64* p, usize rows, usize cols, usize a, usize b) noexcept {
    for (usize c = 0u; c < cols; ++c) {
        const f64 va = p[c * rows + a];
        const f64 vb = p[c * rows + b];
        if (va < vb) return -1;
        if (va > vb) return 1;
    }
    return 0;
}

[[nodiscard]] inline RowKey extract_row_key(const f64* p, usize cols, usize rows, usize r,
                                            Allocator* alloc) {
    RowKey k(alloc);
    k.resize_uninit(cols);
    for (usize c = 0u; c < cols; ++c) {
        const f64 v = p[c * rows + r];
        k[c] = (v == 0.0) ? 0.0 : v;
    }
    return k;
}

[[nodiscard]] Array<f64> gather_rows(const f64* src, usize src_rows, usize cols,
                                     ArrayRef<usize> row_indices, Allocator* alloc) {
    const usize out_rows = row_indices.size();
    Array<f64> out(alloc);
    if (out_rows == 0u || cols == 0u) {
        return out;
    }
    out.resize_uninit(out_rows * cols);
    f64* dst = out.data();
    for (usize c = 0u; c < cols; ++c) {
        const f64* src_col = src + c * src_rows;
        f64* dst_col = dst + c * out_rows;
        for (usize i = 0u; i < out_rows; ++i) {
            dst_col[i] = src_col[row_indices[i]];
        }
    }
    return out;
}

[[nodiscard]] Array<f64> indices_0_to_1(ArrayRef<usize> idx0, Allocator* alloc) {
    Array<f64> out(alloc);
    out.resize_uninit(idx0.size());
    for (usize i = 0u; i < idx0.size(); ++i) {
        out[i] = as<f64>(idx0[i] + 1u);
    }
    return out;
}

[[nodiscard]] inline bool nearly_equal_tol(f64 x, f64 y, f64 tol) noexcept {
    if (x == y) return true;
    if (is_nan(x) || is_nan(y)) return false;
    const f64 s = keel::max(abs(x), abs(y));
    return abs(x - y) <= tol * keel::max(1.0, s);
}

} // namespace

Array<f64> unique_f64(ArrayRef<f64> x, bool stable, Allocator* alloc) {
    const usize n = x.size();
    Array<f64> out(alloc);
    if (n == 0u) return out;

    ArenaTemp scratch = get_scratch(alloc);

    if (stable) {
        HashSet<f64> seen(scratch.allocator());
        seen.reserve(n / 2u + 1u);
        out.reserve(n);
        for (usize i = 0u; i < n; ++i) {
            if (is_nan(x[i])) {
                out.push_back(kNaN);
            } else if (seen.insert(x[i])) {
                out.push_back(x[i]);
            }
        }
        return out;
    }

    MutArrayRef<f64> buf = scratch.alloc_slice<f64>(n, kCacheLineSize);
    for (usize i = 0u; i < n; ++i) {
        const f64 v = x[i];
        buf[i] = (v == 0.0) ? 0.0 : v;
    }
    radix_sort<f64>(buf.data(), n, false, RadixNanOrder::Last, scratch.allocator());

    usize uniq = 1u;
    for (usize i = 1u; i < n; ++i) {
        if (is_nan(buf[i]) || buf[i] != buf[i - 1u]) {
            ++uniq;
        }
    }
    out.resize_uninit(uniq);
    usize w = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (i == 0u || is_nan(buf[i]) || buf[i] != buf[i - 1u]) {
            out[w++] = is_nan(buf[i]) ? kNaN : buf[i];
        }
    }
    return out;
}

UniqueIndexedF64 unique_indexed_f64(ArrayRef<f64> x, bool stable, bool last, Allocator* alloc) {
    UniqueIndexedF64 res(alloc);
    const usize n = x.size();
    if (n == 0u) return res;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    if (stable) {
        HashMap<f64, usize> pos_by_val(sa);
        pos_by_val.reserve(n / 2u + 1u);
        res.ic_1based.resize_uninit(n);

        if (last) {
            HashMap<f64, usize> last_idx(sa);
            last_idx.reserve(n / 2u + 1u);
            for (usize i = 0u; i < n; ++i) {
                if (!is_nan(x[i])) {
                    last_idx.put(x[i], i);
                }
            }
            HashSet<f64> seen(sa);
            seen.reserve(last_idx.size() + n / 2u);
            for (usize i = 0u; i < n; ++i) {
                if (is_nan(x[i])) {
                    res.values.push_back(kNaN);
                    res.ia_1based.push_back(as<f64>(i + 1u));
                    res.ic_1based[i] = as<f64>(res.values.size());
                    continue;
                }
                if (const usize* li = last_idx.get(x[i]); li && *li == i) {
                    if (seen.insert(x[i])) {
                        pos_by_val.put(x[i], res.values.size());
                        res.values.push_back(x[i]);
                        res.ia_1based.push_back(as<f64>(i + 1u));
                    }
                }
            }
            for (usize i = 0u; i < n; ++i) {
                if (is_nan(x[i])) continue;
                if (const usize* pv = pos_by_val.get(x[i])) {
                    res.ic_1based[i] = as<f64>(*pv + 1u);
                }
            }
        } else {
            for (usize i = 0u; i < n; ++i) {
                if (is_nan(x[i])) {
                    res.values.push_back(kNaN);
                    res.ia_1based.push_back(as<f64>(i + 1u));
                    res.ic_1based[i] = as<f64>(res.values.size());
                } else {
                    const auto ins = pos_by_val.try_insert(x[i], res.values.size());
                    if (ins.inserted) {
                        res.values.push_back(x[i]);
                        res.ia_1based.push_back(as<f64>(i + 1u));
                        res.ic_1based[i] = as<f64>(res.values.size());
                    } else {
                        res.ic_1based[i] = as<f64>(*ins.value + 1u);
                    }
                }
            }
        }
        return res;
    }

    HashMap<f64, usize> first_idx(sa);
    first_idx.reserve(n / 2u + 1u);
    Array<usize> nan_idx_order(sa);
    for (usize i = 0u; i < n; ++i) {
        if (is_nan(x[i])) {
            nan_idx_order.push_back(i);
        } else if (last) {
            first_idx.put(x[i], i);
        } else {
            first_idx.try_insert(x[i], i);
        }
    }

    struct IndexedVal {
        f64 v;
        usize orig_idx;
    };
    Array<IndexedVal> sorted(sa);
    sorted.reserve(first_idx.size() + nan_idx_order.size());
    for (const auto& entry : first_idx) {
        sorted.push_back(IndexedVal{entry.key, entry.value});
    }
    keel::sort(sorted.begin(), sorted.end(), [](const IndexedVal& a, const IndexedVal& b) noexcept {
        return a.v < b.v;
    });
    for (usize idx : nan_idx_order) {
        sorted.push_back(IndexedVal{kNaN, idx});
    }

    HashMap<f64, usize> rank_by_value(sa);
    rank_by_value.reserve(first_idx.size());
    const usize nan_rank_base = sorted.size() - nan_idx_order.size();
    for (usize r = 0u; r < nan_rank_base; ++r) {
        rank_by_value.put(sorted[r].v, r);
    }

    res.ic_1based.resize_uninit(n);
    usize nan_seen = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (is_nan(x[i])) {
            res.ic_1based[i] = as<f64>(nan_rank_base + nan_seen + 1u);
            ++nan_seen;
        } else {
            res.ic_1based[i] = as<f64>(*rank_by_value.get(x[i]) + 1u);
        }
    }

    res.values.resize_uninit(sorted.size());
    res.ia_1based.resize_uninit(sorted.size());
    for (usize i = 0u; i < sorted.size(); ++i) {
        res.values[i] = sorted[i].v;
        res.ia_1based[i] = as<f64>(sorted[i].orig_idx + 1u);
    }
    return res;
}

UniqueIndexedC64 unique_indexed_c64(ArrayRef<c64> x, bool stable, bool last, Allocator* alloc) {
    UniqueIndexedC64 res(alloc);
    const usize n = x.size();
    if (n == 0u) return res;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    struct UC {
        c64 v;
        usize first_idx;
    };
    Array<UC> uniq(sa);
    uniq.reserve(n);
    HashMap<c64, usize> pos_map(sa);
    pos_map.reserve(n / 2u + 1u);
    Array<usize> ic0(n, sa);

    for (usize i = 0u; i < n; ++i) {
        const c64 z = x[i];
        if (cx_is_nan(z)) {
            ic0[i] = uniq.size();
            uniq.push_back(UC{z, i});
        } else {
            const auto ins = pos_map.try_insert(z, uniq.size());
            if (ins.inserted) {
                ic0[i] = uniq.size();
                uniq.push_back(UC{z, i});
            } else {
                const usize found = *ins.value;
                ic0[i] = found;
                if (last) {
                    uniq[found].first_idx = i;
                }
            }
        }
    }

    const usize u = uniq.size();
    Array<usize> perm(u, sa);
    for (usize k = 0u; k < u; ++k) {
        perm[k] = k;
    }
    if (!stable) {
        keel::stable_sort(perm.begin(), perm.end(), [&](usize a, usize b) noexcept {
            return cx_uniq_less(uniq[a].v, uniq[b].v);
        });
    }
    Array<usize> new_rank(u, sa);
    for (usize k = 0u; k < u; ++k) {
        new_rank[perm[k]] = k;
    }

    res.values.resize_uninit(u);
    res.ia_1based.resize_uninit(u);
    res.ic_1based.resize_uninit(n);
    for (usize k = 0u; k < u; ++k) {
        res.values[k] = uniq[perm[k]].v;
        res.ia_1based[k] = as<f64>(uniq[perm[k]].first_idx + 1u);
    }
    for (usize i = 0u; i < n; ++i) {
        res.ic_1based[i] = as<f64>(new_rank[ic0[i]] + 1u);
    }
    return res;
}

UniqueIndexedStr unique_indexed_str(ArrayRef<String> x, bool stable, bool last, Allocator* alloc) {
    UniqueIndexedStr res(alloc);
    const usize n = x.size();
    if (n == 0u) return res;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    res.ic_1based.resize_uninit(n);
    if (stable) {
        HashMap<String, usize> seen(sa);
        seen.reserve(n / 2u + 1u);
        Array<usize> ia_vec(sa);
        ia_vec.reserve(n);
        res.values.reserve(n);
        for (usize i = 0u; i < n; ++i) {
            const StringRef s = x[i].as_ref();
            if (const usize* found = seen.get(s)) {
                if (last) {
                    ia_vec[*found] = i;
                }
                res.ic_1based[i] = as<f64>(*found + 1u);
            } else {
                const usize pos = res.values.size();
                seen.put(String::from(s, sa), pos);
                res.values.push_back(String::from(s, alloc));
                ia_vec.push_back(i);
                res.ic_1based[i] = as<f64>(pos + 1u);
            }
        }
        res.ia_1based = indices_0_to_1(ia_vec.as_ref(), alloc);
        return res;
    }

    HashMap<String, usize> idx_map(sa);
    idx_map.reserve(n / 2u + 1u);
    for (usize i = 0u; i < n; ++i) {
        if (last) {
            idx_map.put(x[i].clone(sa), i);
        } else {
            idx_map.try_insert(x[i].clone(sa), i);
        }
    }

    struct StrIdxPair {
        StringRef str;
        usize idx;
    };
    Array<StrIdxPair> sorted(sa);
    sorted.reserve(idx_map.size());
    for (const auto& kv : idx_map) {
        sorted.push_back(StrIdxPair{kv.key.as_ref(), kv.value});
    }
    keel::sort(sorted.begin(), sorted.end(), [](const StrIdxPair& a, const StrIdxPair& b) noexcept {
        return a.str < b.str;
    });

    HashMap<StringRef, usize> rank_map(sa);
    rank_map.reserve(sorted.size());
    res.values.reserve(sorted.size());
    res.ia_1based.resize_uninit(sorted.size());
    for (usize k = 0u; k < sorted.size(); ++k) {
        rank_map.put(sorted[k].str, k);
        res.values.push_back(String::from(sorted[k].str, alloc));
        res.ia_1based[k] = as<f64>(sorted[k].idx + 1u);
    }
    for (usize i = 0u; i < n; ++i) {
        const usize* rk = rank_map.get(x[i].as_ref());
        res.ic_1based[i] = as<f64>((rk ? *rk : usize{0}) + 1u);
    }
    return res;
}

void ismember_f64(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<u8> out_tf,
                  MutArrayRef<f64> out_loc_1based, Allocator* scratch_alloc) {
    const usize na = keel::min(a.size(), out_tf.size());
    const bool want_loc = (out_loc_1based.size() >= na && !out_loc_1based.empty());
    if (na == 0u) return;

    const usize nb = b.size();
    u8* tf = out_tf.data();
    f64* loc = want_loc ? out_loc_1based.data() : nullptr;

    if (nb == 0u) {
        keel::fill(tf, tf + na, u8{0});
        if (loc) keel::fill(loc, loc + na, 0.0);
        return;
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    if (!want_loc) {
        HashSet<f64> set_b = hash_set_no_nan(b, scratch.allocator());
        for (usize i = 0u; i < na; ++i) {
            const f64 v = a[i];
            tf[i] = (!is_nan(v) && set_b.contains(v)) ? u8{1} : u8{0};
        }
        return;
    }

    HashMap<f64, f64> idx_b(scratch.allocator());
    idx_b.reserve(nb);
    for (usize i = 0u; i < nb; ++i) {
        if (!is_nan(b[i])) {
            idx_b.try_insert(b[i], as<f64>(i + 1u));
        }
    }
    for (usize i = 0u; i < na; ++i) {
        const f64 v = a[i];
        const f64* found = is_nan(v) ? nullptr : idx_b.get(v);
        tf[i] = found ? u8{1} : u8{0};
        loc[i] = found ? *found : 0.0;
    }
}

void ismember_c64(ArrayRef<c64> a, ArrayRef<c64> b, MutArrayRef<u8> out_tf,
                  MutArrayRef<f64> out_loc_1based, Allocator* scratch_alloc) {
    const usize na = keel::min(a.size(), out_tf.size());
    const bool want_loc = (out_loc_1based.size() >= na && !out_loc_1based.empty());
    if (na == 0u) return;

    const usize nb = b.size();
    u8* tf = out_tf.data();
    f64* loc = want_loc ? out_loc_1based.data() : nullptr;

    if (nb == 0u) {
        keel::fill(tf, tf + na, u8{0});
        if (loc) keel::fill(loc, loc + na, 0.0);
        return;
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    HashMap<c64, f64> idx_b(scratch.allocator());
    idx_b.reserve(nb);
    for (usize i = 0u; i < nb; ++i) {
        const c64 z = b[i];
        if (!cx_is_nan(z)) {
            idx_b.try_insert(z, as<f64>(i + 1u));
        }
    }
    for (usize i = 0u; i < na; ++i) {
        const c64 z = a[i];
        if (cx_is_nan(z)) {
            tf[i] = u8{0};
            if (loc) loc[i] = 0.0;
            continue;
        }
        const f64* hit = idx_b.get(z);
        tf[i] = hit ? u8{1} : u8{0};
        if (loc) loc[i] = hit ? *hit : 0.0;
    }
}

void ismember_str(ArrayRef<String> a, ArrayRef<String> b, MutArrayRef<u8> out_tf,
                  MutArrayRef<f64> out_loc_1based, Allocator* scratch_alloc) {
    const usize na = keel::min(a.size(), out_tf.size());
    const bool want_loc = (out_loc_1based.size() >= na && !out_loc_1based.empty());
    if (na == 0u) return;

    const usize nb = b.size();
    u8* tf = out_tf.data();
    f64* loc = want_loc ? out_loc_1based.data() : nullptr;

    if (nb == 0u) {
        keel::fill(tf, tf + na, u8{0});
        if (loc) keel::fill(loc, loc + na, 0.0);
        return;
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* sa = scratch.allocator();
    HashMap<String, f64> idx_b(sa);
    idx_b.reserve(nb);
    for (usize i = 0u; i < nb; ++i) {
        idx_b.try_insert(b[i].clone(sa), as<f64>(i + 1u));
    }
    for (usize i = 0u; i < na; ++i) {
        const f64* hit = idx_b.get(a[i].as_ref());
        tf[i] = hit ? u8{1} : u8{0};
        if (loc) loc[i] = hit ? *hit : 0.0;
    }
}

Array<f64> set_op_f64(ArrayRef<f64> a, ArrayRef<f64> b, BinarySetOp op,
                      bool stable, Allocator* alloc) {
    Array<f64> out(alloc);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    switch (op) {
    case BinarySetOp::Union: {
        if (stable) {
            HashSet<f64> seen(sa);
            seen.reserve(a.size() + b.size());
            out.reserve(a.size() + b.size());
            for (usize i = 0u; i < a.size(); ++i) {
                if (!is_nan(a[i]) && seen.insert(a[i])) out.push_back(a[i]);
            }
            for (usize i = 0u; i < b.size(); ++i) {
                if (!is_nan(b[i]) && seen.insert(b[i])) out.push_back(b[i]);
            }
            return out;
        }
        HashSet<f64> s = hash_set_no_nan(a, sa);
        for (usize i = 0u; i < b.size(); ++i) {
            if (!is_nan(b[i])) s.insert(b[i]);
        }
        out.reserve(s.size());
        for (f64 v : s) out.push_back(v);
        keel::sort(out.begin(), out.end());
        return out;
    }
    case BinarySetOp::Intersect: {
        if (stable) {
            HashSet<f64> set_b = hash_set_no_nan(b, sa);
            HashSet<f64> seen(sa);
            seen.reserve(keel::min(a.size(), b.size()) / 2u + 1u);
            for (usize i = 0u; i < a.size(); ++i) {
                const f64 v = a[i];
                if (!is_nan(v) && set_b.contains(v) && seen.insert(v)) {
                    out.push_back(v);
                }
            }
            return out;
        }
        const bool a_smaller = (a.size() <= b.size());
        const ArrayRef<f64> small = a_smaller ? a : b;
        const ArrayRef<f64> large = a_smaller ? b : a;
        HashSet<f64> small_set = hash_set_no_nan(small, sa);
        HashSet<f64> seen_in_large(sa);
        seen_in_large.reserve(small_set.size());
        out.reserve(small_set.size());
        for (usize i = 0u; i < large.size(); ++i) {
            const f64 v = large[i];
            if (!is_nan(v) && small_set.contains(v) && seen_in_large.insert(v)) {
                out.push_back(v);
            }
        }
        keel::sort(out.begin(), out.end());
        return out;
    }
    case BinarySetOp::Diff: {
        HashSet<f64> set_b = hash_set_no_nan(b, sa);
        HashSet<f64> seen(sa);
        seen.reserve(a.size() / 2u + 1u);
        out.reserve(a.size());
        for (usize i = 0u; i < a.size(); ++i) {
            const f64 v = a[i];
            if (!is_nan(v) && !set_b.contains(v) && seen.insert(v)) {
                out.push_back(v);
            }
        }
        if (!stable) {
            keel::sort(out.begin(), out.end());
        }
        return out;
    }
    case BinarySetOp::Xor: {
        if (a.empty() && b.empty()) return out;
        HashSet<f64> set_a = hash_set_no_nan(a, sa);
        HashSet<f64> set_b = hash_set_no_nan(b, sa);
        if (stable) {
            HashSet<f64> seen(sa);
            seen.reserve(set_a.size() + set_b.size());
            out.reserve(a.size() + b.size());
            for (usize i = 0u; i < a.size(); ++i) {
                const f64 v = a[i];
                if (is_nan(v)) {
                    out.push_back(kNaN);
                } else if (!set_b.contains(v) && seen.insert(v)) {
                    out.push_back(v);
                }
            }
            for (usize i = 0u; i < b.size(); ++i) {
                const f64 v = b[i];
                if (is_nan(v)) {
                    out.push_back(kNaN);
                } else if (!set_a.contains(v) && seen.insert(v)) {
                    out.push_back(v);
                }
            }
            return out;
        }
        usize nan_count = 0u;
        for (usize i = 0u; i < a.size(); ++i) {
            if (is_nan(a[i])) ++nan_count;
        }
        for (usize i = 0u; i < b.size(); ++i) {
            if (is_nan(b[i])) ++nan_count;
        }
        out.reserve(set_a.size() + set_b.size() + nan_count);
        for (f64 v : set_a) {
            if (!set_b.contains(v)) out.push_back(v);
        }
        for (f64 v : set_b) {
            if (!set_a.contains(v)) out.push_back(v);
        }
        keel::sort(out.begin(), out.end());
        for (usize i = 0u; i < nan_count; ++i) {
            out.push_back(kNaN);
        }
        return out;
    }
    }
    return out;
}

Array<c64> set_op_c64(ArrayRef<c64> a, ArrayRef<c64> b, BinarySetOp op,
                      bool stable, Allocator* alloc) {
    Array<c64> out(alloc);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    HashSet<c64> set_b(sa);
    set_b.reserve(b.size());
    for (usize i = 0u; i < b.size(); ++i) {
        if (!cx_is_nan(b[i])) set_b.insert(b[i]);
    }

    HashSet<c64> seen(sa);
    seen.reserve(a.size() + b.size());

    if (op == BinarySetOp::Xor) {
        HashSet<c64> set_a(sa);
        set_a.reserve(a.size());
        for (usize i = 0u; i < a.size(); ++i) {
            if (!cx_is_nan(a[i])) set_a.insert(a[i]);
        }
        for (usize i = 0u; i < a.size(); ++i) {
            const c64 z = a[i];
            if (!cx_is_nan(z) && !set_b.contains(z) && seen.insert(z)) {
                out.push_back(z);
            }
        }
        for (usize i = 0u; i < b.size(); ++i) {
            const c64 z = b[i];
            if (!cx_is_nan(z) && !set_a.contains(z) && seen.insert(z)) {
                out.push_back(z);
            }
        }
    } else {
        auto consider = [&](c64 z) {
            if (cx_is_nan(z)) return;
            const bool in_b = set_b.contains(z);
            const bool keep = (op == BinarySetOp::Union) ? true
                            : (op == BinarySetOp::Intersect) ? in_b
                                                             : !in_b;
            if (keep && seen.insert(z)) {
                out.push_back(z);
            }
        };
        for (usize i = 0u; i < a.size(); ++i) consider(a[i]);
        if (op == BinarySetOp::Union) {
            for (usize i = 0u; i < b.size(); ++i) consider(b[i]);
        }
    }

    if (!stable) {
        keel::stable_sort(out.begin(), out.end(), cx_mag_angle_less);
    }
    return out;
}

SetOpIndices set_op_indices_f64(BinarySetOp op, ArrayRef<f64> a, ArrayRef<f64> b,
                                ArrayRef<f64> result, bool want_ib, Allocator* alloc) {
    SetOpIndices res(alloc);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    HashMap<f64, usize> map_a(sa);
    build_first_index_map(a, map_a);

    const usize k = result.size();
    if (op == BinarySetOp::Union || op == BinarySetOp::Xor) {
        HashMap<f64, usize> map_b(sa);
        if (want_ib) {
            build_first_index_map(b, map_b);
        }
        res.ia_1based.reserve(k);
        if (want_ib) res.ib_1based.reserve(k);
        for (usize i = 0u; i < k; ++i) {
            const f64 v = result[i];
            const usize ai = setop_first_index(a, map_a, v);
            if (ai != 0u) {
                res.ia_1based.push_back(as<f64>(ai));
            } else if (want_ib) {
                res.ib_1based.push_back(as<f64>(setop_first_index(b, map_b, v)));
            }
        }
        return res;
    }

    res.ia_1based.resize_uninit(k);
    for (usize i = 0u; i < k; ++i) {
        res.ia_1based[i] = as<f64>(setop_first_index(a, map_a, result[i]));
    }
    if (op == BinarySetOp::Intersect && want_ib) {
        HashMap<f64, usize> map_b(sa);
        build_first_index_map(b, map_b);
        res.ib_1based.resize_uninit(k);
        for (usize i = 0u; i < k; ++i) {
            res.ib_1based[i] = as<f64>(setop_first_index(b, map_b, result[i]));
        }
    }
    return res;
}

Array<String> set_op_str(ArrayRef<String> a, ArrayRef<String> b, BinarySetOp op,
                         bool stable, Allocator* alloc) {
    Array<String> out(alloc);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    HashSet<String> set_b(sa);
    set_b.reserve(b.size());
    for (usize i = 0u; i < b.size(); ++i) set_b.insert(b[i].clone(sa));

    HashSet<String> seen(sa);
    seen.reserve(a.size() + b.size());

    if (op == BinarySetOp::Xor) {
        HashSet<String> set_a(sa);
        set_a.reserve(a.size());
        for (usize i = 0u; i < a.size(); ++i) set_a.insert(a[i].clone(sa));
        for (usize i = 0u; i < a.size(); ++i) {
            const StringRef s = a[i].as_ref();
            if (!set_b.contains(s) && seen.insert(String::from(s, sa))) {
                out.push_back(String::from(s, alloc));
            }
        }
        for (usize i = 0u; i < b.size(); ++i) {
            const StringRef s = b[i].as_ref();
            if (!set_a.contains(s) && seen.insert(String::from(s, sa))) {
                out.push_back(String::from(s, alloc));
            }
        }
    } else {
        auto consider = [&](StringRef s) {
            const bool in_b = set_b.contains(s);
            const bool keep = (op == BinarySetOp::Union) ? true
                            : (op == BinarySetOp::Intersect) ? in_b
                                                             : !in_b;
            if (keep && seen.insert(String::from(s, sa))) {
                out.push_back(String::from(s, alloc));
            }
        };
        for (usize i = 0u; i < a.size(); ++i) consider(a[i].as_ref());
        if (op == BinarySetOp::Union) {
            for (usize i = 0u; i < b.size(); ++i) consider(b[i].as_ref());
        }
    }

    if (!stable) {
        keel::sort(out.begin(), out.end(), [](const String& x, const String& y) noexcept {
            return x.as_ref() < y.as_ref();
        });
    }
    return out;
}

SetOpIndices set_op_indices_c64(BinarySetOp op, ArrayRef<c64> a, ArrayRef<c64> b,
                                ArrayRef<c64> result, bool want_ib, Allocator* alloc) {
    SetOpIndices res(alloc);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    HashMap<c64, usize> map_a(sa);
    map_a.reserve(a.size() / 2u + 1u);
    for (usize i = 0u; i < a.size(); ++i) {
        if (!cx_is_nan(a[i])) map_a.try_insert(a[i], i + 1u);
    }

    const usize k = result.size();
    if (op == BinarySetOp::Union || op == BinarySetOp::Xor) {
        HashMap<c64, usize> map_b(sa);
        if (want_ib) {
            map_b.reserve(b.size() / 2u + 1u);
            for (usize i = 0u; i < b.size(); ++i) {
                if (!cx_is_nan(b[i])) map_b.try_insert(b[i], i + 1u);
            }
        }
        res.ia_1based.reserve(k);
        if (want_ib) res.ib_1based.reserve(k);
        for (usize i = 0u; i < k; ++i) {
            const c64 z = result[i];
            const usize* ai = cx_is_nan(z) ? nullptr : map_a.get(z);
            if (ai) {
                res.ia_1based.push_back(as<f64>(*ai));
            } else if (want_ib) {
                const usize* bi = cx_is_nan(z) ? nullptr : map_b.get(z);
                res.ib_1based.push_back(as<f64>(bi ? *bi : usize{0}));
            }
        }
        return res;
    }

    res.ia_1based.resize_uninit(k);
    for (usize i = 0u; i < k; ++i) {
        const usize* ai = cx_is_nan(result[i]) ? nullptr : map_a.get(result[i]);
        res.ia_1based[i] = as<f64>(ai ? *ai : usize{0});
    }
    if (op == BinarySetOp::Intersect && want_ib) {
        HashMap<c64, usize> map_b(sa);
        map_b.reserve(b.size() / 2u + 1u);
        for (usize i = 0u; i < b.size(); ++i) {
            if (!cx_is_nan(b[i])) map_b.try_insert(b[i], i + 1u);
        }
        res.ib_1based.resize_uninit(k);
        for (usize i = 0u; i < k; ++i) {
            const usize* bi = cx_is_nan(result[i]) ? nullptr : map_b.get(result[i]);
            res.ib_1based[i] = as<f64>(bi ? *bi : usize{0});
        }
    }
    return res;
}

SetOpIndices set_op_indices_str(BinarySetOp op, ArrayRef<String> a, ArrayRef<String> b,
                                ArrayRef<String> result, bool want_ib, Allocator* alloc) {
    SetOpIndices res(alloc);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    HashMap<String, usize> map_a(sa);
    map_a.reserve(a.size() / 2u + 1u);
    for (usize i = 0u; i < a.size(); ++i) {
        map_a.try_insert(a[i].clone(sa), i + 1u);
    }

    const usize k = result.size();
    if (op == BinarySetOp::Union || op == BinarySetOp::Xor) {
        HashMap<String, usize> map_b(sa);
        if (want_ib) {
            map_b.reserve(b.size() / 2u + 1u);
            for (usize i = 0u; i < b.size(); ++i) {
                map_b.try_insert(b[i].clone(sa), i + 1u);
            }
        }
        res.ia_1based.reserve(k);
        if (want_ib) res.ib_1based.reserve(k);
        for (usize i = 0u; i < k; ++i) {
            const StringRef s = result[i].as_ref();
            if (const usize* ai = map_a.get(s)) {
                res.ia_1based.push_back(as<f64>(*ai));
            } else if (want_ib) {
                const usize* bi = map_b.get(s);
                res.ib_1based.push_back(as<f64>(bi ? *bi : usize{0}));
            }
        }
        return res;
    }

    res.ia_1based.resize_uninit(k);
    for (usize i = 0u; i < k; ++i) {
        const usize* ai = map_a.get(result[i].as_ref());
        res.ia_1based[i] = as<f64>(ai ? *ai : usize{0});
    }
    if (op == BinarySetOp::Intersect && want_ib) {
        HashMap<String, usize> map_b(sa);
        map_b.reserve(b.size() / 2u + 1u);
        for (usize i = 0u; i < b.size(); ++i) {
            map_b.try_insert(b[i].clone(sa), i + 1u);
        }
        res.ib_1based.resize_uninit(k);
        for (usize i = 0u; i < k; ++i) {
            const usize* bi = map_b.get(result[i].as_ref());
            res.ib_1based[i] = as<f64>(bi ? *bi : usize{0});
        }
    }
    return res;
}

UniqueRowsResult unique_rows_f64(MatRef<f64> x, bool stable, bool last,
                                 bool want_indices, Allocator* alloc) {
    UniqueRowsResult res(alloc);
    const usize rows = x.rows();
    const usize cols = x.cols();
    res.cols = cols;
    if (rows == 0u) {
        res.out_rows = 0u;
        return res;
    }

    const f64* src = x.data();
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    if (stable) {
        Array<usize> uniq_rows(sa);
        uniq_rows.reserve(rows);
        if (last) {
            HashMap<RowKey, usize> last_idx(sa);
            last_idx.reserve(rows);
            for (usize r = 0u; r < rows; ++r) {
                if (!row_has_nan(src, rows, cols, r)) {
                    last_idx.put(extract_row_key(src, cols, rows, r, sa), r);
                }
            }
            HashMap<RowKey, usize> pos_by_key(sa);
            pos_by_key.reserve(last_idx.size());
            HashMap<usize, usize> pos_by_nan_row(sa);
            for (usize r = 0u; r < rows; ++r) {
                if (row_has_nan(src, rows, cols, r)) {
                    pos_by_nan_row.put(r, uniq_rows.size());
                    uniq_rows.push_back(r);
                    continue;
                }
                RowKey key = extract_row_key(src, cols, rows, r, sa);
                const usize* li = last_idx.get(key);
                if (li && *li == r) {
                    if (pos_by_key.try_insert(keel::move(key), uniq_rows.size()).inserted) {
                        uniq_rows.push_back(r);
                    }
                }
            }
            if (want_indices) {
                res.ic_1based.resize_uninit(rows);
                for (usize r = 0u; r < rows; ++r) {
                    const usize pos = row_has_nan(src, rows, cols, r)
                        ? *pos_by_nan_row.get(r)
                        : *pos_by_key.get(extract_row_key(src, cols, rows, r, sa));
                    res.ic_1based[r] = as<f64>(pos + 1u);
                }
                res.ia_1based = indices_0_to_1(uniq_rows.as_ref(), alloc);
            }
        } else {
            HashMap<RowKey, usize> pos_by_key(sa);
            pos_by_key.reserve(rows);
            HashMap<usize, usize> pos_by_nan_row(sa);
            for (usize r = 0u; r < rows; ++r) {
                if (row_has_nan(src, rows, cols, r)) {
                    if (want_indices) {
                        pos_by_nan_row.put(r, uniq_rows.size());
                    }
                    uniq_rows.push_back(r);
                } else if (pos_by_key.try_insert(extract_row_key(src, cols, rows, r, sa),
                                                 uniq_rows.size()).inserted) {
                    uniq_rows.push_back(r);
                }
            }
            if (want_indices) {
                res.ic_1based.resize_uninit(rows);
                for (usize r = 0u; r < rows; ++r) {
                    const usize pos = row_has_nan(src, rows, cols, r)
                        ? *pos_by_nan_row.get(r)
                        : *pos_by_key.get(extract_row_key(src, cols, rows, r, sa));
                    res.ic_1based[r] = as<f64>(pos + 1u);
                }
                res.ia_1based = indices_0_to_1(uniq_rows.as_ref(), alloc);
            }
        }
        res.out_rows = uniq_rows.size();
        res.rows_colmajor = gather_rows(src, rows, cols, uniq_rows.as_ref(), alloc);
        return res;
    }

    HashMap<RowKey, usize> first_idx(sa);
    first_idx.reserve(rows);
    Array<usize> nan_row_order(sa);
    for (usize r = 0u; r < rows; ++r) {
        if (row_has_nan(src, rows, cols, r)) {
            nan_row_order.push_back(r);
        } else if (last) {
            first_idx.put(extract_row_key(src, cols, rows, r, sa), r);
        } else {
            first_idx.try_insert(extract_row_key(src, cols, rows, r, sa), r);
        }
    }

    Array<usize> uniq_rows(sa);
    uniq_rows.reserve(first_idx.size() + nan_row_order.size());
    for (const auto& entry : first_idx) {
        uniq_rows.push_back(entry.value);
    }
    keel::sort(uniq_rows.begin(), uniq_rows.end(), [src, cols, rows](usize a, usize b) noexcept {
        return cmp_rows_lex(src, rows, cols, a, b) < 0;
    });
    const usize nan_rank_base = uniq_rows.size();
    uniq_rows.append(nan_row_order.as_ref());

    if (want_indices) {
        HashMap<RowKey, usize> rank_by_key(sa);
        rank_by_key.reserve(nan_rank_base);
        for (usize r = 0u; r < nan_rank_base; ++r) {
            rank_by_key.put(extract_row_key(src, cols, rows, uniq_rows[r], sa), r);
        }
        res.ic_1based.resize_uninit(rows);
        usize nan_seen = 0u;
        for (usize r = 0u; r < rows; ++r) {
            if (row_has_nan(src, rows, cols, r)) {
                res.ic_1based[r] = as<f64>(nan_rank_base + nan_seen + 1u);
                ++nan_seen;
            } else {
                res.ic_1based[r] = as<f64>(*rank_by_key.get(extract_row_key(src, cols, rows, r, sa)) + 1u);
            }
        }
        res.ia_1based = indices_0_to_1(uniq_rows.as_ref(), alloc);
    }

    res.out_rows = uniq_rows.size();
    res.rows_colmajor = gather_rows(src, rows, cols, uniq_rows.as_ref(), alloc);
    return res;
}

void ismember_rows_f64(MatRef<f64> a, MatRef<f64> b, MutArrayRef<u8> out_tf,
                       MutArrayRef<f64> out_loc_1based, Allocator* scratch_alloc) {
    const usize ar = keel::min(a.rows(), out_tf.size());
    const usize ac = a.cols();
    const usize br = b.rows();
    const usize bc = b.cols();
    const bool want_loc = (out_loc_1based.size() >= ar && !out_loc_1based.empty());
    if (ar == 0u) return;

    u8* tfd = out_tf.data();
    f64* lo = want_loc ? out_loc_1based.data() : nullptr;

    if (br == 0u || ac != bc) {
        keel::fill(tfd, tfd + ar, u8{0});
        if (lo) keel::fill(lo, lo + ar, 0.0);
        return;
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* sa = scratch.allocator();
    HashMap<RowKey, f64> bmap(sa);
    bmap.reserve(br);
    const f64* bd = b.data();
    for (usize r = 0u; r < br; ++r) {
        if (!row_has_nan(bd, br, bc, r)) {
            bmap.try_insert(extract_row_key(bd, bc, br, r, sa), as<f64>(r + 1u));
        }
    }

    const f64* ad = a.data();
    for (usize r = 0u; r < ar; ++r) {
        if (row_has_nan(ad, ar, ac, r)) {
            tfd[r] = u8{0};
            if (lo) lo[r] = 0.0;
            continue;
        }
        const RowKey key = extract_row_key(ad, ac, ar, r, sa);
        const f64* found = bmap.get(key);
        tfd[r] = found ? u8{1} : u8{0};
        if (lo) lo[r] = found ? *found : 0.0;
    }
}

SetOpRowsResult set_op_rows_f64(MatRef<f64> a, MatRef<f64> b, BinarySetOp op,
                                bool want_indices, Allocator* alloc) {
    SetOpRowsResult res(alloc);
    const usize ar = a.rows();
    const usize ac = a.cols();
    const usize br = b.rows();
    const usize bc = b.cols();
    if (ar > 0u && br > 0u && ac != bc) {
        return res;
    }
    const usize cols = (ar > 0u) ? ac : bc;
    res.cols = cols;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    if (op == BinarySetOp::Union || op == BinarySetOp::Xor) {
        const usize nr = ar + br;
        if (nr == 0u) {
            res.out_rows = 0u;
            return res;
        }
        Array<f64> combined(sa);
        combined.resize_uninit(nr * cols);
        f64* cd = combined.data();
        const f64* ad = (ar > 0u) ? a.data() : nullptr;
        const f64* bd = (br > 0u) ? b.data() : nullptr;
        for (usize c = 0u; c < cols; ++c) {
            for (usize r = 0u; r < ar; ++r) cd[c * nr + r] = ad[c * ar + r];
            for (usize r = 0u; r < br; ++r) cd[c * nr + ar + r] = bd[c * br + r];
        }

        if (op == BinarySetOp::Union) {
            UniqueRowsResult ur = unique_rows_f64(MatRef<f64>(combined.as_ref(), nr, cols), false, false,
                                                  want_indices, alloc);
            res.rows_colmajor = keel::move(ur.rows_colmajor);
            res.out_rows = ur.out_rows;
            res.cols = cols;
            if (want_indices) {
                for (usize i = 0u; i < ur.ia_1based.size(); ++i) {
                    const usize idx1 = as<usize>(ur.ia_1based[i]);
                    if (idx1 <= ar) {
                        res.ia_1based.push_back(as<f64>(idx1));
                    } else {
                        res.ib_1based.push_back(as<f64>(idx1 - ar));
                    }
                }
            }
            return res;
        }

        const f64* cdp = combined.data();
        HashSet<RowKey> aset(sa);
        HashSet<RowKey> bset(sa);
        aset.reserve(ar);
        bset.reserve(br);
        for (usize r = 0u; r < ar; ++r) {
            if (!row_has_nan(cdp, nr, cols, r)) {
                aset.insert(extract_row_key(cdp, cols, nr, r, sa));
            }
        }
        for (usize r = 0u; r < br; ++r) {
            if (!row_has_nan(cdp, nr, cols, ar + r)) {
                bset.insert(extract_row_key(cdp, cols, nr, ar + r, sa));
            }
        }

        HashSet<RowKey> seen(sa);
        seen.reserve(nr);
        Array<usize> non_nan(sa);
        Array<usize> nan_idx(sa);
        for (usize ci = 0u; ci < nr; ++ci) {
            const bool from_a = (ci < ar);
            if (row_has_nan(cdp, nr, cols, ci)) {
                nan_idx.push_back(ci);
                continue;
            }
            RowKey key = extract_row_key(cdp, cols, nr, ci, sa);
            const HashSet<RowKey>& other = from_a ? bset : aset;
            if (other.contains(key)) continue;
            if (seen.insert(keel::move(key))) {
                non_nan.push_back(ci);
            }
        }
        keel::sort(non_nan.begin(), non_nan.end(), [cdp, cols, nr](usize lhs, usize rhs) noexcept {
            return cmp_rows_lex(cdp, nr, cols, lhs, rhs) < 0;
        });
        non_nan.append(nan_idx.as_ref());

        res.out_rows = non_nan.size();
        if (want_indices) {
            for (usize ci : non_nan) {
                if (ci < ar) {
                    res.ia_1based.push_back(as<f64>(ci + 1u));
                } else {
                    res.ib_1based.push_back(as<f64>(ci - ar + 1u));
                }
            }
        }
        res.rows_colmajor = gather_rows(cdp, nr, cols, non_nan.as_ref(), alloc);
        return res;
    }

    const bool want_in_b = (op == BinarySetOp::Intersect);
    if (ar == 0u) {
        res.out_rows = 0u;
        return res;
    }

    const f64* ad = a.data();
    const f64* bd = (br > 0u) ? b.data() : nullptr;

    HashMap<RowKey, usize> bset(sa);
    bset.reserve(br);
    for (usize r = 0u; r < br; ++r) {
        if (!row_has_nan(bd, br, bc, r)) {
            bset.try_insert(extract_row_key(bd, bc, br, r, sa), r + 1u);
        }
    }

    HashSet<RowKey> seen(sa);
    seen.reserve(ar);
    Array<usize> non_nan(sa);
    Array<usize> nan_idx(sa);
    for (usize r = 0u; r < ar; ++r) {
        if (row_has_nan(ad, ar, ac, r)) {
            if (!want_in_b) nan_idx.push_back(r);
            continue;
        }
        RowKey key = extract_row_key(ad, ac, ar, r, sa);
        if (bset.contains(key) != want_in_b) continue;
        if (seen.insert(keel::move(key))) {
            non_nan.push_back(r);
        }
    }
    keel::sort(non_nan.begin(), non_nan.end(), [ad, ac, ar](usize lhs, usize rhs) noexcept {
        return cmp_rows_lex(ad, ar, ac, lhs, rhs) < 0;
    });
    non_nan.append(nan_idx.as_ref());

    res.out_rows = non_nan.size();
    if (want_indices) {
        res.ia_1based = indices_0_to_1(non_nan.as_ref(), alloc);
        if (want_in_b) {
            res.ib_1based.resize_uninit(non_nan.size());
            for (usize i = 0u; i < non_nan.size(); ++i) {
                const RowKey key = extract_row_key(ad, ac, ar, non_nan[i], sa);
                res.ib_1based[i] = as<f64>(*bset.get(key));
            }
        }
    }
    res.rows_colmajor = gather_rows(ad, ar, cols, non_nan.as_ref(), alloc);
    return res;
}

bool allunique_f64(ArrayRef<f64> x, Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n <= 1u) return true;
    ArenaTemp scratch = get_scratch(scratch_alloc);
    HashSet<f64> seen(scratch.allocator());
    seen.reserve(n);
    for (usize i = 0u; i < n; ++i) {
        if (is_nan(x[i])) continue;
        if (!seen.insert(x[i])) return false;
    }
    return true;
}

usize numunique_f64(ArrayRef<f64> x, Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n == 0u) return usize{0};
    ArenaTemp scratch = get_scratch(scratch_alloc);
    HashSet<f64> seen(scratch.allocator());
    seen.reserve(n);
    usize nan_count = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (is_nan(x[i])) ++nan_count;
        else seen.insert(x[i]);
    }
    return seen.size() + nan_count;
}

void ismembertol_f64(ArrayRef<f64> a, ArrayRef<f64> s, f64 tol, MutArrayRef<u8> out_tf,
                     MutArrayRef<f64> out_loc_1based) noexcept {
    const usize na = keel::min(a.size(), out_tf.size());
    const usize ns = s.size();
    const bool want_loc = (out_loc_1based.size() >= na && !out_loc_1based.empty());
    for (usize i = 0u; i < na; ++i) {
        usize hit_idx = 0u;
        for (usize j = 0u; j < ns; ++j) {
            if (nearly_equal_tol(a[i], s[j], tol)) {
                hit_idx = j + 1u;
                break;
            }
        }
        out_tf[i] = (hit_idx > 0u) ? u8{1} : u8{0};
        if (want_loc) out_loc_1based[i] = as<f64>(hit_idx);
    }
}

bool allunique_c64(ArrayRef<c64> x, Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n <= 1u) return true;
    ArenaTemp scratch = get_scratch(scratch_alloc);
    HashSet<c64> seen(scratch.allocator());
    seen.reserve(n);
    for (usize i = 0u; i < n; ++i) {
        if (cx_is_nan(x[i])) continue;
        if (!seen.insert(x[i])) return false;
    }
    return true;
}

usize numunique_c64(ArrayRef<c64> x, Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n == 0u) return usize{0};
    ArenaTemp scratch = get_scratch(scratch_alloc);
    HashSet<c64> seen(scratch.allocator());
    seen.reserve(n);
    usize nan_count = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (cx_is_nan(x[i])) ++nan_count;
        else seen.insert(x[i]);
    }
    return seen.size() + nan_count;
}

bool allunique_str(ArrayRef<String> x, Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n <= 1u) return true;
    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* sa = scratch.allocator();
    HashSet<String> seen(sa);
    seen.reserve(n);
    for (usize i = 0u; i < n; ++i) {
        if (!seen.insert(x[i].clone(sa))) return false;
    }
    return true;
}

usize numunique_str(ArrayRef<String> x, Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n == 0u) return usize{0};
    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* sa = scratch.allocator();
    HashSet<String> seen(sa);
    seen.reserve(n);
    for (usize i = 0u; i < n; ++i) {
        seen.insert(x[i].clone(sa));
    }
    return seen.size();
}

UniqueIndexedF64 uniquetol_indexed_f64(ArrayRef<f64> x, f64 tol, Allocator* alloc) {
    UniqueIndexedF64 res(alloc);
    const usize n = x.size();
    if (n == 0u) return res;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    struct TolElem {
        f64 v;
        usize orig;
    };
    Array<TolElem> vals(sa);
    vals.reserve(n);
    f64 data_scale = 0.0;
    for (usize i = 0u; i < n; ++i) {
        vals.push_back(TolElem{x[i], i});
        if (!is_nan(x[i])) {
            const f64 m = abs(x[i]);
            if (m > data_scale) data_scale = m;
        }
    }
    keel::stable_sort(vals.begin(), vals.end(), [](const TolElem& a, const TolElem& b) noexcept {
        if (is_nan(b.v)) return !is_nan(a.v);
        if (is_nan(a.v)) return false;
        return a.v < b.v;
    });

    const f64 tol_abs = tol * data_scale;
    res.values.reserve(n);
    res.ia_1based.reserve(n);
    res.ic_1based.resize_uninit(n);
    for (usize i = 0u; i < vals.size(); ++i) {
        const f64 v = vals[i].v;
        if (is_nan(v)) {
            const usize grp = res.values.size();
            res.values.push_back(v);
            res.ia_1based.push_back(as<f64>(vals[i].orig + 1u));
            res.ic_1based[vals[i].orig] = as<f64>(grp + 1u);
            continue;
        }
        if (res.values.empty() || is_nan(res.values.back()) || abs(v - res.values.back()) > tol_abs) {
            res.values.push_back(v);
            res.ia_1based.push_back(as<f64>(vals[i].orig + 1u));
        }
        res.ic_1based[vals[i].orig] = as<f64>(res.values.size());
    }
    return res;
}

Array<f64> uniquetol_f64(ArrayRef<f64> x, f64 tol, Allocator* alloc) {
    Array<f64> out(alloc);
    const usize n = x.size();
    if (n == 0u) return out;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> vals(scratch.allocator());
    vals.reserve(n);
    f64 data_scale = 0.0;
    for (usize i = 0u; i < n; ++i) {
        vals.push_back(x[i]);
        if (!is_nan(x[i])) {
            const f64 m = abs(x[i]);
            if (m > data_scale) data_scale = m;
        }
    }
    keel::sort(vals.begin(), vals.end(), [](f64 a, f64 b) noexcept {
        if (is_nan(b)) return !is_nan(a);
        if (is_nan(a)) return false;
        return a < b;
    });

    const f64 tol_abs = tol * data_scale;
    out.reserve(n);
    for (usize i = 0u; i < vals.size(); ++i) {
        const f64 v = vals[i];
        if (is_nan(v)) {
            out.push_back(v);
            continue;
        }
        if (out.empty() || is_nan(out.back()) || abs(v - out.back()) > tol_abs) {
            out.push_back(v);
        }
    }
    return out;
}

namespace {

[[nodiscard]] inline bool tol_scalar_match(f64 x, f64 y, f64 tol, f64 ds) noexcept {
    if (is_nan(x) || is_nan(y)) return false;
    if (x == y) return true;
    if (!is_finite(x) || !is_finite(y)) return false;
    if (is_inf(ds)) return true;
    return abs(x - y) <= tol * ds;
}

[[nodiscard]] inline f64 finite_max_abs(ArrayRef<f64> a, ArrayRef<f64> b = {}) noexcept {
    f64 m = 0.0;
    for (usize i = 0u; i < a.size(); ++i) {
        if (is_finite(a[i])) {
            const f64 v = abs(a[i]);
            if (v > m) m = v;
        }
    }
    for (usize i = 0u; i < b.size(); ++i) {
        if (is_finite(b[i])) {
            const f64 v = abs(b[i]);
            if (v > m) m = v;
        }
    }
    return m;
}

void compute_col_datascale(const f64* a, usize a_rows, const f64* b, usize b_rows,
                           usize cols, const TolSetOptions& opts, MutArrayRef<f64> out_ds) noexcept {
    for (usize c = 0u; c < cols; ++c) {
        if (opts.has_data_scale && !opts.data_scale.empty()) {
            out_ds[c] = (opts.data_scale.size() == 1u) ? opts.data_scale[0] : opts.data_scale[c];
            continue;
        }
        f64 m = 0.0;
        if (a != nullptr) {
            const f64* ac = a + c * a_rows;
            for (usize r = 0u; r < a_rows; ++r) {
                if (is_finite(ac[r])) {
                    const f64 v = abs(ac[r]);
                    if (v > m) m = v;
                }
            }
        }
        if (b != nullptr) {
            const f64* bc = b + c * b_rows;
            for (usize r = 0u; r < b_rows; ++r) {
                if (is_finite(bc[r])) {
                    const f64 v = abs(bc[r]);
                    if (v > m) m = v;
                }
            }
        }
        out_ds[c] = m;
    }
}

[[nodiscard]] inline bool rows_tol_match(const f64* a, usize a_rows, usize ra,
                                         const f64* b, usize b_rows, usize rb,
                                         usize cols, f64 tol, ArrayRef<f64> ds) noexcept {
    for (usize c = 0u; c < cols; ++c) {
        if (!tol_scalar_match(a[c * a_rows + ra], b[c * b_rows + rb], tol, ds[c])) {
            return false;
        }
    }
    return true;
}

} // namespace

IsmemberTolResult ismembertol_opts_f64(ArrayRef<f64> a, usize a_rows, usize a_cols,
                                       ArrayRef<f64> b, usize b_rows, usize b_cols,
                                       f64 tol, const TolSetOptions& opts,
                                       bool want_loc, Allocator* alloc) {
    IsmemberTolResult res(alloc);
    const usize na = opts.by_rows ? a_rows : a.size();
    const usize nb = opts.by_rows ? b_rows : b.size();
    res.tf.resize_uninit(na);
    if (na == 0u) {
        if (want_loc && opts.output_all_indices) res.all_offsets.push_back(usize{0});
        return res;
    }

    if (want_loc && !opts.output_all_indices) {
        res.loc_1based.resize_uninit(na);
    } else if (want_loc && opts.output_all_indices) {
        res.all_offsets.reserve(na + 1u);
        res.all_offsets.push_back(usize{0});
    }

    if (!opts.by_rows) {
        const f64 ds = (opts.has_data_scale && !opts.data_scale.empty())
            ? opts.data_scale[0]
            : finite_max_abs(a, b);
        for (usize i = 0u; i < na; ++i) {
            usize first_hit = 0u;
            for (usize j = 0u; j < nb; ++j) {
                if (tol_scalar_match(a[i], b[j], tol, ds)) {
                    if (first_hit == 0u) first_hit = j + 1u;
                    if (!want_loc || !opts.output_all_indices) break;
                    res.all_indices_1based.push_back(as<f64>(j + 1u));
                }
            }
            res.tf[i] = (first_hit > 0u) ? u8{1} : u8{0};
            if (want_loc) {
                if (opts.output_all_indices) {
                    if (first_hit == 0u) res.all_indices_1based.push_back(0.0);
                    res.all_offsets.push_back(res.all_indices_1based.size());
                } else {
                    res.loc_1based[i] = as<f64>(first_hit);
                }
            }
        }
        return res;
    }

    const usize cols = keel::min(a_cols, b_cols);
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> ds(scratch.allocator());
    ds.resize_uninit(a_cols);
    compute_col_datascale(a.data(), a_rows, b.data(), b_rows, a_cols, opts, ds.as_mut_ref());

    for (usize i = 0u; i < na; ++i) {
        usize first_hit = 0u;
        if (cols == a_cols) {
            for (usize j = 0u; j < nb; ++j) {
                if (rows_tol_match(a.data(), a_rows, i, b.data(), b_rows, j, cols, tol, ds.as_ref())) {
                    if (first_hit == 0u) first_hit = j + 1u;
                    if (!want_loc || !opts.output_all_indices) break;
                    res.all_indices_1based.push_back(as<f64>(j + 1u));
                }
            }
        }
        res.tf[i] = (first_hit > 0u) ? u8{1} : u8{0};
        if (want_loc) {
            if (opts.output_all_indices) {
                if (first_hit == 0u) res.all_indices_1based.push_back(0.0);
                res.all_offsets.push_back(res.all_indices_1based.size());
            } else {
                res.loc_1based[i] = as<f64>(first_hit);
            }
        }
    }
    return res;
}

UniqueTolResult uniquetol_opts_f64(ArrayRef<f64> x, usize rows, usize cols,
                                   f64 tol, const TolSetOptions& opts,
                                   bool want_ia, bool want_ic, Allocator* alloc) {
    UniqueTolResult res(alloc);
    res.cols = opts.by_rows ? cols : 1u;
    const usize n = opts.by_rows ? rows : x.size();
    if (n == 0u) {
        if (want_ia && opts.output_all_indices) res.all_offsets.push_back(usize{0});
        return res;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    if (!opts.by_rows) {
        const f64 ds = (opts.has_data_scale && !opts.data_scale.empty())
            ? opts.data_scale[0]
            : finite_max_abs(x);
        struct TolElem { f64 v; usize orig; };
        Array<TolElem> vals(sa);
        vals.reserve(n);
        for (usize i = 0u; i < n; ++i) vals.push_back(TolElem{x[i], i});
        keel::stable_sort(vals.begin(), vals.end(), [](const TolElem& a, const TolElem& b) noexcept {
            if (is_nan(b.v)) return !is_nan(a.v);
            if (is_nan(a.v)) return false;
            return a.v < b.v;
        });

        res.values.reserve(n);
        if (want_ic) res.ic_1based.resize_uninit(n);
        if (want_ia && !opts.output_all_indices) res.ia_1based.reserve(n);
        if (want_ia && opts.output_all_indices) res.all_offsets.push_back(usize{0});

        Array<usize> cluster_members(sa);
        auto flush_cluster = [&]() {
            if (cluster_members.empty() || !want_ia || !opts.output_all_indices) return;
            keel::sort(cluster_members.begin(), cluster_members.end());
            for (usize idx : cluster_members) {
                res.all_ia_1based.push_back(as<f64>(idx + 1u));
            }
            res.all_offsets.push_back(res.all_ia_1based.size());
            cluster_members.clear();
        };

        for (usize i = 0u; i < vals.size(); ++i) {
            const f64 v = vals[i].v;
            if (is_nan(v)) {
                flush_cluster();
                res.values.push_back(v);
                if (want_ia) {
                    if (opts.output_all_indices) {
                        res.all_ia_1based.push_back(as<f64>(vals[i].orig + 1u));
                        res.all_offsets.push_back(res.all_ia_1based.size());
                    } else {
                        res.ia_1based.push_back(as<f64>(vals[i].orig + 1u));
                    }
                }
                if (want_ic) res.ic_1based[vals[i].orig] = as<f64>(res.values.size());
                continue;
            }
            if (res.values.empty() || is_nan(res.values.back()) || !tol_scalar_match(v, res.values.back(), tol, ds)) {
                flush_cluster();
                res.values.push_back(v);
                if (want_ia && !opts.output_all_indices) {
                    res.ia_1based.push_back(as<f64>(vals[i].orig + 1u));
                }
            }
            if (want_ia && opts.output_all_indices) {
                cluster_members.push_back(vals[i].orig);
            }
            if (want_ic) res.ic_1based[vals[i].orig] = as<f64>(res.values.size());
        }
        flush_cluster();
        res.out_count = res.values.size();
        return res;
    }

    Array<f64> ds(sa);
    ds.resize_uninit(cols);
    compute_col_datascale(x.data(), rows, nullptr, 0u, cols, opts, ds.as_mut_ref());

    Array<usize> order(sa);
    order.resize_uninit(rows);
    for (usize r = 0u; r < rows; ++r) order[r] = r;
    const f64* xp = x.data();
    keel::stable_sort(order.begin(), order.end(), [xp, rows, cols](usize a, usize b) noexcept {
        const bool an = row_has_nan(xp, rows, cols, a);
        const bool bn = row_has_nan(xp, rows, cols, b);
        if (an != bn) return bn;
        if (an) return a < b;
        const i32 cmp = cmp_rows_lex(xp, rows, cols, a, b);
        return (cmp != 0) ? (cmp < 0) : (a < b);
    });

    Array<u8> assigned(sa);
    assigned.resize(rows);
    Array<usize> rep_rows(sa);
    rep_rows.reserve(rows);
    if (want_ia && !opts.output_all_indices) res.ia_1based.reserve(rows);
    if (want_ia && opts.output_all_indices) res.all_offsets.push_back(usize{0});
    if (want_ic) res.ic_1based.resize_uninit(rows);

    Array<usize> members(sa);
    for (usize p = 0u; p < rows; ++p) {
        if (assigned[p] != 0u) continue;
        const usize rep = order[p];
        assigned[p] = 1u;
        rep_rows.push_back(rep);
        const usize cid = rep_rows.size();
        if (want_ic) res.ic_1based[rep] = as<f64>(cid);
        if (want_ia && !opts.output_all_indices) res.ia_1based.push_back(as<f64>(rep + 1u));
        members.clear();
        members.push_back(rep);

        if (!row_has_nan(xp, rows, cols, rep)) {
            for (usize q = p + 1u; q < rows; ++q) {
                if (assigned[q] != 0u) continue;
                const usize cand = order[q];
                if (row_has_nan(xp, rows, cols, cand)) break;
                if (cols > 0u && !tol_scalar_match(xp[rep], xp[cand], tol, ds[0]) && is_finite(xp[rep]) && is_finite(xp[cand]) && xp[cand] > xp[rep]) {
                    break;
                }
                if (rows_tol_match(xp, rows, rep, xp, rows, cand, cols, tol, ds.as_ref())) {
                    assigned[q] = 1u;
                    if (want_ic) res.ic_1based[cand] = as<f64>(cid);
                    members.push_back(cand);
                }
            }
        }
        if (want_ia && opts.output_all_indices) {
            keel::sort(members.begin(), members.end());
            for (usize idx : members) res.all_ia_1based.push_back(as<f64>(idx + 1u));
            res.all_offsets.push_back(res.all_ia_1based.size());
        }
    }

    res.out_count = rep_rows.size();
    res.values = gather_rows(xp, rows, cols, rep_rows.as_ref(), alloc);
    return res;
}

} // namespace stem::stats
