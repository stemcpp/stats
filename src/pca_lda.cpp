#include "stem/stats.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/linalg.h"
#include "keel/math.h"

using namespace keel;

namespace stem::stats {

namespace {

constexpr f64 kLog2Pi = 1.8378770664093454835606594728112352;

inline bool mul_overflows(usize a, usize b) noexcept {
    return a != 0u && b > Limits<usize>::kMax / a;
}

bool cholesky_col(const f64* M, f64* L, usize d) noexcept {
    for (usize i = 0; i < d * d; ++i) L[i] = 0.0;
    for (usize j = 0; j < d; ++j) {
        f64 s = M[j + j * d];
        for (usize k = 0; k < j; ++k) s -= L[j + k * d] * L[j + k * d];
        if (!(s > 0.0) || !is_finite(s)) return false;
        const f64 ljj = keel::sqrt(s);
        L[j + j * d] = ljj;
        for (usize i = j + 1; i < d; ++i) {
            f64 t = M[i + j * d];
            for (usize k = 0; k < j; ++k) t -= L[i + k * d] * L[j + k * d];
            L[i + j * d] = t / ljj;
        }
    }
    return true;
}

void fwd_solve_col(const f64* L, f64* z, const f64* b, usize d) noexcept {
    for (usize i = 0; i < d; ++i) {
        f64 s = b[i];
        for (usize k = 0; k < i; ++k) s -= L[i + k * d] * z[k];
        z[i] = s / L[i + i * d];
    }
}

f64 frob_norm(ArrayRef<f64> m) noexcept {
    f64 s = 0.0;
    for (usize i = 0; i < m.size(); ++i) s += m[i] * m[i];
    return keel::sqrt(s);
}

Error proj_psd(ArrayRef<f64> M, usize n, MutArrayRef<f64> X, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> m_sym(n * n, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            m_sym[i + j * n] = 0.5 * (M[i + j * n] + M[j + i * n]);
        }
    }
    Array<f64> V(n * n, 0.0, sa);
    Array<f64> D(n, 0.0, sa);
    KEEL_TRY(linalg::eig_sym(MatRef<f64>(m_sym.as_ref(), n, n),
                             MutMatRef<f64>(V.as_mut_ref(), n, n), D.as_mut_ref(), sa));

    Array<f64> vs(n * n, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        const f64 sd = keel::sqrt(max(D[j], 0.0));
        for (usize i = 0; i < n; ++i) vs[i + j * n] = V[i + j * n] * sd;
    }
    for (usize i = 0; i < n; ++i) {
        for (usize j = 0; j < n; ++j) {
            f64 s = 0.0;
            for (usize k = 0; k < n; ++k) s += vs[i + k * n] * vs[j + k * n];
            X[i + j * n] = s;
        }
    }
    return Error::ok();
}

} // namespace

Error pcacov(MatRef<f64> c, MutMatRef<f64> out_coeff, MutArrayRef<f64> out_latent,
             MutArrayRef<f64> out_explained, Allocator* alloc) {
    const usize d = c.rows();
    if (d == 0 || c.cols() != d || out_coeff.rows() != d || out_coeff.cols() != d ||
        out_latent.size() != d) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_explained.empty() && out_explained.size() != d) {
        return Error{ErrorCode::InvalidArgument};
    }
    const ArrayRef<f64> c_flat = c.flat();
    for (usize i = 0; i < c_flat.size(); ++i) {
        if (!is_finite(c_flat[i])) return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> sym(d * d, 0.0, sa);
    for (usize j = 0; j < d; ++j) {
        for (usize i = 0; i < d; ++i) {
            sym[i + j * d] = 0.5 * (c(i, j) + c(j, i));
        }
    }
    Array<f64> V(d * d, 0.0, sa);
    Array<f64> evals(d, 0.0, sa);
    KEEL_TRY(linalg::eig_sym(MatRef<f64>(sym.as_ref(), d, d), MutMatRef<f64>(V.as_mut_ref(), d, d),
                             evals.as_mut_ref(), sa));

    Array<usize> order(d, usize{0}, sa);
    for (usize i = 0; i < d; ++i) order[i] = i;
    keel::sort(order, [&](usize a, usize b) noexcept { return evals[a] > evals[b]; });

    f64 total = 0.0;
    for (usize col = 0; col < d; ++col) {
        const usize src = order[col];
        out_latent[col] = evals[src];
        total += evals[src];
        // Enforce deterministic sign convention: largest-magnitude entry in each column is positive.
        f64 max_abs = -1.0;
        f64 sign = 1.0;
        for (usize r = 0; r < d; ++r) {
            const f64 v = V[r + src * d];
            const f64 av = keel::abs(v);
            if (av > max_abs) {
                max_abs = av;
                sign = (v < 0.0) ? -1.0 : 1.0;
            }
        }
        for (usize r = 0; r < d; ++r) {
            out_coeff(r, col) = sign * V[r + src * d];
        }
    }
    if (!out_explained.empty()) {
        if (total > 0.0) {
            for (usize i = 0; i < d; ++i) out_explained[i] = 100.0 * out_latent[i] / total;
        } else {
            for (usize i = 0; i < d; ++i) out_explained[i] = 0.0;
        }
    }
    return Error::ok();
}

Error pca_ex(MatRef<f64> x, const PcaOptions& opts, MutMatRef<f64> out_coeff, MutMatRef<f64> out_score,
             MutArrayRef<f64> out_latent, MutArrayRef<f64> out_tsq, MutArrayRef<f64> out_explained,
             MutArrayRef<f64> out_mu, Allocator* alloc) {
    const usize n = x.rows();
    const usize d = x.cols();
    const usize k_out = (opts.num_components > 0u && opts.num_components < d) ? opts.num_components : d;
    if (n < 2 || d == 0 || mul_overflows(d, d) || out_coeff.rows() != d ||
        out_coeff.cols() != k_out || out_latent.size() != d) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_score.empty() && (out_score.rows() != n || out_score.cols() != k_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!out_tsq.empty() && out_tsq.size() != n) return Error{ErrorCode::InvalidArgument};
    if (!out_explained.empty() && out_explained.size() != d) return Error{ErrorCode::InvalidArgument};
    if (!out_mu.empty() && out_mu.size() != d) return Error{ErrorCode::InvalidArgument};
    if (!opts.var_weights.empty()) {
        if (opts.var_weights.size() != d) return Error{ErrorCode::InvalidArgument};
        for (usize j = 0; j < d; ++j) {
            if (!is_finite(opts.var_weights[j]) || !(opts.var_weights[j] > 0.0)) {
                return Error{ErrorCode::InvalidArgument};
            }
        }
    }
    const ArrayRef<f64> x_flat = x.flat();
    for (usize i = 0; i < x_flat.size(); ++i) {
        if (!is_finite(x_flat[i])) return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> mu(d, 0.0, sa);
    if (opts.centered) {
        for (usize c = 0; c < d; ++c) {
            f64 s = 0.0;
            for (usize r = 0; r < n; ++r) s += x(r, c);
            mu[c] = s / as<f64>(n);
        }
    }
    if (!out_mu.empty()) {
        for (usize c = 0; c < d; ++c) out_mu[c] = mu[c];
    }

    Array<f64> sw(d, 1.0, sa);
    if (!opts.var_weights.empty()) {
        for (usize c = 0; c < d; ++c) sw[c] = keel::sqrt(opts.var_weights[c]);
    }

    Array<f64> xw(n * d, 0.0, sa);
    for (usize c = 0; c < d; ++c) {
        for (usize r = 0; r < n; ++r) xw[r + c * n] = (x(r, c) - mu[c]) * sw[c];
    }

    Array<f64> cov(d * d, 0.0, sa);
    const f64 denom = as<f64>(opts.centered ? (n - 1u) : n);
    const f64 inv_n = 1.0 / denom;
    for (usize b = 0; b < d; ++b) {
        for (usize a = b; a < d; ++a) {
            f64 s = 0.0;
            for (usize r = 0; r < n; ++r) s += xw[r + a * n] * xw[r + b * n];
            const f64 v = s * inv_n;
            cov[a + b * d] = v;
            cov[b + a * d] = v;
        }
    }

    Array<f64> coeff_full(d * d, 0.0, sa);
    const Error err = pcacov(MatRef<f64>(cov.as_ref(), d, d),
                             MutMatRef<f64>(coeff_full.as_mut_ref(), d, d), out_latent,
                             out_explained, sa);
    if (err.is_err()) return err;

    // Sample covariance is PSD; clamp tiny numerical negative eigenvalues to 0.
    f64 total = 0.0;
    for (usize k = 0; k < d; ++k) {
        if (out_latent[k] < 0.0) out_latent[k] = 0.0;
        total += out_latent[k];
    }
    if (!out_explained.empty()) {
        if (total > 0.0) {
            for (usize k = 0; k < d; ++k) out_explained[k] = 100.0 * out_latent[k] / total;
        } else {
            for (usize k = 0; k < d; ++k) out_explained[k] = 0.0;
        }
    }

    Array<f64> col_sign(d, 1.0, sa);
    for (usize k = 0; k < d; ++k) {
        f64 max_abs = -1.0;
        f64 sgn = 1.0;
        for (usize r = 0; r < d; ++r) {
            const f64 v = coeff_full[r + k * d] / sw[r];
            coeff_full[r + k * d] = v;
            const f64 av = keel::abs(v);
            if (av > max_abs) {
                max_abs = av;
                sgn = (v < 0.0) ? -1.0 : 1.0;
            }
        }
        col_sign[k] = sgn;
        if (sgn < 0.0) {
            for (usize r = 0; r < d; ++r) coeff_full[r + k * d] = -coeff_full[r + k * d];
        }
    }
    for (usize k = 0; k < k_out; ++k) {
        for (usize r = 0; r < d; ++r) out_coeff(r, k) = coeff_full[r + k * d];
    }

    const bool need_score = !out_score.empty() || !out_tsq.empty();
    if (need_score) {
        Array<f64> score_all(n * d, 0.0, sa);
        for (usize k = 0; k < d; ++k) {
            const f64 sgn = col_sign[k];
            for (usize r = 0; r < n; ++r) {
                f64 s = 0.0;
                for (usize j = 0; j < d; ++j) s += xw[r + j * n] * coeff_full[j + k * d] * sw[j];
                // Wait: score = Xw * V where V_jk = sw[j] * (sgn * coeff_full[j,k])? No!
                // coeff_full already had sgn applied, so coeff_full[j,k]*sw[j] IS already the signed V[j,k]!
                keel::unused(sgn);
                score_all[r + k * n] = s;
            }
        }
        if (!out_score.empty()) {
            for (usize k = 0; k < k_out; ++k) {
                for (usize r = 0; r < n; ++r) out_score(r, k) = score_all[r + k * n];
            }
        }
        if (!out_tsq.empty()) {
            const f64 lat_tol =
                max(1e-15, out_latent[0] * as<f64>(max(n, d)) * Limits<f64>::kEpsilon);
            for (usize r = 0; r < n; ++r) {
                f64 s = 0.0;
                for (usize k = 0; k < d; ++k) {
                    if (out_latent[k] > lat_tol) {
                        const f64 sc = score_all[r + k * n];
                        s += (sc * sc) / out_latent[k];
                    }
                }
                out_tsq[r] = s;
            }
        }
    }
    return Error::ok();
}

Error pca(MatRef<f64> x, MutMatRef<f64> out_coeff, MutMatRef<f64> out_score,
          MutArrayRef<f64> out_latent, MutArrayRef<f64> out_tsq, MutArrayRef<f64> out_explained,
          MutArrayRef<f64> out_mu, Allocator* alloc) {
    return pca_ex(x, PcaOptions{}, out_coeff, out_score, out_latent, out_tsq, out_explained,
                  out_mu, alloc);
}

Error pcares(MatRef<f64> x, usize ndim, MutMatRef<f64> out_res, MutMatRef<f64> out_recon,
             Allocator* alloc) {
    const usize n = x.rows();
    const usize d = x.cols();
    if (n < 2 || d == 0 || ndim > d || out_res.rows() != n || out_res.cols() != d ||
        out_recon.rows() != n || out_recon.cols() != d) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> coeff(d * d, 0.0, sa);
    Array<f64> score(n * d, 0.0, sa);
    Array<f64> latent(d, 0.0, sa);
    Array<f64> mu(d, 0.0, sa);
    const Error err = pca(x, MutMatRef<f64>(coeff.as_mut_ref(), d, d),
                          MutMatRef<f64>(score.as_mut_ref(), n, d), latent.as_mut_ref(), {}, {},
                          mu.as_mut_ref(), sa);
    if (err.is_err()) return err;

    for (usize j = 0; j < d; ++j) {
        for (usize i = 0; i < n; ++i) {
            f64 r = mu[j];
            for (usize k = 0; k < ndim; ++k) {
                r += score[i + k * n] * coeff[j + k * d];
            }
            out_recon(i, j) = r;
            out_res(i, j) = x(i, j) - r;
        }
    }
    return Error::ok();
}

Result<LdaResult> lda_classify(MatRef<f64> training, ArrayRef<f64> group_labels,
                               MatRef<f64> sample, DiscrimType type, Allocator* alloc,
                               ArrayRef<f64> prior) {
    const usize n_tr = training.rows();
    const usize d = training.cols();
    const usize n_samp = sample.empty() ? 0u : sample.rows();
    if (n_tr == 0 || d == 0 || mul_overflows(d, d) || (!sample.empty() && sample.cols() != d) ||
        group_labels.size() != n_tr) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n_tr; ++i) {
        if (!is_finite(group_labels[i])) return Error{ErrorCode::InvalidArgument};
    }
    const ArrayRef<f64> tr_flat = training.flat();
    for (usize i = 0; i < tr_flat.size(); ++i) {
        if (!is_finite(tr_flat[i])) return Error{ErrorCode::InvalidArgument};
    }

    const bool is_mahal = (type == DiscrimType::Mahalanobis);
    const bool quadratic =
        (type == DiscrimType::Quadratic || type == DiscrimType::DiagQuadratic || is_mahal);
    const bool diagonal =
        (type == DiscrimType::DiagLinear || type == DiscrimType::DiagQuadratic);

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> uniq(n_tr, 0.0, sa);
    for (usize i = 0; i < n_tr; ++i) uniq[i] = group_labels[i];
    keel::sort(uniq);
    usize K = 0;
    for (usize i = 0; i < n_tr; ++i) {
        if (K == 0 || uniq[i] != uniq[K - 1]) uniq[K++] = uniq[i];
    }
    uniq.resize(K);
    if (!prior.empty()) {
        if (prior.size() != K) return Error{ErrorCode::InvalidArgument};
        for (usize k = 0; k < K; ++k) {
            if (!is_finite(prior[k]) || !(prior[k] > 0.0)) return Error{ErrorCode::InvalidArgument};
        }
    }

    auto find_class = [&](f64 lbl) noexcept -> usize {
        for (usize k = 0; k < K; ++k) {
            if (uniq[k] == lbl) return k;
        }
        return 0;
    };

    Array<usize> n_k(K, usize{0}, sa);
    Array<f64> mu(K * d, 0.0, sa);
    for (usize i = 0; i < n_tr; ++i) {
        const usize k = find_class(group_labels[i]);
        ++n_k[k];
        for (usize j = 0; j < d; ++j) mu[j + k * d] += training(i, j);
    }
    for (usize k = 0; k < K; ++k) {
        for (usize j = 0; j < d; ++j) mu[j + k * d] /= as<f64>(n_k[k]);
    }

    const usize blocks = quadratic ? K : 1;
    Array<f64> sigma(blocks * d * d, 0.0, sa);
    auto sig_block = [&](usize k) noexcept -> f64* {
        return sigma.data() + (quadratic ? k * d * d : 0);
    };

    Array<f64> diff(d, 0.0, sa);
    for (usize i = 0; i < n_tr; ++i) {
        const usize k = find_class(group_labels[i]);
        for (usize j = 0; j < d; ++j) {
            diff[j] = training(i, j) - mu[j + k * d];
        }
        f64* S = sig_block(k);
        for (usize a = 0; a < d; ++a) {
            for (usize b = 0; b < d; ++b) S[a + b * d] += diff[a] * diff[b];
        }
    }
    if (quadratic) {
        for (usize k = 0; k < K; ++k) {
            f64* S = sig_block(k);
            const f64 denom = (n_k[k] > 1) ? as<f64>(n_k[k] - 1) : 1.0;
            for (usize i = 0; i < d * d; ++i) S[i] /= denom;
        }
    } else {
        const f64 denom = (n_tr > K) ? as<f64>(n_tr - K) : 1.0;
        for (usize i = 0; i < d * d; ++i) sigma[i] /= denom;
    }

    if (diagonal) {
        for (usize k = 0; k < blocks; ++k) {
            f64* S = sig_block(k);
            for (usize a = 0; a < d; ++a) {
                for (usize b = 0; b < d; ++b) {
                    if (a != b) S[a + b * d] = 0.0;
                }
            }
        }
    }

    Array<f64> l_blocks(blocks * d * d, 0.0, sa);
    Array<f64> sum_log_diag(blocks, 0.0, sa);
    for (usize k = 0; k < blocks; ++k) {
        f64* L = l_blocks.data() + k * d * d;
        if (!cholesky_col(sig_block(k), L, d)) return Error{ErrorCode::Singular};
        f64 s = 0.0;
        for (usize i = 0; i < d; ++i) s += keel::log(L[i + i * d]);
        sum_log_diag[k] = s;
    }

    Array<f64> log_prior(K, 0.0, sa);
    if (!prior.empty()) {
        f64 psum = 0.0;
        for (usize k = 0; k < K; ++k) psum += prior[k];
        for (usize k = 0; k < K; ++k) log_prior[k] = keel::log(prior[k] / psum);
    } else {
        for (usize k = 0; k < K; ++k) log_prior[k] = keel::log(as<f64>(n_k[k]) / as<f64>(n_tr));
    }

    LdaResult out(alloc);
    out.num_classes = K;
    out.pred.resize(n_samp);
    out.posterior.resize(n_samp * K);
    out.logp.resize(n_samp);
    out.class_labels.assign(uniq.as_ref());
    out.class_means.assign(mu.as_ref());
    out.class_log_prior.assign(log_prior.as_ref());
    out.cov_inv.resize(blocks * d * d, 0.0);
    out.log_det_cov.resize(blocks, 0.0);
    {
        Array<f64> linv(d * d, 0.0, sa);
        Array<f64> rhs(d, 0.0, sa);
        Array<f64> colv(d, 0.0, sa);
        for (usize bk = 0; bk < blocks; ++bk) {
            out.log_det_cov[bk] = is_mahal ? 0.0 : (2.0 * sum_log_diag[bk]);
            const f64* L = l_blocks.data() + bk * d * d;
            for (usize c = 0; c < d; ++c) {
                fill(rhs.begin(), rhs.end(), 0.0);
                rhs[c] = 1.0;
                fwd_solve_col(L, colv.data(), rhs.data(), d);
                for (usize r = 0; r < d; ++r) linv[r + c * d] = colv[r];
            }
            f64* invb = out.cov_inv.data() + bk * d * d;
            for (usize b = 0; b < d; ++b) {
                for (usize a = 0; a < d; ++a) {
                    f64 s = 0.0;
                    for (usize m = 0; m < d; ++m) s += linv[m + a * d] * linv[m + b * d];
                    invb[a + b * d] = s;
                }
            }
        }
    }

    Array<f64> lp(K, 0.0, sa);
    Array<f64> z(d, 0.0, sa);
    Array<f64> x(d, 0.0, sa);
    for (usize r = 0; r < n_samp; ++r) {
        for (usize j = 0; j < d; ++j) x[j] = sample(r, j);
        f64 max_lp = -Limits<f64>::infinity();
        usize k_best = 0;
        for (usize k = 0; k < K; ++k) {
            const f64* L = l_blocks.data() + (quadratic ? k * d * d : 0);
            const f64 sld = is_mahal ? 0.0 : (quadratic ? sum_log_diag[k] : sum_log_diag[0]);
            for (usize j = 0; j < d; ++j) diff[j] = x[j] - mu[j + k * d];
            fwd_solve_col(L, z.data(), diff.data(), d);
            f64 q = 0.0;
            for (usize j = 0; j < d; ++j) q += z[j] * z[j];
            const f64 log_fk = -0.5 * as<f64>(d) * kLog2Pi - sld - 0.5 * q;
            lp[k] = log_fk + (is_mahal ? 0.0 : log_prior[k]);
            if (lp[k] > max_lp) {
                max_lp = lp[k];
                k_best = k;
            }
        }
        out.pred[r] = uniq[k_best];
        f64 sum_exp = 0.0;
        for (usize k = 0; k < K; ++k) sum_exp += keel::exp(lp[k] - max_lp);
        const f64 log_sum = max_lp + keel::log(sum_exp);
        for (usize k = 0; k < K; ++k) out.posterior[r + k * n_samp] = keel::exp(lp[k] - log_sum);
        out.logp[r] = log_sum;
    }

    f64 mis = 0.0;
    for (usize i = 0; i < n_tr; ++i) {
        for (usize j = 0; j < d; ++j) x[j] = training(i, j);
        f64 max_lp = -Limits<f64>::infinity();
        usize k_best = 0;
        for (usize k = 0; k < K; ++k) {
            const f64* L = l_blocks.data() + (quadratic ? k * d * d : 0);
            const f64 sld = is_mahal ? 0.0 : (quadratic ? sum_log_diag[k] : sum_log_diag[0]);
            for (usize j = 0; j < d; ++j) diff[j] = x[j] - mu[j + k * d];
            fwd_solve_col(L, z.data(), diff.data(), d);
            f64 q = 0.0;
            for (usize j = 0; j < d; ++j) q += z[j] * z[j];
            const f64 log_fk = -0.5 * as<f64>(d) * kLog2Pi - sld - 0.5 * q;
            const f64 l_val = log_fk + (is_mahal ? 0.0 : log_prior[k]);
            if (l_val > max_lp) {
                max_lp = l_val;
                k_best = k;
            }
        }
        if (uniq[k_best] != group_labels[i]) mis += 1.0;
    }
    out.train_error = mis / as<f64>(n_tr);
    return out;
}

Error nearcorr(MatRef<f64> a, MatRef<f64> w_scale, f64 tol, i64 max_iter, MutMatRef<f64> out,
               Allocator* alloc) {
    const usize n = a.rows();
    if (n == 0 || a.cols() != n || out.rows() != n || out.cols() != n || !(tol > 0.0) ||
        max_iter < 0) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize nn = n * n;
    const ArrayRef<f64> a_flat = a.flat();
    for (usize k = 0; k < nn; ++k) {
        if (!is_finite(a_flat[k])) return Error{ErrorCode::InvalidArgument};
    }
    const bool has_weights = !w_scale.empty();
    const ArrayRef<f64> w_flat = w_scale.flat();
    if (has_weights) {
        if (w_scale.rows() != n || w_scale.cols() != n) return Error{ErrorCode::InvalidArgument};
        for (usize k = 0; k < nn; ++k) {
            if (!(w_flat[k] > 0.0) || !is_finite(w_flat[k])) {
                return Error{ErrorCode::InvalidArgument};
            }
        }
    }
    if (n == 1) {
        out(0, 0) = 1.0;
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    Array<f64> y_old(nn, 0.0, sa);
    Array<f64> x_old(nn, 0.0, sa);
    Array<f64> dS(nn, 0.0, sa);
    Array<f64> Y(nn, 0.0, sa);
    Array<f64> R(nn, 0.0, sa);
    Array<f64> X(nn, 0.0, sa);
    Array<f64> rw(has_weights ? nn : 0, 0.0, sa);
    Array<f64> xw(has_weights ? nn : 0, 0.0, sa);
    Array<f64> d1(nn, 0.0, sa);
    Array<f64> d2(nn, 0.0, sa);
    Array<f64> d3(nn, 0.0, sa);

    for (usize k = 0; k < nn; ++k) {
        y_old[k] = a_flat[k];
        x_old[k] = a_flat[k];
        Y[k] = a_flat[k];
    }

    for (i64 it = 0; it <= max_iter; ++it) {
        for (usize k = 0; k < nn; ++k) R[k] = y_old[k] - dS[k];
        if (has_weights) {
            for (usize k = 0; k < nn; ++k) rw[k] = R[k] * w_flat[k];
            KEEL_TRY(proj_psd(rw.as_ref(), n, xw.as_mut_ref(), sa));
            for (usize k = 0; k < nn; ++k) X[k] = xw[k] / w_flat[k];
        } else {
            KEEL_TRY(proj_psd(R.as_ref(), n, X.as_mut_ref(), sa));
        }
        for (usize k = 0; k < nn; ++k) {
            dS[k] = X[k] - R[k];
            Y[k] = X[k];
        }
        for (usize i = 0; i < n; ++i) Y[i + i * n] = 1.0;

        const f64 norm_y = max(frob_norm(Y.as_ref()), 1e-300);
        const f64 norm_x = max(frob_norm(X.as_ref()), 1e-300);
        for (usize k = 0; k < nn; ++k) {
            d1[k] = Y[k] - y_old[k];
            d2[k] = X[k] - x_old[k];
            d3[k] = Y[k] - X[k];
        }
        const f64 cond1 = frob_norm(d1.as_ref()) / norm_y;
        const f64 cond2 = frob_norm(d2.as_ref()) / norm_x;
        const f64 cond3 = frob_norm(d3.as_ref()) / norm_y;
        for (usize k = 0; k < nn; ++k) x_old[k] = X[k];
        if (max(cond1, max(cond2, cond3)) <= tol) break;
        for (usize k = 0; k < nn; ++k) y_old[k] = Y[k];
    }

    Array<f64> dd(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) dd[i] = max(x_old[i + i * n], 0.0);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            if (i == j) {
                out(i, j) = 1.0;
            } else {
                const f64 denom = keel::sqrt(dd[i] * dd[j]);
                out(i, j) =
                    (denom > 0.0) ? clamp(0.5 * (x_old[i + j * n] + x_old[j + i * n]) / denom,
                                          -1.0, 1.0)
                                  : 0.0;
            }
        }
    }
    return Error::ok();
}

} // namespace stem::stats
