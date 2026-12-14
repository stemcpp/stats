#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/function_ref.h"
#include "keel/math.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/string.h"

namespace stem::stats {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::c32;
using keel::c64;
using keel::Error;
using keel::ErrorCode;
using keel::f32;
using keel::f64;
using keel::FunctionRef;
using keel::i32;
using keel::i64;
using keel::Limits;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::MutStridedVecRef;
using keel::Result;
using keel::StridedVecRef;
using keel::String;
using keel::StringRef;
using keel::u32;
using keel::u64;
using keel::u8;
using keel::usize;

struct Moments {
    f64 mean = 0.0;
    f64 var = 0.0;
};

struct DistCiBounds {
    f64 val = 0.0;
    f64 lo = 0.0;
    f64 up = 0.0;
};

[[nodiscard]] DistCiBounds norm_cdf_ci(f64 x, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept;
[[nodiscard]] DistCiBounds norm_inv_ci(f64 p, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept;
[[nodiscard]] DistCiBounds logn_cdf_ci(f64 x, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept;
[[nodiscard]] DistCiBounds logn_inv_ci(f64 p, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept;
[[nodiscard]] DistCiBounds exp_cdf_ci(f64 x, f64 mu, f64 v11, f64 alpha, bool upper) noexcept;
[[nodiscard]] DistCiBounds exp_inv_ci(f64 p, f64 mu, f64 v11, f64 alpha) noexcept;
[[nodiscard]] DistCiBounds gam_cdf_ci(f64 x, f64 a, f64 b, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept;
[[nodiscard]] DistCiBounds gam_inv_ci(f64 p, f64 a, f64 b, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept;
[[nodiscard]] DistCiBounds wbl_cdf_ci(f64 x, f64 a, f64 b, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept;
[[nodiscard]] DistCiBounds wbl_inv_ci(f64 p, f64 a, f64 b, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept;
[[nodiscard]] DistCiBounds ev_cdf_ci(f64 x, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha, bool upper) noexcept;
[[nodiscard]] DistCiBounds ev_inv_ci(f64 p, f64 mu, f64 sigma, f64 v11, f64 v12, f64 v22, f64 alpha) noexcept;

// ============================================================================
// Continuous Probability Distributions (PDF, CDF, ICDF, Moments)
// ============================================================================

// Normal N(mu, sigma^2), sigma > 0
[[nodiscard]] f64 norm_pdf(f64 x, f64 mu = 0.0, f64 sigma = 1.0) noexcept;
[[nodiscard]] f64 norm_cdf(f64 x, f64 mu = 0.0, f64 sigma = 1.0) noexcept;
[[nodiscard]] f64 norm_inv(f64 p, f64 mu = 0.0, f64 sigma = 1.0) noexcept;
[[nodiscard]] Moments norm_stat(f64 mu = 0.0, f64 sigma = 1.0) noexcept;

// Student's t(nu), nu > 0 (nu = +Inf reduces to standard normal)
[[nodiscard]] f64 t_pdf(f64 x, f64 nu) noexcept;
[[nodiscard]] f64 t_cdf(f64 x, f64 nu) noexcept;
[[nodiscard]] f64 t_inv(f64 p, f64 nu) noexcept;
[[nodiscard]] Moments t_stat(f64 nu) noexcept;

// Noncentral Student's t(nu, delta), nu > 0
[[nodiscard]] f64 nct_pdf(f64 x, f64 nu, f64 delta) noexcept;
[[nodiscard]] f64 nct_cdf(f64 x, f64 nu, f64 delta) noexcept;
[[nodiscard]] f64 nct_inv(f64 p, f64 nu, f64 delta) noexcept;
[[nodiscard]] Moments nct_stat(f64 nu, f64 delta) noexcept;

// Chi-squared(k), k >= 0 (k == 0 degenerate at 0)
[[nodiscard]] f64 chi2_pdf(f64 x, f64 k) noexcept;
[[nodiscard]] f64 chi2_cdf(f64 x, f64 k) noexcept;
[[nodiscard]] f64 chi2_inv(f64 p, f64 k) noexcept;
[[nodiscard]] Moments chi2_stat(f64 k) noexcept;

// Fisher F(v1, v2), v1 > 0, v2 > 0
[[nodiscard]] f64 f_pdf(f64 x, f64 v1, f64 v2) noexcept;
[[nodiscard]] f64 f_cdf(f64 x, f64 v1, f64 v2) noexcept;
[[nodiscard]] f64 f_inv(f64 p, f64 v1, f64 v2) noexcept;
[[nodiscard]] Moments f_stat(f64 v1, f64 v2) noexcept;

// Noncentral Fisher F(nu1, nu2, delta), nu1 > 0, nu2 > 0, delta >= 0
[[nodiscard]] f64 ncf_pdf(f64 x, f64 nu1, f64 nu2, f64 delta) noexcept;
[[nodiscard]] f64 ncf_cdf(f64 x, f64 nu1, f64 nu2, f64 delta) noexcept;
[[nodiscard]] f64 ncf_inv(f64 p, f64 nu1, f64 nu2, f64 delta) noexcept;
[[nodiscard]] Moments ncf_stat(f64 nu1, f64 nu2, f64 delta) noexcept;

// Gamma(shape = a, scale = b), a >= 0, b > 0
[[nodiscard]] f64 gam_pdf(f64 x, f64 a, f64 b = 1.0) noexcept;
[[nodiscard]] f64 gam_cdf(f64 x, f64 a, f64 b = 1.0) noexcept;
[[nodiscard]] f64 gam_inv(f64 p, f64 a, f64 b = 1.0) noexcept;
[[nodiscard]] Moments gam_stat(f64 a, f64 b = 1.0) noexcept;

// Beta(a, b), a > 0, b > 0
[[nodiscard]] f64 beta_pdf(f64 x, f64 a, f64 b) noexcept;
[[nodiscard]] f64 beta_cdf(f64 x, f64 a, f64 b) noexcept;
[[nodiscard]] f64 beta_inv(f64 p, f64 a, f64 b) noexcept;
[[nodiscard]] Moments beta_stat(f64 a, f64 b) noexcept;

// Exponential(mean = mu), mu > 0
[[nodiscard]] f64 exp_pdf(f64 x, f64 mu = 1.0) noexcept;
[[nodiscard]] f64 exp_cdf(f64 x, f64 mu = 1.0) noexcept;
[[nodiscard]] f64 exp_inv(f64 p, f64 mu = 1.0) noexcept;
[[nodiscard]] Moments exp_stat(f64 mu = 1.0) noexcept;

// Weibull(scale = a, shape = b), a > 0, b > 0
[[nodiscard]] f64 wbl_pdf(f64 x, f64 a = 1.0, f64 b = 1.0) noexcept;
[[nodiscard]] f64 wbl_cdf(f64 x, f64 a = 1.0, f64 b = 1.0) noexcept;
[[nodiscard]] f64 wbl_inv(f64 p, f64 a = 1.0, f64 b = 1.0) noexcept;
[[nodiscard]] Moments wbl_stat(f64 a = 1.0, f64 b = 1.0) noexcept;

// Lognormal(mu, sigma), sigma > 0
[[nodiscard]] f64 logn_pdf(f64 x, f64 mu = 0.0, f64 sigma = 1.0) noexcept;
[[nodiscard]] f64 logn_cdf(f64 x, f64 mu = 0.0, f64 sigma = 1.0) noexcept;
[[nodiscard]] f64 logn_inv(f64 p, f64 mu = 0.0, f64 sigma = 1.0) noexcept;
[[nodiscard]] Moments logn_stat(f64 mu = 0.0, f64 sigma = 1.0) noexcept;

// Continuous Uniform on [a, b], a < b
[[nodiscard]] f64 unif_pdf(f64 x, f64 a = 0.0, f64 b = 1.0) noexcept;
[[nodiscard]] f64 unif_cdf(f64 x, f64 a = 0.0, f64 b = 1.0) noexcept;
[[nodiscard]] f64 unif_inv(f64 p, f64 a = 0.0, f64 b = 1.0) noexcept;
[[nodiscard]] Moments unif_stat(f64 a = 0.0, f64 b = 1.0) noexcept;

// Rayleigh(scale = b), b > 0
[[nodiscard]] f64 rayl_pdf(f64 x, f64 b = 1.0) noexcept;
[[nodiscard]] f64 rayl_cdf(f64 x, f64 b = 1.0) noexcept;
[[nodiscard]] f64 rayl_inv(f64 p, f64 b = 1.0) noexcept;
[[nodiscard]] Moments rayl_stat(f64 b = 1.0) noexcept;

// Generalized Extreme Value GEV(shape = k, scale = sigma, loc = mu), sigma > 0
[[nodiscard]] f64 gev_pdf(f64 x, f64 k, f64 sigma = 1.0, f64 mu = 0.0) noexcept;
[[nodiscard]] f64 gev_cdf(f64 x, f64 k, f64 sigma = 1.0, f64 mu = 0.0) noexcept;
[[nodiscard]] f64 gev_inv(f64 p, f64 k, f64 sigma = 1.0, f64 mu = 0.0) noexcept;
[[nodiscard]] Moments gev_stat(f64 k, f64 sigma = 1.0, f64 mu = 0.0) noexcept;

// Generalized Pareto GP(shape = k, scale = sigma, threshold = theta), sigma > 0
[[nodiscard]] f64 gp_pdf(f64 x, f64 k, f64 sigma = 1.0, f64 theta = 0.0) noexcept;
[[nodiscard]] f64 gp_cdf(f64 x, f64 k, f64 sigma = 1.0, f64 theta = 0.0) noexcept;
[[nodiscard]] f64 gp_inv(f64 p, f64 k, f64 sigma = 1.0, f64 theta = 0.0) noexcept;
[[nodiscard]] Moments gp_stat(f64 k, f64 sigma = 1.0, f64 theta = 0.0) noexcept;

// Type-I Extreme Value (Gumbel minimum) EV(loc = mu, scale = sigma), sigma > 0
[[nodiscard]] f64 ev_pdf(f64 x, f64 mu = 0.0, f64 sigma = 1.0) noexcept;
[[nodiscard]] f64 ev_cdf(f64 x, f64 mu = 0.0, f64 sigma = 1.0) noexcept;
[[nodiscard]] f64 ev_inv(f64 p, f64 mu = 0.0, f64 sigma = 1.0) noexcept;
[[nodiscard]] Moments ev_stat(f64 mu = 0.0, f64 sigma = 1.0) noexcept;

// Rician(noncentrality = s >= 0, scale = sigma > 0)
[[nodiscard]] f64 rice_pdf(f64 x, f64 s, f64 sigma) noexcept;
[[nodiscard]] f64 rice_cdf(f64 x, f64 s, f64 sigma) noexcept;
[[nodiscard]] f64 rice_inv(f64 p, f64 s, f64 sigma) noexcept;
[[nodiscard]] Moments rice_stat(f64 s, f64 sigma) noexcept;

// Noncentral Chi-squared(df = k > 0, noncentrality = lambda >= 0)
[[nodiscard]] f64 ncx2_pdf(f64 x, f64 k, f64 lambda) noexcept;
[[nodiscard]] f64 ncx2_cdf(f64 x, f64 k, f64 lambda) noexcept;
[[nodiscard]] f64 ncx2_inv(f64 p, f64 k, f64 lambda) noexcept;
[[nodiscard]] Moments ncx2_stat(f64 k, f64 lambda) noexcept;

// Nakagami(shape = mu > 0, scale = omega > 0)
[[nodiscard]] f64 naka_pdf(f64 x, f64 mu, f64 omega) noexcept;
[[nodiscard]] f64 naka_cdf(f64 x, f64 mu, f64 omega) noexcept;
[[nodiscard]] f64 naka_inv(f64 p, f64 mu, f64 omega) noexcept;
[[nodiscard]] Moments naka_stat(f64 mu, f64 omega) noexcept;

// ============================================================================
// Discrete Probability Distributions (PMF, CDF, ICDF, Moments)
// ============================================================================

// Poisson(lambda), lambda >= 0
[[nodiscard]] f64 poiss_pdf(f64 k, f64 lambda) noexcept;
[[nodiscard]] f64 poiss_cdf(f64 k, f64 lambda) noexcept;
[[nodiscard]] f64 poiss_inv(f64 p, f64 lambda) noexcept;
[[nodiscard]] Moments poiss_stat(f64 lambda) noexcept;

// Binomial(n, p), n >= 0 integer, 0 <= p <= 1
[[nodiscard]] f64 bino_pdf(f64 k, f64 n, f64 p) noexcept;
[[nodiscard]] f64 bino_cdf(f64 k, f64 n, f64 p) noexcept;
[[nodiscard]] f64 bino_inv(f64 q, f64 n, f64 p) noexcept;
[[nodiscard]] Moments bino_stat(f64 n, f64 p) noexcept;

// Geometric(p) — number of failures before first success, 0 < p <= 1
[[nodiscard]] f64 geo_pdf(f64 k, f64 p) noexcept;
[[nodiscard]] f64 geo_cdf(f64 k, f64 p) noexcept;
[[nodiscard]] f64 geo_inv(f64 q, f64 p) noexcept;
[[nodiscard]] Moments geo_stat(f64 p) noexcept;

// Discrete Uniform on {1, ..., n}, integer n >= 1
[[nodiscard]] f64 unid_pdf(f64 k, f64 n) noexcept;
[[nodiscard]] f64 unid_cdf(f64 k, f64 n) noexcept;
[[nodiscard]] f64 unid_inv(f64 p, f64 n) noexcept;
[[nodiscard]] Moments unid_stat(f64 n) noexcept;

// Negative Binomial(r > 0, 0 < p <= 1) — failures before r successes
[[nodiscard]] f64 nbin_pdf(f64 k, f64 r, f64 p) noexcept;
[[nodiscard]] f64 nbin_cdf(f64 k, f64 r, f64 p) noexcept;
[[nodiscard]] f64 nbin_inv(f64 q, f64 r, f64 p) noexcept;
[[nodiscard]] Moments nbin_stat(f64 r, f64 p) noexcept;

// Hypergeometric(population = m, successes = big_k, draws = n)
[[nodiscard]] f64 hyge_pdf(f64 k, f64 m, f64 big_k, f64 n) noexcept;
[[nodiscard]] f64 hyge_cdf(f64 k, f64 m, f64 big_k, f64 n) noexcept;
[[nodiscard]] f64 hyge_inv(f64 q, f64 m, f64 big_k, f64 n) noexcept;
[[nodiscard]] Moments hyge_stat(f64 m, f64 big_k, f64 n) noexcept;

// ============================================================================
// Descriptive Statistics & Quantiles
// ============================================================================

[[nodiscard]] f64 mean(ArrayRef<f64> x) noexcept;
[[nodiscard]] f64 var(ArrayRef<f64> x, bool population = false) noexcept;
[[nodiscard]] f64 stddev(ArrayRef<f64> x, bool population = false) noexcept;
[[nodiscard]] f64 skewness(ArrayRef<f64> x, bool bias_corrected = false) noexcept;
[[nodiscard]] f64 kurtosis(ArrayRef<f64> x, bool bias_corrected = false) noexcept;
[[nodiscard]] Result<f64> cov(ArrayRef<f64> x, ArrayRef<f64> y, bool population = false) noexcept;
[[nodiscard]] Result<f64> corrcoef(ArrayRef<f64> x, ArrayRef<f64> y) noexcept;

/// Quantile at probability `p` in [0, 1] using linear interpolation on (i + 0.5) / n.
[[nodiscard]] Result<f64> quantile(ArrayRef<f64> x, f64 p, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> median(ArrayRef<f64> x, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> iqr(ArrayRef<f64> x, Allocator* alloc = nullptr);

/// Standardize `x` into `out` as (x - mean) / std (`out.size() >= x.size()`).
[[nodiscard]] Error zscore(ArrayRef<f64> x, bool population, MutArrayRef<f64> out) noexcept;
[[nodiscard]] inline Error zscore(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    return zscore(x, false, out);
}

// ============================================================================
// Pairwise Distances & Mahalanobis (Column-Major MatRef)
// ============================================================================

enum class DistanceMetric : u8 {
    Euclidean = 0,
    SqEuclidean,
    Cityblock,
    Chebychev,
    Minkowski,
    Cosine,
    Correlation,
    Hamming,
    Jaccard,
    Mahalanobis,
    Seuclidean,
    Spearman,
};

/// Pairwise condensed distance vector of `rows x cols` column-major `x`.
/// `out` has length `rows * (rows - 1) / 2`.
/// For `Mahalanobis`, optional `extra_param` is flat `cols x cols` column-major covariance.
/// For `Seuclidean`, optional `extra_param` is length-`cols` scale vector.
[[nodiscard]] Error pdist(MatRef<f64> x, DistanceMetric metric, f64 minkowski_p,
                          ArrayRef<f64> extra_param, MutArrayRef<f64> out,
                          Allocator* alloc = nullptr);

[[nodiscard]] inline Error pdist(MatRef<f64> x, DistanceMetric metric, MutArrayRef<f64> out,
                                 Allocator* alloc = nullptr) {
    return pdist(x, metric, 2.0, {}, out, alloc);
}

/// Cross-distance matrix (`mx x my` column-major) between `x` (`mx x cols`) and `y` (`my x cols`).
[[nodiscard]] Error pdist2(MatRef<f64> x, MatRef<f64> y, DistanceMetric metric, f64 minkowski_p,
                           ArrayRef<f64> extra_param, MutMatRef<f64> out,
                           Allocator* alloc = nullptr);

[[nodiscard]] inline Error pdist2(MatRef<f64> x, MatRef<f64> y, DistanceMetric metric,
                                  MutMatRef<f64> out, Allocator* alloc = nullptr) {
    return pdist2(x, y, metric, 2.0, {}, out, alloc);
}

void nn_dist_self_f64(MatRef<f64> p, MutMatRef<f64> out) noexcept;
void nn_dist_self_c64(MatRef<c64> p, MutMatRef<c64> out) noexcept;
void nn_dist_cross_f64(MatRef<f64> w, MatRef<f64> p, MutMatRef<f64> out) noexcept;
void nn_dist_cross_c64(MatRef<c64> w, MatRef<c64> p, MutMatRef<c64> out) noexcept;

/// Condensed <-> square symmetric distance matrix (`n x n` column-major) conversions.
[[nodiscard]] Error squareform_to_matrix(ArrayRef<f64> condensed, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error squareform_to_condensed(MatRef<f64> mat, MutArrayRef<f64> out_condensed) noexcept;

/// Rank-safe QR-based squared Mahalanobis distance of each row of `y_query` (`my x cols`)
/// relative to reference sample `x_ref` (`mx x cols`, `mx >= 2`).
[[nodiscard]] Error mahal_qr(MatRef<f64> x_ref, MatRef<f64> y_query, MutArrayRef<f64> out_d2,
                             Allocator* alloc = nullptr);

// ============================================================================
// Hierarchical Clustering (Linkage, Cophenet, Inconsistent, Cluster) — 0-Based
// ============================================================================

enum class LinkageMethod : u8 {
    Single = 0,
    Complete,
    Average,
    Weighted,
    Centroid,
    Median,
    Ward,
};

/// Agglomerative linkage on condensed `pdist` vector of length `n * (n - 1) / 2`.
/// Writes `(n - 1) x 3` column-major tree `[id_a, id_b, dist]` with **0-based** node IDs `0 .. 2*n - 3`.
[[nodiscard]] Error linkage(ArrayRef<f64> pdist_condensed, usize n, LinkageMethod method,
                            MutMatRef<f64> out_z, Allocator* alloc = nullptr);

/// Inconsistency coefficients (`num_merges x 4` column-major: mean, std, count, coeff).
[[nodiscard]] Error inconsistent(MatRef<f64> z, i32 depth, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);

/// Flatten linkage tree into `max_clust` clusters (writes **0-based** labels `0 .. C - 1` of length `num_merges + 1`).
[[nodiscard]] Error cluster_maxclust(MatRef<f64> z, i32 max_clust, MutArrayRef<i32> out_labels,
                                     Allocator* alloc = nullptr);

/// Flatten linkage tree by distance (`by_distance == true`) or inconsistency cutoff (**0-based** labels `0 .. C - 1`).
[[nodiscard]] Error cluster_cutoff(MatRef<f64> z, f64 cutoff, bool by_distance, i32 depth,
                                   MutArrayRef<i32> out_labels, Allocator* alloc = nullptr);

/// Cophenetic correlation coefficient & optional condensed cophenetic distances (`out_dcoph` may be empty).
[[nodiscard]] Result<f64> cophenet(MatRef<f64> z, ArrayRef<f64> pdist_condensed,
                                   MutArrayRef<f64> out_dcoph = {}, Allocator* alloc = nullptr);

// ============================================================================
// Regularized Regression (LASSO / Elastic-Net & GLM-LASSO)
// ============================================================================

enum class GlmFamily : u8 {
    Normal = 0,
    Binomial,
    Poisson,
};

struct LassoOptions {
    f64 alpha = 1.0;
    bool standardize = true;
    f64 rel_tol = 1e-4;
    ArrayRef<f64> weights{};
};

/// Weighted coordinate-descent LASSO / elastic-net (`alpha in (0, 1]`).
/// `out_mse` and `out_df` may be empty if not requested.
[[nodiscard]] Error lasso_ex(MatRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> lambdas,
                             const LassoOptions& opts, MutMatRef<f64> out_b,
                             MutArrayRef<f64> out_intercept, MutArrayRef<f64> out_mse = {},
                             MutArrayRef<usize> out_df = {}, Allocator* alloc = nullptr);

/// Weighted IRLS + coordinate-descent regularized GLM (Normal / Binomial / Poisson).
[[nodiscard]] Error lassoglm_ex(MatRef<f64> x, ArrayRef<f64> y, GlmFamily family,
                                ArrayRef<f64> lambdas, const LassoOptions& opts,
                                MutMatRef<f64> out_b, MutArrayRef<f64> out_intercept,
                                MutArrayRef<f64> out_deviance = {},
                                MutArrayRef<usize> out_df = {}, Allocator* alloc = nullptr);

/// Cyclic coordinate-descent LASSO / elastic-net (`alpha in [0, 1]`).
/// `x` is `n x p` column-major; `out_b` is `p x lambdas.size()` column-major; `out_intercept` has length `lambdas.size()`.
[[nodiscard]] Error lasso(MatRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> lambdas, f64 alpha,
                          MutMatRef<f64> out_b, MutArrayRef<f64> out_intercept,
                          Allocator* alloc = nullptr);

/// IRLS + coordinate-descent regularized GLM (Normal / Binomial / Poisson).
[[nodiscard]] Error lassoglm(MatRef<f64> x, ArrayRef<f64> y, GlmFamily family,
                             ArrayRef<f64> lambdas, f64 alpha, MutMatRef<f64> out_b,
                             MutArrayRef<f64> out_intercept, Allocator* alloc = nullptr);

// ============================================================================
// Analysis of Variance & Nonparametric Rank Tests
// ============================================================================

struct Anova1Result {
    f64 p = 0.0;
    f64 f = 0.0;
    f64 df_between = 0.0;
    f64 df_within = 0.0;
    f64 ss_between = 0.0;
    f64 ss_within = 0.0;
};

struct Anova2Result {
    f64 p_cols = 0.0;
    f64 p_rows = 0.0;
    f64 f_cols = 0.0;
    f64 f_rows = 0.0;
    f64 df_cols = 0.0;
    f64 df_rows = 0.0;
    f64 df_err = 0.0;
    f64 ss_cols = 0.0;
    f64 ss_rows = 0.0;
    f64 ss_err = 0.0;
};

struct KruskalResult {
    f64 p = 0.0;
    f64 h = 0.0;
    f64 df = 0.0;
    f64 sum_r2_n = 0.0;
};

struct FriedmanResult {
    f64 p = 0.0;
    f64 q = 0.0;
    f64 df = 0.0;
    f64 ss_cols = 0.0;
    f64 ss_err = 0.0;
    f64 ss_tot = 0.0;
    f64 df_err = 0.0;
    f64 df_tot = 0.0;
    f64 sigma = 0.0;
    f64 n_blocks = 0.0;
};

/// One-way ANOVA on concatenated group values (`group_offsets` has length K + 1).
[[nodiscard]] Result<Anova1Result> anova1_grouped(ArrayRef<f64> values,
                                                  ArrayRef<usize> group_offsets) noexcept;

/// Two-way ANOVA without replication on `rows x cols` column-major matrix `y`.
[[nodiscard]] Result<Anova2Result> anova2(MatRef<f64> y, Allocator* alloc = nullptr);

/// Kruskal-Wallis nonparametric one-way rank test on concatenated group values.
[[nodiscard]] Result<KruskalResult> kruskal_wallis(ArrayRef<f64> values,
                                                   ArrayRef<usize> group_offsets,
                                                   Allocator* alloc = nullptr);

/// Friedman nonparametric two-way block rank test (`reps >= 1` replicates per cell).
[[nodiscard]] Result<FriedmanResult> friedman(MatRef<f64> x, i32 reps, Allocator* alloc = nullptr,
                                              Array<f64>* out_meanranks = nullptr);

// ============================================================================
// Linear, Weighted, Ridge & Generalized Linear Regression
// ============================================================================

struct RegressStats {
    f64 r2 = 0.0;
    f64 f = 0.0;
    f64 p_f = 0.0;
    f64 sigma2 = 0.0;
};

/// OLS regression `y ~ X * beta` (`x` is `n x p`, `y` has length `n`).
/// `out_beta` (`p`), `out_bint` (`p x 2`), `out_r` (`n`), `out_rint` (`n x 2`).
[[nodiscard]] Result<RegressStats> regress(MatRef<f64> x, ArrayRef<f64> y, f64 alpha,
                                           MutArrayRef<f64> out_beta, MutMatRef<f64> out_bint,
                                           MutArrayRef<f64> out_r, MutMatRef<f64> out_rint,
                                           Allocator* alloc = nullptr);

/// Ordinary least squares `A * x ~ b`; returns MSE and writes `out_x` (`p`), `out_stdx` (`p`), `out_s` (`p x p`).
[[nodiscard]] Result<f64> lscov(MatRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out_x,
                                MutArrayRef<f64> out_stdx, MutMatRef<f64> out_s,
                                Allocator* alloc = nullptr);

/// Diagonal-weighted least squares `A * x ~ b` (`weights` empty -> OLS, or length `n` non-negative weights); returns MSE.
[[nodiscard]] Result<f64> lscov(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> weights,
                                MutArrayRef<f64> out_x, MutArrayRef<f64> out_stdx,
                                MutMatRef<f64> out_s, Allocator* alloc = nullptr);

/// Generalized least squares `A * x ~ b` with full `n x n` SPD covariance matrix `cov_v`; returns MSE.
[[nodiscard]] Result<f64> lscov(MatRef<f64> a, ArrayRef<f64> b, MatRef<f64> cov_v,
                                MutArrayRef<f64> out_x, MutArrayRef<f64> out_stdx,
                                MutMatRef<f64> out_s, Allocator* alloc = nullptr);

/// Ridge regression `y ~ X * beta` (`x` is `n x p`, `out_b` is `(scaled ? p : p + 1) x k_vals.size()`).
[[nodiscard]] Error ridge(MatRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> k_vals, bool scaled,
                          MutMatRef<f64> out_b, Allocator* alloc = nullptr);

enum class GlmDist : u8 {
    Normal = 0,
    Binomial,
    Poisson,
    Gamma,
    InverseGaussian,
};

enum class GlmLink : u8 {
    Identity = 0,
    Logit,
    Log,
    Reciprocal,
    Probit,
    ComplLogLog,
    LogLog,
    Power,
};

struct GlmFitOut {
    Array<f64> beta;      // length p = (add_constant ? p_in + 1 : p_in)
    f64 deviance = 0.0;
    f64 dfe = 0.0;
    f64 sfit = 0.0;
    f64 s = 1.0;
    bool estdisp = false;
    Array<f64> covb;      // p x p col-major
    Array<f64> se;        // p
    Array<f64> coeffcorr; // p x p col-major
    Array<f64> t_stat;    // p
    Array<f64> p_val;     // p
    Array<f64> resid;     // n
    Array<f64> residp;    // n
    Array<f64> residd;    // n
    Array<f64> resida;    // n
    Array<f64> wts;       // n

    GlmFitOut() noexcept = default;
    explicit GlmFitOut(Allocator* alloc) noexcept
        : beta(alloc), covb(alloc), se(alloc), coeffcorr(alloc), t_stat(alloc), p_val(alloc),
          resid(alloc), residp(alloc), residd(alloc), resida(alloc), wts(alloc) {}

    [[nodiscard]] MatRef<f64> covb_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(covb.as_ref(), beta.size(), beta.size());
    }

    [[nodiscard]] MatRef<f64> coeffcorr_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(coeffcorr.as_ref(), beta.size(), beta.size());
    }
};

struct GlmFitOptions {
    bool add_constant = true;
    bool has_estdisp = false;
    bool estdisp_val = false;
    ArrayRef<f64> binom_n{};
    ArrayRef<f64> weights{};
    ArrayRef<f64> offset{};
};

[[nodiscard]] f64 glm_link(f64 mu, GlmLink link, f64 power = 1.0) noexcept;
[[nodiscard]] f64 glm_inv_link(f64 eta, GlmLink link, f64 power = 1.0) noexcept;
[[nodiscard]] f64 glm_deta_dmu(f64 mu, GlmLink link, f64 power = 1.0) noexcept;
[[nodiscard]] f64 glm_dmu_deta(f64 eta, GlmLink link, f64 power = 1.0) noexcept;

/// Reconstruct symmetric `p x p` covariance matrix from `se` (`p`) and optional
/// `coeffcorr` (`p x p` column-major, or `{}` for diagonal `se[j]^2`).
[[nodiscard]] Error glm_covb_from_se(ArrayRef<f64> se, MatRef<f64> coeffcorr,
                                     MutMatRef<f64> out_covb) noexcept;

struct GlmValOptions {
    bool has_constant = true;
    bool simultaneous = false;
    bool estdisp = true;
    f64 confidence = 0.95;
    f64 dfe = Limits<f64>::infinity();
    f64 link_power = 1.0;
    ArrayRef<f64> offset{};
    ArrayRef<f64> binomial_size{};
};

[[nodiscard]] Result<GlmFitOut> glmfit(MatRef<f64> x, ArrayRef<f64> y, GlmDist distr,
                                       GlmLink link = GlmLink::Identity,
                                       Allocator* alloc = nullptr);

[[nodiscard]] Result<GlmFitOut> glmfit_ex(MatRef<f64> x, ArrayRef<f64> y, GlmDist distr,
                                          GlmLink link, const GlmFitOptions& opts,
                                          Allocator* alloc = nullptr);

[[nodiscard]] Error glmval(ArrayRef<f64> beta, MatRef<f64> x, GlmLink link,
                           MutArrayRef<f64> out_y) noexcept;

[[nodiscard]] Error glmval(ArrayRef<f64> beta, MatRef<f64> x, GlmLink link,
                           const GlmValOptions& opts, MatRef<f64> covb,
                           MutArrayRef<f64> out_y, MutArrayRef<f64> out_dlo = {},
                           MutArrayRef<f64> out_dhi = {}) noexcept;

[[nodiscard]] Error glmval_custom(ArrayRef<f64> beta, MatRef<f64> x,
                                  FunctionRef<f64(f64)> inv_link_fn,
                                  const GlmValOptions& opts, MatRef<f64> covb,
                                  MutArrayRef<f64> out_y, MutArrayRef<f64> out_dlo = {},
                                  MutArrayRef<f64> out_dhi = {});

// ============================================================================
// PCA, Linear/Quadratic Discriminant Analysis & Nearest Correlation Matrix
// ============================================================================

/// PCA on `n x d` column-major `x`.
/// Outputs: `out_coeff` (`d x d`), `out_score` (`n x d`, optional `{}`), `out_latent` (`d`),
/// `out_tsq` (`n`, optional `{}`), `out_explained` (`d`, optional `{}`), `out_mu` (`d`, optional `{}`).
/// PCA with options (`centered`, `num_components`, `var_weights`).
struct PcaOptions {
    bool centered = true;
    usize num_components = 0; // 0 = all d
    ArrayRef<f64> var_weights = {};
};

[[nodiscard]] Error pca(MatRef<f64> x, MutMatRef<f64> out_coeff, MutMatRef<f64> out_score,
                        MutArrayRef<f64> out_latent, MutArrayRef<f64> out_tsq = {},
                        MutArrayRef<f64> out_explained = {}, MutArrayRef<f64> out_mu = {},
                        Allocator* alloc = nullptr);

[[nodiscard]] Error pca_ex(MatRef<f64> x, const PcaOptions& opts,
                           MutMatRef<f64> out_coeff, MutMatRef<f64> out_score,
                           MutArrayRef<f64> out_latent, MutArrayRef<f64> out_tsq = {},
                           MutArrayRef<f64> out_explained = {}, MutArrayRef<f64> out_mu = {},
                           Allocator* alloc = nullptr);

/// PCA directly from a `d x d` column-major covariance matrix `c`.
[[nodiscard]] Error pcacov(MatRef<f64> c, MutMatRef<f64> out_coeff, MutArrayRef<f64> out_latent,
                           MutArrayRef<f64> out_explained = {}, Allocator* alloc = nullptr);

/// PCA reconstruction and residuals keeping `ndim` principal components.
[[nodiscard]] Error pcares(MatRef<f64> x, usize ndim, MutMatRef<f64> out_res,
                           MutMatRef<f64> out_recon, Allocator* alloc = nullptr);

enum class DiscrimType : u8 {
    Linear = 0,
    DiagLinear,
    Quadratic,
    DiagQuadratic,
    Mahalanobis,
};

struct LdaResult {
    Array<f64> pred;            // n_samp
    f64 train_error = 0.0;
    Array<f64> posterior;       // n_samp x num_classes col-major
    Array<f64> logp;            // n_samp
    usize num_classes = 0;
    Array<f64> class_labels;    // num_classes
    Array<f64> class_means;     // d x num_classes col-major
    Array<f64> class_log_prior; // num_classes
    Array<f64> cov_inv;         // blocks * d * d col-major
    Array<f64> log_det_cov;     // blocks

    LdaResult() noexcept = default;
    explicit LdaResult(Allocator* alloc) noexcept
        : pred(alloc),
          posterior(alloc),
          logp(alloc),
          class_labels(alloc),
          class_means(alloc),
          class_log_prior(alloc),
          cov_inv(alloc),
          log_det_cov(alloc) {}

    [[nodiscard]] MatRef<f64> posterior_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(posterior.as_ref(), pred.size(), num_classes);
    }
};

[[nodiscard]] Result<LdaResult> lda_classify(MatRef<f64> training, ArrayRef<f64> group_labels,
                                             MatRef<f64> sample,
                                             DiscrimType type = DiscrimType::Linear,
                                             Allocator* alloc = nullptr,
                                             ArrayRef<f64> prior = {});

/// Higham (2002) alternating projections with Dykstra correction for nearest correlation matrix.
/// Pass `{}` for `w_scale` for unweighted, or `n x n` positive sqrt-weight matrix.
[[nodiscard]] Error nearcorr(MatRef<f64> a, MatRef<f64> w_scale, f64 tol, i64 max_iter,
                             MutMatRef<f64> out, Allocator* alloc = nullptr);

// ============================================================================
// Clustering Extras (k-medoids PAM, DBSCAN, Silhouette) — 0-Based
// ============================================================================

struct PamStepResult {
    f64 total_dist = 0.0;
    i32 iters = 0;
};

/// Single replicate of PAM k-medoids given initial 0-based medoid indices `init_medoids` (length k).
/// Writes 0-based `out_idx` (`n`), 0-based `out_medoids` (`k`), `out_sumd` (`k`), and returns `{total_dist, iters}`.
[[nodiscard]] Result<PamStepResult> kmedoids_pam_step(MatRef<f64> x, ArrayRef<i32> init_medoids,
                                                      i32 max_iter, DistanceMetric metric,
                                                      f64 minkowski_p, MutArrayRef<i32> out_idx,
                                                      MutArrayRef<i32> out_medoids,
                                                      MutArrayRef<f64> out_sumd,
                                                      Allocator* alloc = nullptr);

/// DBSCAN density clustering. If `precomputed == true`, `x` is `n x n` distance matrix.
/// Writes `out_labels` (`-1` for noise, **0-based** `0 .. C - 1` for clusters) and `out_core` (`0`/`1`).
[[nodiscard]] Error dbscan(MatRef<f64> x, f64 eps, i32 minpts, DistanceMetric metric,
                           f64 minkowski_p, bool precomputed, MutArrayRef<i32> out_labels,
                           MutArrayRef<u8> out_core, Allocator* alloc = nullptr);

/// Silhouette score per point on `n x d` column-major `x` with integer cluster labels.
[[nodiscard]] Error silhouette(MatRef<f64> x, ArrayRef<i32> labels, DistanceMetric metric,
                               f64 minkowski_p, MutArrayRef<f64> out_s,
                               Allocator* alloc = nullptr);

// ============================================================================
// Hypothesis Tests (Anderson-Darling Normality & Durbin-Watson Autocorrelation)
// ============================================================================

enum class GofDist : u8 {
    Normal = 0,
    Exponential,
    ExtremeValue,
    Weibull,
    Lognormal,
};

struct AdTestResult {
    i32 h = 0;
    f64 p = 0.0;
    f64 adstat = 0.0;
    f64 cv = 0.752;
};

/// Anderson-Darling test for goodness-of-fit (parameters estimated, NaNs dropped).
[[nodiscard]] Result<AdTestResult> adtest(ArrayRef<f64> x, f64 alpha = 0.05,
                                          Allocator* alloc = nullptr,
                                          GofDist dist = GofDist::Normal);

struct DwTestResult {
    f64 dw = 0.0;
    f64 p_left = 0.0;
    f64 p_both = 0.0;
};

/// Durbin-Watson autocorrelation test (`exact == true` uses Imhof CF inversion).
[[nodiscard]] Result<DwTestResult> dwtest(MatRef<f64> x, ArrayRef<f64> r, bool exact = true,
                                          Allocator* alloc = nullptr);

// ============================================================================
// Copulas (Gaussian, Student-t, Clayton, Frank, Gumbel)
// ============================================================================

[[nodiscard]] f64 bivnorm_cdf(f64 a, f64 b, f64 rho) noexcept;

[[nodiscard]] Error copula_pdf_gaussian(MatRef<f64> u, MatRef<f64> r, MutArrayRef<f64> out,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Error copula_cdf_gaussian_2d(MatRef<f64> u, f64 rho, MutArrayRef<f64> out) noexcept;

[[nodiscard]] Error copula_pdf_t(MatRef<f64> u, MatRef<f64> r, f64 nu, MutArrayRef<f64> out,
                                 Allocator* alloc = nullptr);

[[nodiscard]] Error copula_pdf_clayton(MatRef<f64> u, f64 alpha, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error copula_cdf_clayton(MatRef<f64> u, f64 alpha, MutArrayRef<f64> out) noexcept;

[[nodiscard]] Error copula_pdf_frank(MatRef<f64> u, f64 alpha, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error copula_cdf_frank(MatRef<f64> u, f64 alpha, MutArrayRef<f64> out) noexcept;

[[nodiscard]] Error copula_pdf_gumbel(MatRef<f64> u, f64 alpha, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error copula_cdf_gumbel(MatRef<f64> u, f64 alpha, MutArrayRef<f64> out) noexcept;

// ============================================================================
// Multivariate Densities (mvnpdf, mvtpdf, mnpdf)
// ============================================================================

/// Multivariate normal PDF for centered `n x d` `x0` and `d x d` PSD `sigma`.
/// Returns `ErrorCode::Singular` if `sigma` is not positive semi-definite.
[[nodiscard]] Error mvnpdf_full(MatRef<f64> x0, MatRef<f64> sigma, MutArrayRef<f64> out,
                                Allocator* alloc = nullptr);

/// Multivariate normal PDF for centered `n x d` `x0` and positive diagonal variances.
[[nodiscard]] Error mvnpdf_diag(MatRef<f64> x0, ArrayRef<f64> diag_var,
                                MutArrayRef<f64> out) noexcept;

/// Multivariate Student-t PDF for `n x d` `x`, `d x d` PSD `corr`
/// (automatically standardized to unit diagonal), and length-`n` positive `df_per_row`.
[[nodiscard]] Error mvtpdf_full(MatRef<f64> x, MatRef<f64> corr, ArrayRef<f64> df_per_row,
                                MutArrayRef<f64> out, Allocator* alloc = nullptr);

/// Multinomial PMF for `m x k` counts `x` and `mm x k` probabilities `p` (`mm == 1` or `mm == m`).
[[nodiscard]] Error mnpdf_rows(MatRef<f64> x, MatRef<f64> p, MutArrayRef<f64> out) noexcept;

// ============================================================================
// Hypothesis Tests (t, z, var, KS, JB, sign, Fisher, chi2gof, vartestn, runs, rank, Lilliefors)
// ============================================================================

enum class TestTail : u8 {
    Both = 0,
    Right,
    Left,
};

enum class RankMethod : u8 {
    Auto = 0,
    Exact,
    Approximate,
};

struct TTestResult {
    i32 h = 0;
    f64 p = 1.0;
    f64 ci_lo = 0.0;
    f64 ci_hi = 0.0;
    f64 tstat = 0.0;
    f64 df = 0.0;
    f64 sd = 0.0;
};

struct TTest2Result {
    i32 h = 0;
    f64 p = 1.0;
    f64 ci_lo = 0.0;
    f64 ci_hi = 0.0;
    f64 tstat = 0.0;
    f64 df = 0.0;
    f64 sd_x = 0.0;
    f64 sd_y = 0.0;
    f64 sd_pooled = 0.0;
};

struct ZTestResult {
    i32 h = 0;
    f64 p = 1.0;
    f64 ci_lo = 0.0;
    f64 ci_hi = 0.0;
    f64 zval = 0.0;
};

struct VarTestResult {
    i32 h = 0;
    f64 p = 1.0;
    f64 ci_lo = 0.0;
    f64 ci_hi = 0.0;
    f64 chisqstat = 0.0;
    f64 df = 0.0;
};

struct VarTest2Result {
    i32 h = 0;
    f64 p = 1.0;
    f64 ci_lo = 0.0;
    f64 ci_hi = 0.0;
    f64 fstat = 0.0;
    f64 df1 = 0.0;
    f64 df2 = 0.0;
};

struct KsTestResult {
    i32 h = 0;
    f64 p = 1.0;
    f64 ksstat = 0.0;
    f64 cv = 0.0;
};

struct JbTestResult {
    i32 h = 0;
    f64 p = 1.0;
    f64 jbstat = 0.0;
    f64 cv = 0.0;
};

struct SignTestResult {
    f64 p = 1.0;
    i32 h = 0;
    i64 sign = 0;
    f64 zval = Limits<f64>::quiet_nan();
};

struct FisherTestResult {
    i32 h = 0;
    f64 p = 1.0;
    f64 odds_ratio = 0.0;
    f64 ci_lo = 0.0;
    f64 ci_hi = 0.0;
};

struct Chi2GofResult {
    f64 p = 1.0;
    i32 h = 0;
    f64 chi2stat = 0.0;
    f64 df = 0.0;
};

enum class VarTestNMethod : u8 {
    Bartlett = 0,
    LeveneQuadratic,
    LeveneAbsolute,
    BrownForsythe,
    OBrien,
};

struct VarTestNResult {
    f64 p = 0.0;
    f64 stat = 0.0;
    f64 df1 = 0.0;
    f64 df2 = 0.0;
};

struct RunsTestResult {
    f64 p = 1.0;
    i32 h = 0;
    i32 nruns = 0;
    i32 n1 = 0;
    i32 n0 = 0;
    f64 zval = 0.0;
};

struct RankTestResult {
    f64 p = 1.0;
    i32 h = 0;
    f64 stat = 0.0;
    f64 zval = 0.0;
};

struct LillieTestResult {
    i32 h = 0;
    f64 p = 0.5;
    f64 kstat = 0.0;
    f64 cv = 0.0;
};

[[nodiscard]] Result<TTestResult> ttest_1sample(ArrayRef<f64> x, f64 m = 0.0, f64 alpha = 0.05,
                                                TestTail tail = TestTail::Both) noexcept;
[[nodiscard]] Result<TTest2Result> ttest_2sample(ArrayRef<f64> x, ArrayRef<f64> y,
                                                 f64 alpha = 0.05, TestTail tail = TestTail::Both,
                                                 bool equal_var = true) noexcept;
[[nodiscard]] Result<ZTestResult> ztest_1sample(ArrayRef<f64> x, f64 m, f64 sigma,
                                                f64 alpha = 0.05,
                                                TestTail tail = TestTail::Both) noexcept;
[[nodiscard]] Result<VarTestResult> vartest_1sample(ArrayRef<f64> x, f64 v, f64 alpha = 0.05,
                                                    TestTail tail = TestTail::Both) noexcept;
[[nodiscard]] Result<VarTest2Result> vartest_2sample(ArrayRef<f64> x, ArrayRef<f64> y,
                                                     f64 alpha = 0.05,
                                                     TestTail tail = TestTail::Both) noexcept;
/// If `cdf_x` is empty, tests against standard normal N(0, 1).
[[nodiscard]] Result<KsTestResult> kstest_1sample(ArrayRef<f64> x, ArrayRef<f64> cdf_x = {},
                                                  ArrayRef<f64> cdf_f = {}, f64 alpha = 0.05,
                                                  TestTail tail = TestTail::Both,
                                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<KsTestResult> kstest_2sample(ArrayRef<f64> x, ArrayRef<f64> y,
                                                  f64 alpha = 0.05,
                                                  TestTail tail = TestTail::Both,
                                                  Allocator* alloc = nullptr);
/// `mctol`: pass `Limits<f64>::quiet_nan()` for default (MC when n < 2000, chi2(2) asymptotic when n >= 2000).
[[nodiscard]] Result<JbTestResult> jbtest(ArrayRef<f64> x, f64 alpha = 0.05,
                                          f64 mctol = Limits<f64>::quiet_nan(),
                                          Allocator* alloc = nullptr);
/// Paired when `!y.empty()`; otherwise tests median against `m0`.
[[nodiscard]] Result<SignTestResult> signtest(ArrayRef<f64> x, ArrayRef<f64> y = {}, f64 m0 = 0.0,
                                              f64 alpha = 0.05, TestTail tail = TestTail::Both,
                                              RankMethod method = RankMethod::Auto) noexcept;
[[nodiscard]] Result<FisherTestResult> fishertest(f64 a, f64 b, f64 c, f64 d, f64 alpha = 0.05,
                                                  TestTail tail = TestTail::Both,
                                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<Chi2GofResult> chi2gof_freq(ArrayRef<f64> observed, ArrayRef<f64> expected,
                                                 i32 nparams = 0, f64 alpha = 0.05) noexcept;
[[nodiscard]] Result<VarTestNResult> vartestn(ArrayRef<f64> x, ArrayRef<f64> group,
                                              VarTestNMethod method = VarTestNMethod::Bartlett,
                                              Allocator* alloc = nullptr);
/// `threshold`: pass `Limits<f64>::quiet_nan()` to default to `mean(x)`.
[[nodiscard]] Result<RunsTestResult> runstest_ex(ArrayRef<f64> x,
                                                 f64 threshold = Limits<f64>::quiet_nan(),
                                                 f64 alpha = 0.05, TestTail tail = TestTail::Both,
                                                 RankMethod method = RankMethod::Auto,
                                                 bool is_ud = false, Allocator* alloc = nullptr);
[[nodiscard]] Result<RunsTestResult> runstest(ArrayRef<f64> x,
                                              f64 threshold = Limits<f64>::quiet_nan(),
                                              f64 alpha = 0.05, TestTail tail = TestTail::Both,
                                              bool exact = false, Allocator* alloc = nullptr);
[[nodiscard]] Result<RankTestResult> ranksum(ArrayRef<f64> x, ArrayRef<f64> y, f64 alpha = 0.05,
                                             TestTail tail = TestTail::Both,
                                             RankMethod method = RankMethod::Auto,
                                             Allocator* alloc = nullptr);
[[nodiscard]] Result<RankTestResult> signrank(ArrayRef<f64> x, ArrayRef<f64> y = {}, f64 m0 = 0.0,
                                              f64 alpha = 0.05, TestTail tail = TestTail::Both,
                                              RankMethod method = RankMethod::Auto,
                                              Allocator* alloc = nullptr);
[[nodiscard]] Result<RankTestResult> ansaribradley(ArrayRef<f64> x, ArrayRef<f64> y,
                                                   f64 alpha = 0.05,
                                                   TestTail tail = TestTail::Both,
                                                   Allocator* alloc = nullptr,
                                                   RankMethod method = RankMethod::Auto);
[[nodiscard]] Result<LillieTestResult> lillietest(ArrayRef<f64> x, f64 alpha = 0.05,
                                                  Allocator* alloc = nullptr,
                                                  GofDist dist = GofDist::Normal);

// ============================================================================
// Distribution MLE Fitters & Wald Confidence Intervals
// ============================================================================

struct Fit1Result {
    f64 p1 = 0.0;
    f64 ci_lo = 0.0;
    f64 ci_hi = 0.0;
};

struct Fit2Result {
    f64 p1 = 0.0;
    f64 p2 = 0.0;
    f64 ci1_lo = 0.0;
    f64 ci1_hi = 0.0;
    f64 ci2_lo = 0.0;
    f64 ci2_hi = 0.0;
};

struct Fit3Result {
    f64 p1 = 0.0;
    f64 p2 = 0.0;
    f64 p3 = 0.0;
    f64 ci1_lo = 0.0;
    f64 ci1_hi = 0.0;
    f64 ci2_lo = 0.0;
    f64 ci2_hi = 0.0;
    f64 ci3_lo = 0.0;
    f64 ci3_hi = 0.0;
};

/// `cens` (0 = uncensored, nonzero = right-censored) and `freq` may be empty.
[[nodiscard]] Result<Fit2Result> gamfit(ArrayRef<f64> x, ArrayRef<u8> cens = {},
                                        ArrayRef<f64> freq = {}, f64 alpha = 0.05,
                                        bool compute_ci = true) noexcept;
[[nodiscard]] Result<Fit2Result> wblfit(ArrayRef<f64> x, ArrayRef<u8> cens = {},
                                        ArrayRef<f64> freq = {}, f64 alpha = 0.05,
                                        bool compute_ci = true, Allocator* alloc = nullptr);
[[nodiscard]] Result<Fit2Result> betafit(ArrayRef<f64> x, f64 alpha = 0.05,
                                         bool compute_ci = true) noexcept;
[[nodiscard]] Result<Fit2Result> nbinfit(ArrayRef<f64> x, f64 alpha = 0.05,
                                         bool compute_ci = true) noexcept;
[[nodiscard]] Result<Fit2Result> evfit(ArrayRef<f64> x, ArrayRef<u8> cens = {},
                                       ArrayRef<f64> freq = {}, f64 alpha = 0.05,
                                       bool compute_ci = true) noexcept;
[[nodiscard]] Result<Fit2Result> gpfit(ArrayRef<f64> x, f64 alpha = 0.05, bool compute_ci = true,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<Fit3Result> gevfit(ArrayRef<f64> x, f64 alpha = 0.05, bool compute_ci = true,
                                        Allocator* alloc = nullptr);

/// Closed-form & censored MLE fitters (`cens` / `freq` may be empty).
[[nodiscard]] Result<Fit2Result> normfit(ArrayRef<f64> x, ArrayRef<u8> cens = {},
                                         ArrayRef<f64> freq = {}, f64 alpha = 0.05) noexcept;
[[nodiscard]] Result<Fit1Result> expfit(ArrayRef<f64> x, ArrayRef<u8> cens = {},
                                        ArrayRef<f64> freq = {}, f64 alpha = 0.05) noexcept;
[[nodiscard]] Result<Fit1Result> poissfit(ArrayRef<f64> x, f64 alpha = 0.05) noexcept;
[[nodiscard]] Result<Fit2Result> unifit(ArrayRef<f64> x, f64 alpha = 0.05) noexcept;
[[nodiscard]] Result<Fit1Result> binofit_scalar(f64 k, f64 n, f64 alpha = 0.05) noexcept;
[[nodiscard]] Result<Fit1Result> raylfit(ArrayRef<f64> x, f64 alpha = 0.05) noexcept;

struct ExplikeResult {
    f64 nll = 0.0;
    f64 avar = 0.0;
};

struct LognlikeResult {
    f64 nll = 0.0;
    f64 avar[4]{}; // 2x2 column-major asymptotic covariance

    [[nodiscard]] MatRef<f64> avar_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(ArrayRef<f64>(avar, 4), 2, 2);
    }
};

struct Like2Result {
    f64 nll = 0.0;
    f64 avar[4]{}; // 2x2 column-major asymptotic covariance
};

struct Like3Result {
    f64 nll = 0.0;
    f64 avar[9]{}; // 3x3 column-major asymptotic covariance
};

/// Negative log-likelihoods (`cens` / `freq` may be empty).
[[nodiscard]] f64 normlike(f64 mu, f64 sigma, ArrayRef<f64> x, ArrayRef<u8> cens = {},
                           ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] f64 explike(f64 mu, ArrayRef<f64> x, ArrayRef<u8> cens = {},
                          ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] Result<ExplikeResult> explike_with_avar(f64 mu, ArrayRef<f64> x,
                                                      ArrayRef<u8> cens = {},
                                                      ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] f64 lognlike(f64 mu, f64 sigma, ArrayRef<f64> x, ArrayRef<u8> cens = {},
                           ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] Result<LognlikeResult> lognlike_with_avar(f64 mu, f64 sigma, ArrayRef<f64> x,
                                                        ArrayRef<u8> cens = {},
                                                        ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] f64 gamlike(f64 a, f64 b, ArrayRef<f64> x, ArrayRef<u8> cens = {},
                          ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] Result<Like2Result> gamlike_with_avar(f64 a, f64 b, ArrayRef<f64> x,
                                                    ArrayRef<u8> cens = {},
                                                    ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] f64 betalike(f64 a, f64 b, ArrayRef<f64> x) noexcept;
[[nodiscard]] Result<Like2Result> betalike_with_avar(f64 a, f64 b, ArrayRef<f64> x) noexcept;
[[nodiscard]] f64 wbllike(f64 scale, f64 shape, ArrayRef<f64> x, ArrayRef<u8> cens = {},
                          ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] Result<Like2Result> wbllike_with_avar(f64 scale, f64 shape, ArrayRef<f64> x,
                                                    ArrayRef<u8> cens = {},
                                                    ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] f64 evlike(f64 mu, f64 sigma, ArrayRef<f64> x, ArrayRef<u8> cens = {},
                         ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] Result<Like2Result> evlike_with_avar(f64 mu, f64 sigma, ArrayRef<f64> x,
                                                   ArrayRef<u8> cens = {},
                                                   ArrayRef<f64> freq = {}) noexcept;
[[nodiscard]] f64 gevlike(f64 k, f64 sigma, f64 mu, ArrayRef<f64> x) noexcept;
[[nodiscard]] Result<Like3Result> gevlike_with_avar(f64 k, f64 sigma, f64 mu,
                                                    ArrayRef<f64> x) noexcept;
[[nodiscard]] f64 gplike(f64 k, f64 sigma, ArrayRef<f64> x) noexcept;
[[nodiscard]] Result<Like2Result> gplike_with_avar(f64 k, f64 sigma, ArrayRef<f64> x) noexcept;

// ============================================================================
// Multivariate CDFs & Covariance Factorization (cholcov, corrcov, mvncdf, mvtcdf)
// ============================================================================

struct CholCovResult {
    Array<f64> t; // rows x cols column-major (cols == n when PD/PSD)
    usize rows = 0;
    usize cols = 0;
    usize non_pd_count = 0;

    CholCovResult() noexcept = default;
    explicit CholCovResult(Allocator* alloc) noexcept : t(alloc) {}

    [[nodiscard]] MatRef<f64> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(t.as_ref(), rows, cols);
    }
};

/// Cholesky-like factor T (`T' * T == sigma`) of symmetric PD or PSD matrix `sigma` (`n x n` column-major).
/// If `sigma` has negative eigenvalues beyond tol, `non_pd_count > 0` and `t` is empty.
[[nodiscard]] Result<CholCovResult> cholcov(MatRef<f64> sigma, Allocator* alloc = nullptr,
                                             bool allow_psd = true);

/// Correlation matrix `out_r` (`n x n` column-major) and std devs `out_sigma` (`n`) from covariance `c`.
[[nodiscard]] Error corrcov(MatRef<f64> c, MutMatRef<f64> out_r,
                            MutArrayRef<f64> out_sigma) noexcept;

/// Genz (1992) Separation-of-Variables QMC integrator for `P(a <= X <= b)`, `X ~ N(0, L * L')`,
/// where `l` is `d x d` column-major lower-triangular Cholesky factor.
[[nodiscard]] Result<f64> genz_sov_mvncdf(MatRef<f64> l, ArrayRef<f64> a, ArrayRef<f64> b,
                                          usize max_evals = 10000, f64 tol = 1e-5,
                                          Allocator* alloc = nullptr);

/// Multivariate Student-t box probability `P(xl <= Y <= xu)`, `Y ~ t_df(0, corr)`, via antithetic MC
/// (or exact 1-D `t_cdf` when `d == 1`). `l` is `d x d` column-major lower Cholesky of correlation matrix.
[[nodiscard]] Result<f64> mvtcdf_mc(MatRef<f64> l, f64 df, ArrayRef<f64> xl, ArrayRef<f64> xu,
                                    i32 n_samples, u64 seed = 0x9e3779b97f4a7c15ULL,
                                    Allocator* alloc = nullptr);

// ============================================================================
// Robust Regression/Covariance, Canonical/Partial Correlation & Multiple Comparisons
// ============================================================================

enum class RobustWeight : u8 {
    Andrews = 0,
    Bisquare,
    Cauchy,
    Fair,
    Huber,
    Logistic,
    Ols,
    Talwar,
    Welsch,
};

[[nodiscard]] f64 robust_default_tune(RobustWeight wt) noexcept;

struct RobustFitStats {
    f64 ols_s = 0.0;
    f64 robust_s = 0.0;
    f64 mad_s = 0.0;
    f64 s = 0.0;
    f64 dfe = 0.0;
    f64 rtol = 0.0;
    Array<f64> beta;
    Array<f64> resid;
    Array<f64> rstud;
    Array<f64> se;
    Array<f64> covb;      // p x p col-major
    Array<f64> coeffcorr; // p x p col-major
    Array<f64> t;
    Array<f64> p;
    Array<f64> w;
    Array<f64> qy;
    Array<f64> r_mat;     // p x p col-major
    Array<f64> h;

    RobustFitStats() noexcept = default;
    explicit RobustFitStats(Allocator* alloc) noexcept
        : beta(alloc), resid(alloc), rstud(alloc), se(alloc), covb(alloc), coeffcorr(alloc),
          t(alloc), p(alloc), w(alloc), qy(alloc), r_mat(alloc), h(alloc) {}
};

enum class RobustCovMethod : u8 { Fmcd = 0, Ogk, OliveHawkins };
enum class RobustCovStart : u8 { Classical = 0, MedianBall, Elemental };

struct RobustCovOptions {
    RobustCovMethod method = RobustCovMethod::Fmcd;
    RobustCovStart start = RobustCovStart::Classical;
    usize num_ogk_iter = 2u;
    f64 outlier_fraction = 0.25;
};

/// IRLS robust regression `y ~ X * beta` (`x` is `n x p`, `n > p`); returns robust scale `s`.
/// Pass `Limits<f64>::quiet_nan()` for `tune` to use the weight function's default tuning constant.
[[nodiscard]] Result<f64> robustfit(MatRef<f64> x, ArrayRef<f64> y, RobustWeight weight, f64 tune,
                                    MutArrayRef<f64> out_beta, Allocator* alloc = nullptr);

/// Full IRLS robust regression returning coefficients and all 17 diagnostic stats fields.
[[nodiscard]] Result<RobustFitStats> robustfit_ex(MatRef<f64> x, ArrayRef<f64> y, RobustWeight weight,
                                                  f64 tune, Allocator* alloc = nullptr);

/// Robust covariance supporting FMCD, OGK (Maronna-Zamar), and Olive-Hawkins.
[[nodiscard]] Error robustcov_ex(MatRef<f64> x, const RobustCovOptions& opts,
                                 MutMatRef<f64> out_sigma, MutArrayRef<f64> out_mu,
                                 MutArrayRef<f64> out_mah = {}, MutArrayRef<u8> out_outliers = {},
                                 Allocator* alloc = nullptr);

/// Concentration-step (FAST-MCD-lite) robust covariance (`x` is `n x d`, `n > d + 1`).
[[nodiscard]] Error robustcov(MatRef<f64> x, MutMatRef<f64> out_sigma, MutArrayRef<f64> out_mu,
                              Allocator* alloc = nullptr);

/// Partial correlation between columns of `x` (`n x px`) and `y` (`n x py`), controlling for
/// other columns of `x` plus optional `z` (`n x pz`, may be `{}`). Writes `px x py` column-major `out_r`.
[[nodiscard]] Error partialcorri(MatRef<f64> x, MatRef<f64> y, MatRef<f64> z, MutMatRef<f64> out_r,
                                 Allocator* alloc = nullptr);

struct CanonCorrStats {
    Array<f64> wilks;
    Array<f64> df1;
    Array<f64> df2;
    Array<f64> f_stat;
    Array<f64> p_f;
    Array<f64> chisq;
    Array<f64> p_chisq;
    Array<f64> dfe;
    Array<f64> p;

    CanonCorrStats() noexcept = default;
    explicit CanonCorrStats(Allocator* alloc) noexcept
        : wilks(alloc),
          df1(alloc),
          df2(alloc),
          f_stat(alloc),
          p_f(alloc),
          chisq(alloc),
          p_chisq(alloc),
          dfe(alloc),
          p(alloc) {}
};

/// Canonical correlation analysis between `x` (`n x p`) and `y` (`n x q`), `n >= p + q`, `k = min(p, q)`.
/// Writes column-major `out_a` (`p x k`), `out_b` (`q x k`), and `out_r` (`k`).
[[nodiscard]] Error canoncorr(MatRef<f64> x, MatRef<f64> y, MutMatRef<f64> out_a,
                              MutMatRef<f64> out_b, MutArrayRef<f64> out_r,
                              Allocator* alloc = nullptr);

[[nodiscard]] Error canoncorr_ex(MatRef<f64> x, MatRef<f64> y, MutMatRef<f64> out_a,
                                 MutMatRef<f64> out_b, MutArrayRef<f64> out_r,
                                 MutMatRef<f64> out_u, MutMatRef<f64> out_v,
                                 CanonCorrStats* out_stats = nullptr, Allocator* alloc = nullptr);

/// Studentized range distribution Q(k, df) CDF and inverse quantile.
[[nodiscard]] f64 studentized_range_cdf(f64 q, usize k, f64 df) noexcept;
[[nodiscard]] f64 studentized_range_inv(f64 p, usize k, f64 df) noexcept;

enum class McCorrection : u8 {
    TukeyKramer = 0,
    Bonferroni,
    Lsd,
    Scheffe,
};

/// Post-hoc pairwise multiple comparison table (`n_pairs x 6` column-major: `[i, j, lo, diff, hi, p]`
/// with **0-based** group indices `i` and `j`).
[[nodiscard]] Error multcompare(ArrayRef<f64> means, ArrayRef<f64> counts, f64 s, f64 df,
                                f64 alpha, McCorrection ctype, MutMatRef<f64> out) noexcept;

// ============================================================================
// Tied Ranks, Correlation P-Values, Outlier Tests, 1-D Smoothing, QMC & K-Means
// ============================================================================

/// Average midranks for length-`n` `x` (NaN -> NaN); returns tie adjustment `sum((t^3 - t) / 2)`.
[[nodiscard]] Result<f64> tiedrank(ArrayRef<f64> x, MutArrayRef<f64> out_ranks,
                                   Allocator* alloc = nullptr);

struct TiedrankOut {
    f64 tieadj[3]{};
};

/// Generalized tiedrank supporting 3-element `tieadj` and bidirectional ranks from both extremes.
[[nodiscard]] Result<TiedrankOut> tiedrank_ex(ArrayRef<f64> x, bool tieflag, bool bidirectional,
                                              MutArrayRef<f64> out_ranks,
                                              Allocator* alloc = nullptr);

enum class CorrTail : u8 {
    Both = 0,
    Right,
    Left,
};

struct TailBounds {
    f64 lower = 0.0;
    f64 upper = 0.0;
};

[[nodiscard]] f64 corr_pearson_pval(CorrTail tail, f64 r, usize n) noexcept;
[[nodiscard]] TailBounds corr_pearson_ci(f64 r, usize n, f64 alpha = 0.05) noexcept;
[[nodiscard]] Error corr_pearson_stats_matrix(MatRef<f64> r, MatRef<f64> pair_counts, usize n_obs,
                                              f64 alpha, CorrTail tail, bool self_corr,
                                              MutMatRef<f64> out_p = {},
                                              MutMatRef<f64> out_rl = {},
                                              MutMatRef<f64> out_ru = {}) noexcept;
[[nodiscard]] Result<TailBounds> corr_kendall_exact_lu(f64 tau, usize n,
                                                       Allocator* alloc = nullptr);
[[nodiscard]] f64 corr_kendall_normal_pval(CorrTail tail, f64 tau, usize n) noexcept;
[[nodiscard]] Result<f64> corr_spearman_no_ties_pval(CorrTail tail, f64 rho, usize n,
                                                     Allocator* alloc = nullptr);
[[nodiscard]] Result<TailBounds> corr_spearman_exact_midrank_lu(ArrayRef<f64> xr, ArrayRef<f64> yr,
                                                                f64 d_obs,
                                                                Allocator* alloc = nullptr);

struct OutlierBounds {
    f64 center = 0.0;
    f64 lo = 0.0;
    f64 hi = 0.0;
};

/// Iterative Grubbs outlier test (NaNs ignored in test, marked 0 in `out_mask`).
[[nodiscard]] Result<OutlierBounds> grubbs_outliers(ArrayRef<f64> x, f64 alpha,
                                                    MutArrayRef<u8> out_mask,
                                                    Allocator* alloc = nullptr);

/// Generalized ESD outlier test (`max_outliers < 0` defaults to `ceil(0.1 * N_non_nan)`).
[[nodiscard]] Result<OutlierBounds> gesd_outliers(ArrayRef<f64> x, f64 alpha, i64 max_outliers,
                                                  MutArrayRef<u8> out_mask,
                                                  Allocator* alloc = nullptr);

/// 1-D strided and contiguous smoothing kernels (Gaussian, Savitzky-Golay, tricube lowess/loess) & Hampel filter.
[[nodiscard]] Error smooth_gaussian(StridedVecRef<f64> src, i64 kb, i64 kf, f64 sigma,
                                    bool omit_nan, MutStridedVecRef<f64> dst) noexcept;
[[nodiscard]] inline Error smooth_gaussian(ArrayRef<f64> src, i64 kb, i64 kf, f64 sigma,
                                           bool omit_nan, MutArrayRef<f64> dst) noexcept {
    if (dst.size() < src.size()) return Error{ErrorCode::InvalidArgument};
    if (src.empty()) return Error::ok();
    return smooth_gaussian(StridedVecRef<f64>(src, src.size(), 1), kb, kf, sigma, omit_nan,
                           MutStridedVecRef<f64>(dst, src.size(), 1));
}

/// Savitzky-Golay projection matrix (`frame_len x frame_len` column-major).
[[nodiscard]] Result<Array<f64>> smooth_sgolay_matrix(i32 frame_len, i32 deg,
                                                      Allocator* alloc = nullptr);

[[nodiscard]] Error smooth_sgolay(StridedVecRef<f64> src, MatRef<f64> b,
                                  MutStridedVecRef<f64> dst) noexcept;
[[nodiscard]] inline Error smooth_sgolay(ArrayRef<f64> src, MatRef<f64> b,
                                         MutArrayRef<f64> dst) noexcept {
    if (dst.size() < src.size()) return Error{ErrorCode::InvalidArgument};
    if (src.empty()) return b.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    return smooth_sgolay(StridedVecRef<f64>(src, src.size(), 1), b,
                         MutStridedVecRef<f64>(dst, src.size(), 1));
}

[[nodiscard]] Error smooth_local_regress(StridedVecRef<f64> src, i32 frame_len, i32 deg,
                                         MutStridedVecRef<f64> dst) noexcept;
[[nodiscard]] inline Error smooth_local_regress(ArrayRef<f64> src, i32 frame_len, i32 deg,
                                                MutArrayRef<f64> dst) noexcept {
    if (dst.size() < src.size()) return Error{ErrorCode::InvalidArgument};
    if (src.empty()) return (frame_len >= 1) ? Error{ErrorCode::InvalidArgument} : Error::ok();
    return smooth_local_regress(StridedVecRef<f64>(src, src.size(), 1), frame_len, deg,
                                MutStridedVecRef<f64>(dst, src.size(), 1));
}

[[nodiscard]] Error hampel_1d(ArrayRef<f64> src, i32 k, f64 nsigmas, MutArrayRef<f64> dst,
                              MutArrayRef<u8> mask = {}, MutArrayRef<f64> median_out = {},
                              MutArrayRef<f64> sigma_out = {}, Allocator* alloc = nullptr);

/// Halton quasi-random point net (`out` is `n x d` column-major) with optional RR2 digit scrambling.
[[nodiscard]] Error halton_net(i64 skip, i64 leap, bool rr2_scramble, MutMatRef<f64> out,
                               Allocator* alloc = nullptr);

/// Deterministic Lloyd k-means iteration supporting SqEuclidean, Cityblock, Cosine, and Correlation.
[[nodiscard]] Result<f64> kmeans_lloyd_ex(MatRef<f64> x, i32 max_iter, DistanceMetric metric,
                                          MutMatRef<f64> centroids, MutArrayRef<i32> out_idx,
                                          MutArrayRef<f64> out_sumd, Allocator* alloc = nullptr);

/// Deterministic Lloyd k-means iteration on `n x d` column-major `x` starting from `k x d`
/// column-major `centroids` (updated in place). Writes 0-based `out_idx` (`n`), `out_sumd` (`k`),
/// and returns total within-cluster squared distance.
[[nodiscard]] Result<f64> kmeans_lloyd(MatRef<f64> x, i32 max_iter, MutMatRef<f64> centroids,
                                       MutArrayRef<i32> out_idx, MutArrayRef<f64> out_sumd,
                                       Allocator* alloc = nullptr);
[[nodiscard]] inline Result<f64> kmeans_lloyd(MatRef<f64> x, MutMatRef<f64> centroids,
                                              MutArrayRef<i32> out_idx, MutArrayRef<f64> out_sumd,
                                              Allocator* alloc = nullptr) {
    return kmeans_lloyd(x, 100, centroids, out_idx, out_sumd, alloc);
}

// ============================================================================
// Weighted Ranks, Kendall Tau-b, 1-D KDE, Empirical CDF, Outlier Rules & Detrend
// ============================================================================

/// Weighted average midranks for `x` with non-negative `weights` (`weights.empty()` -> unweighted `tiedrank`).
/// If any `x[i]` is `NaN`, fills `out_ranks[0..x.size())` with `NaN`.
[[nodiscard]] Error weighted_midranks(ArrayRef<f64> x, ArrayRef<f64> weights,
                                      MutArrayRef<f64> out_ranks, Allocator* alloc = nullptr);

/// Weighted or unweighted (`weights.empty()`) Kendall's tau-b rank correlation in `O(n^2)`.
/// Returns `NaN` if `x.size() != y.size()`, `x.size() < 2`, any input is `NaN`, or variance is zero.
[[nodiscard]] f64 kendall_tau_b(ArrayRef<f64> x, ArrayRef<f64> y,
                                ArrayRef<f64> weights = {}) noexcept;

enum class KsKernel : u8 {
    Normal = 0,
    Box = 1,
    Triangle = 2,
    Epanechnikov = 3,
};

enum class KsMode : u8 {
    Pdf = 0,
    Cdf = 1,
    Survivor = 2,
    CumHazard = 3,
    Icdf = 4,
};

struct KsDensityResult {
    Array<f64> f;
    Array<f64> xi;
    f64 bandwidth = 0.0;

    KsDensityResult() noexcept = default;
    explicit KsDensityResult(Allocator* alloc) noexcept : f(alloc), xi(alloc) {}
};

/// 1-D kernel density / CDF / survivor / cumulative-hazard / inverse-CDF estimator.
/// - `weights`: empty (uniform) or length `x.size()`.
/// - `query_pts`: explicit evaluation grid, or empty to auto-generate `num_points` (default 100 if 0).
/// - `bw_user`: positive bandwidth, or `<= 0` / `NaN` for normal-reference MAD/IQR rule.
/// - `support_lo`, `support_hi`: pass `-Inf` / `+Inf` for unbounded; when bounded, `reflection_boundary`
///   selects reflection (`true`) vs log-transform (`false`).
[[nodiscard]] Result<KsDensityResult> ksdensity_1d(
    ArrayRef<f64> x, ArrayRef<f64> weights, ArrayRef<f64> query_pts, usize num_points, f64 bw_user,
    KsKernel kernel = KsKernel::Normal, KsMode mode = KsMode::Pdf,
    f64 support_lo = -Limits<f64>::infinity(), f64 support_hi = Limits<f64>::infinity(),
    bool reflection_boundary = false, Allocator* alloc = nullptr);

enum class EcdfMode : u8 {
    Cdf = 0,
    Survivor = 1,
    CumHazard = 2,
};

struct EcdfResult {
    Array<f64> f;
    Array<f64> x;
    Array<f64> flo;
    Array<f64> fup;

    EcdfResult() noexcept = default;
    explicit EcdfResult(Allocator* alloc) noexcept : f(alloc), x(alloc), flo(alloc), fup(alloc) {}
};

/// Empirical CDF, survivor function, or Nelson-Aalen cumulative hazard with optional frequency weights
/// (`freq` empty or length `y.size()`; `NaN` and zero-weight entries skipped) and Wald confidence bounds.
[[nodiscard]] Result<EcdfResult> ecdf_1d(ArrayRef<f64> y, ArrayRef<f64> freq = {},
                                         EcdfMode mode = EcdfMode::Cdf, f64 alpha = 0.05,
                                         bool want_bounds = false, Allocator* alloc = nullptr,
                                         ArrayRef<f64> censoring = {});

/// Convert step-function `(f, x)` output of `ecdf_1d` into an `num_bins`-bin probability density histogram.
[[nodiscard]] Error ecdfhist_1d(ArrayRef<f64> f, ArrayRef<f64> x, usize num_bins,
                                MutArrayRef<f64> out_n, MutArrayRef<f64> out_centers) noexcept;

/// Convert step-function `(f, x)` output of `ecdf_1d` into a density histogram using bin `centers`.
[[nodiscard]] Error ecdfhist_centers_1d(ArrayRef<f64> f, ArrayRef<f64> x, ArrayRef<f64> centers,
                                        MutArrayRef<f64> out_n, MutArrayRef<f64> out_centers) noexcept;

enum class OutlierMethod : u8 {
    Median = 0,
    Mean = 1,
    Quartiles = 2,
    Percentiles = 3,
};

/// Static 1-D outlier detection (`Median` scaled MAD, `Mean` sample std, `Quartiles` `[Q1 - k*IQR, Q3 + k*IQR]`,
/// or `Percentiles` `[P(lo_pct), P(hi_pct)]`). `NaN` entries are never marked as outliers (`0` in `out_mask`).
[[nodiscard]] Result<OutlierBounds> detect_outliers_1d(ArrayRef<f64> x, OutlierMethod method,
                                                       f64 threshold_factor, f64 lo_pct, f64 hi_pct,
                                                       MutArrayRef<u8> out_mask,
                                                       Allocator* alloc = nullptr);

/// Moving-window 1-D outlier detection (`is_median == true` -> local median + scaled MAD; `false` -> local mean + std).
/// Supports index half-windows `[hb, hf]` when `sample_pts.empty()` or abscissa spans `[hb_span, hf_span]` otherwise.
[[nodiscard]] Error detect_moving_outliers_1d(
    ArrayRef<f64> x, bool is_median, f64 threshold_factor, i64 hb, i64 hf,
    ArrayRef<f64> sample_pts, f64 hb_span, f64 hf_span, bool two_elem_win,
    MutArrayRef<u8> out_mask, MutArrayRef<f64> out_center = {}, MutArrayRef<f64> out_lo = {},
    MutArrayRef<f64> out_hi = {}, Allocator* alloc = nullptr);

/// 1-D polynomial or piecewise polynomial trend removal (`degree >= 0`), supporting `omit_nan`,
/// non-uniform `sample_pts_zeroed` (shifted so `sample_pts_zeroed[0] == 0`), interior `knots_sorted`,
/// and continuous (`true`) vs discontinuous segment-wise (`false`) least-squares designs.
[[nodiscard]] Error detrend_1d(ArrayRef<f64> src, ArrayRef<f64> sample_pts_zeroed, i32 degree,
                               ArrayRef<f64> knots_sorted, bool has_explicit_bp, bool omit_nan,
                               bool continuous, MutArrayRef<f64> dst, Allocator* alloc = nullptr);

// ============================================================================
// Extended Descriptive Kernels, Missing-Value Fill, Partial/Cross Correlation & Cluster Indices
// ============================================================================

[[nodiscard]] f64 geomean_1d(ArrayRef<f64> x, bool omit_nan = false) noexcept;
enum class TrimMeanMode : u8 { Round = 0, Floor = 1, Weighted = 2 };

[[nodiscard]] f64 harmmean_1d(ArrayRef<f64> x, bool omit_nan = false) noexcept;
[[nodiscard]] f64 central_moment_1d(ArrayRef<f64> x, i32 order) noexcept;
[[nodiscard]] f64 trimmean_1d_mode(ArrayRef<f64> x, f64 pct, TrimMeanMode mode,
                                   Allocator* alloc = nullptr);
[[nodiscard]] f64 trimmean_1d(ArrayRef<f64> x, f64 pct, bool use_floor = false,
                              Allocator* alloc = nullptr);
[[nodiscard]] f64 mad_1d(ArrayRef<f64> x, bool median_based = false, Allocator* alloc = nullptr);

struct DataStatsSummary {
    usize count = 0;
    f64 max_val = 0.0;
    f64 min_val = 0.0;
    f64 mean_val = 0.0;
    f64 median_val = 0.0;
    f64 range_val = 0.0;
    f64 std_val = 0.0;
};

[[nodiscard]] DataStatsSummary datastats_1d(ArrayRef<f64> x, Allocator* alloc = nullptr);

enum class FillMissingMethod : u8 {
    Constant = 0,
    Previous = 1,
    Next = 2,
    Nearest = 3,
    Linear = 4,
};

/// In-place 1-D `NaN` imputation (`Constant`, `Previous`, `Next`, `Nearest` with tie->next,
/// or `Linear` with interior interpolation + endpoint slope extrapolation when `>= 2` good samples).
/// When `sample_pts` is non-empty, its length must equal `x.size()`.
[[nodiscard]] Error fill_missing_1d(MutArrayRef<f64> x, FillMissingMethod method,
                                    f64 const_val = 0.0, ArrayRef<f64> sample_pts = {},
                                    Allocator* alloc = nullptr);

/// Partial correlation between columns of `x` (`n x px`) and `y` (`n x py`) controlling ONLY
/// for `[1, z]` (`n x pz`). Writes `px x py` column-major `out_r`.
[[nodiscard]] Error partialcorr_xyz(MatRef<f64> x, MatRef<f64> y, MatRef<f64> z,
                                    MutMatRef<f64> out_r, Allocator* alloc = nullptr);

/// Pairwise partial correlation of columns `(i, j)` of `x` (`n x p`) controlling for
/// `[1, x_{k != i, j}]`. Writes symmetric `p x p` column-major `out_r` with unit diagonal.
[[nodiscard]] Error partialcorr_xx(MatRef<f64> x, MutMatRef<f64> out_r,
                                   Allocator* alloc = nullptr);

/// Numerical column rank of column-centered `z` (`m x pz`) via column-pivoted MGS.
[[nodiscard]] usize centered_rank(MatRef<f64> z, Allocator* alloc = nullptr);

/// Cross-correlation matrix (`px x py` column-major) between columns of `x` (`n x px`) and `y` (`n x py`).
[[nodiscard]] Error corr_xy_matrix(MatRef<f64> x, MatRef<f64> y, MutMatRef<f64> out_r,
                                   Allocator* alloc = nullptr);

/// Cluster validity criteria on `n x d` column-major `x` and 0-based `labels_0based` (`0 .. k-1`;
/// entries `< 0` or `>= k` are ignored).
[[nodiscard]] f64 eval_calinski_harabasz(MatRef<f64> x, ArrayRef<i32> labels_0based, i32 k,
                                         Allocator* alloc = nullptr);
[[nodiscard]] f64 eval_davies_bouldin(MatRef<f64> x, ArrayRef<i32> labels_0based, i32 k,
                                      Allocator* alloc = nullptr);
[[nodiscard]] f64 eval_mean_silhouette(MatRef<f64> x, ArrayRef<i32> labels_0based, i32 k,
                                       Allocator* alloc = nullptr);

// ============================================================================
// Moving-Window Statistics & Spline Buffer Helpers
// ============================================================================

enum class MovingOp : u8 {
    Mean = 0,
    Sum = 1,
    Min = 2,
    Max = 3,
    Prod = 4,
    Median = 5,
    Var = 6,
    Std = 7,
    Mad = 8,
};

enum class MovingEndpoint : u8 {
    Shrink = 0,
    Discard = 1,
    Fill = 2,
    Scalar = 3,
};

[[nodiscard]] usize moving_output_len(usize n, i64 kb, i64 kf, MovingEndpoint ep,
                                      ArrayRef<f64> sample_pts = {}, f64 sp_kb = 0.0,
                                      f64 sp_kf = 0.0) noexcept;

[[nodiscard]] Error moving_1d(ArrayRef<f64> src, MovingOp op, i64 kb, i64 kf,
                              MovingEndpoint ep, f64 ep_fill, bool omit_nan,
                              i32 norm_flag, MutArrayRef<f64> dst,
                              ArrayRef<f64> sample_pts = {}, f64 sp_kb = 0.0,
                              f64 sp_kf = 0.0, Allocator* alloc = nullptr);

[[nodiscard]] bool is_strictly_increasing(ArrayRef<f64> x) noexcept;
[[nodiscard]] bool doubles_to_nonneg_usize(ArrayRef<f64> src, MutArrayRef<usize> dst) noexcept;
void usize_to_doubles(ArrayRef<usize> src, MutArrayRef<f64> dst) noexcept;
void ppmak_repack_coefs(ArrayRef<f64> raw_coefs, usize cr, usize cc, usize eff_d,
                        usize pieces, MutArrayRef<f64> out_cm) noexcept;
[[nodiscard]] bool fncmb_breaks_equal(ArrayRef<f64> b1, ArrayRef<f64> b2,
                                      f64 tol = 1e-12) noexcept;
void linear_combine_f64(ArrayRef<f64> a, f64 wa, ArrayRef<f64> b, f64 wb,
                        MutArrayRef<f64> dst) noexcept;
void round_f64_inplace(MutArrayRef<f64> data) noexcept;

// ============================================================================
// Random Sampling, Resampling, CV Partition, LHS & Multivariate Batch Kernels
// ============================================================================

struct RngStreams {
    FunctionRef<f64()> next_uniform;
    FunctionRef<f64()> next_normal;
    FunctionRef<u32()> next_u32;
};

[[nodiscard]] f64 rand_gamma_unit(RngStreams rng, f64 a) noexcept;
[[nodiscard]] f64 rand_poisson(RngStreams rng, f64 lambda) noexcept;
[[nodiscard]] f64 rand_binomial(RngStreams rng, f64 n, f64 p) noexcept;
[[nodiscard]] f64 rand_negbin(RngStreams rng, f64 r, f64 p) noexcept;
[[nodiscard]] f64 rand_hypergeom(RngStreams rng, f64 m, f64 k, f64 n) noexcept;
[[nodiscard]] f64 rand_ncx2(RngStreams rng, f64 df, f64 delta) noexcept;
[[nodiscard]] f64 rand_nct(RngStreams rng, f64 nu, f64 delta) noexcept;
[[nodiscard]] f64 rand_ncf(RngStreams rng, f64 nu1, f64 nu2, f64 delta) noexcept;

[[nodiscard]] bool is_symmetric_matrix(MatRef<f64> m) noexcept;
[[nodiscard]] Error psd_chol_factor(MatRef<f64> sigma, Array<f64>& out_l_cm,
                                    usize& out_rank, Allocator* alloc = nullptr);
[[nodiscard]] Error mvnrnd_sample(MatRef<f64> mu, MatRef<f64> t_or_sigma,
                                  bool is_factor, usize cases, RngStreams rng,
                                  MutMatRef<f64> out_r, Array<f64>* out_t = nullptr,
                                  usize* out_rank = nullptr,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Error mvtrnd_sample(MatRef<f64> corr, f64 df, usize cases,
                                  RngStreams rng, MutMatRef<f64> out_r,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Error mnrnd_sample(MatRef<f64> p_mat, usize n_trials, usize cases,
                                 RngStreams rng, MutMatRef<f64> out_r,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error wishrnd_sample(MatRef<f64> factor_or_sigma, bool is_factor,
                                   f64 df, bool inverse_wishart, RngStreams rng,
                                   MutMatRef<f64> out_w,
                                   Allocator* alloc = nullptr);

[[nodiscard]] Error mvncdf_batch(MatRef<f64> lower, MatRef<f64> upper,
                                 MatRef<f64> mu, MatRef<f64> sigma,
                                 usize max_evals, f64 tol,
                                 MutArrayRef<f64> out_y,
                                 MutArrayRef<f64> out_err = {},
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error mvtcdf_batch(MatRef<f64> lower, MatRef<f64> upper,
                                 MatRef<f64> corr, f64 df, usize max_evals,
                                 f64 tol, MutArrayRef<f64> out_y,
                                 MutArrayRef<f64> out_err = {},
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error mvnpdf_batch(MatRef<f64> x, MatRef<f64> mu,
                                 ArrayRef<f64> sigma_flat, i32 sigma_mode,
                                 MutArrayRef<f64> out_y,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error mvtpdf_batch(MatRef<f64> x, MatRef<f64> corr,
                                 ArrayRef<f64> df, MutArrayRef<f64> out_y,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error mnpdf_batch(MatRef<f64> x, MatRef<f64> p,
                                MutArrayRef<f64> out_y,
                                Allocator* alloc = nullptr);

enum class CopulaFamily : u8 {
    Gaussian = 0,
    T = 1,
    Clayton = 2,
    Frank = 3,
    Gumbel = 4,
};

[[nodiscard]] Error copula_pdf_batch(CopulaFamily fam, MatRef<f64> u,
                                     ArrayRef<f64> param, f64 df,
                                     MutArrayRef<f64> out_y,
                                     Allocator* alloc = nullptr);
[[nodiscard]] Error copula_cdf_batch(CopulaFamily fam, MatRef<f64> u,
                                     ArrayRef<f64> param, f64 df,
                                     usize max_evals, f64 tol,
                                     MutArrayRef<f64> out_y,
                                     Allocator* alloc = nullptr);

[[nodiscard]] Error sample_discrete_indices(usize n, usize k, bool with_replacement,
                                            ArrayRef<f64> weights, RngStreams rng,
                                            MutArrayRef<i32> out_idx0,
                                            Allocator* alloc = nullptr);
[[nodiscard]] i64 combnk_count(usize n, usize k) noexcept;
[[nodiscard]] Error combnk_matrix(ArrayRef<f64> items, usize k,
                                  MutMatRef<f64> out_cm,
                                  Allocator* alloc = nullptr);

enum class CvPartitionKind : u8 {
    Holdout = 0,
    KFold = 1,
    LeaveOut = 2,
    Resubstitution = 3,
};

[[nodiscard]] Error cvpartition_assign(ArrayRef<i32> group_ids_0based,
                                       usize n_groups, CvPartitionKind kind,
                                       f64 param, RngStreams rng,
                                       MutArrayRef<i32> out_fold_ids,
                                       usize& out_num_test_sets,
                                       Array<usize>& out_train_sizes,
                                       Array<usize>& out_test_sizes,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Error cvpartition_repartition(ArrayRef<i32> old_fold_ids,
                                            CvPartitionKind kind,
                                            usize num_test_sets, RngStreams rng,
                                            MutArrayRef<i32> new_fold_ids,
                                            Allocator* alloc = nullptr);
void cvpartition_mask_1based(ArrayRef<i32> fold_ids, CvPartitionKind kind,
                             bool is_test, i32 fold_1based,
                             MutArrayRef<u8> out_mask) noexcept;
[[nodiscard]] Error bootci_interval(i32 kind, ArrayRef<f64> boot_vals,
                                    f64 theta_hat, ArrayRef<f64> jack_vals,
                                    f64 alpha, f64& out_lo, f64& out_hi,
                                    Allocator* alloc = nullptr);

enum class LhsCriterion : u8 { None = 0, Maximin = 1, Correlation = 2 };

[[nodiscard]] Error lhs_design(usize n, usize p, bool smooth,
                               LhsCriterion criterion, usize iterations,
                               RngStreams rng, MutMatRef<f64> out_cm,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error lhs_norm(MatRef<f64> mvn_samples, ArrayRef<f64> mu,
                             MatRef<f64> sigma, bool smooth, RngStreams rng,
                             MutMatRef<f64> out_cm, Allocator* alloc = nullptr);

struct FcmOptions {
    f64 expo = 2.0;
    i32 max_iter = 100;
    f64 min_impro = 1e-5;
};

struct FcmResult {
    Array<f64> centers; // cluster_n x dim column-major
    Array<f64> u;       // cluster_n x data_n column-major
    Array<f64> obj_fcn; // <= max_iter objective values
    usize cluster_n = 0;
    usize data_n = 0;
    usize dim = 0;

    FcmResult() noexcept = default;
    explicit FcmResult(Allocator* alloc) noexcept
        : centers(alloc), u(alloc), obj_fcn(alloc) {}

    [[nodiscard]] MatRef<f64> centers_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(centers.as_ref(), cluster_n, dim);
    }

    [[nodiscard]] MatRef<f64> u_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(u.as_ref(), cluster_n, data_n);
    }
};

/// Fuzzy C-Means clustering on `data_n x dim` column-major `data`.
[[nodiscard]] Result<FcmResult> fcm(MatRef<f64> data, usize cluster_n,
                                    const FcmOptions& opts = {}, RngStreams rng = {},
                                    Allocator* alloc = nullptr);

// ============================================================================
// ADF Test, Nonlinear/Linear Regression, MLE & Descriptive/Cluster Kernels
// ============================================================================

struct AdfTestResult {
    bool h = false;
    f64 p = 1.0;
    f64 stat = 0.0;
    f64 cval = 0.0;
};

[[nodiscard]] Result<AdfTestResult> adftest_1d(ArrayRef<f64> y_raw, i32 model,
                                               usize lags, f64 alpha,
                                               Allocator* alloc = nullptr);

[[nodiscard]] Error nlinfit_lm(
    ArrayRef<f64> y, ArrayRef<f64> beta0,
    FunctionRef<void(ArrayRef<f64>, MutArrayRef<f64>)> eval_model,
    MutArrayRef<f64> out_beta, MutArrayRef<f64> out_resid,
    MutMatRef<f64> out_j, MutMatRef<f64> out_covb, f64& out_mse,
    Allocator* alloc = nullptr);
[[nodiscard]] Error nlparci_compute(ArrayRef<f64> beta, ArrayRef<f64> resid,
                                    MatRef<f64> j_or_cov, bool is_cov,
                                    f64 alpha, MutMatRef<f64> out_ci,
                                    Allocator* alloc = nullptr);
[[nodiscard]] Error nlpredci_delta(MatRef<f64> j_fit, MatRef<f64> j_query,
                                   ArrayRef<f64> resid, f64 alpha,
                                   MutArrayRef<f64> out_delta,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error nlpredci_delta_ex(MatRef<f64> j_or_cov, bool is_cov,
                                      MatRef<f64> j_query, ArrayRef<f64> resid,
                                      f64 alpha, bool obs_pred, bool simultaneous,
                                      MutArrayRef<f64> out_delta,
                                      Allocator* alloc = nullptr);

struct FitLmOut {
    Array<f64> beta;
    Array<f64> se;
    Array<f64> tstat;
    Array<f64> pval;
    Array<f64> fitted;
    Array<f64> resid;
    f64 mse = 0.0;
    f64 dfe = 0.0;
    f64 r2_ord = 0.0;
    f64 r2_adj = 0.0;

    FitLmOut() noexcept = default;
    explicit FitLmOut(Allocator* a) noexcept
        : beta(a), se(a), tstat(a), pval(a), fitted(a), resid(a) {}
};

[[nodiscard]] Result<FitLmOut> fitlm_ols(MatRef<f64> x_no_intercept,
                                         ArrayRef<f64> y,
                                         Allocator* alloc = nullptr);
void predict_linear_batch(MatRef<f64> x, ArrayRef<f64> beta_with_intercept,
                          MutArrayRef<f64> out_y) noexcept;

[[nodiscard]] Error mle_nelder_mead(ArrayRef<f64> p0, ArrayRef<f64> lb,
                                    ArrayRef<f64> ub,
                                    FunctionRef<f64(ArrayRef<f64>)> eval_nll,
                                    f64 alpha, MutArrayRef<f64> out_phat,
                                    MutMatRef<f64> out_pci, bool compute_ci,
                                    Allocator* alloc = nullptr);

[[nodiscard]] f64 complex_variance_1d(ArrayRef<c64> slice, i32 norm_flag,
                                      bool omit_nan) noexcept;
[[nodiscard]] f64 complex_variance_mean_1d(ArrayRef<c64> slice, i32 norm_flag,
                                           bool omit_nan, c64* out_mean = nullptr) noexcept;
[[nodiscard]] f32 complex_variance_mean_1d_c32(ArrayRef<c32> slice, i32 norm_flag,
                                               bool omit_nan, c32* out_mean = nullptr) noexcept;
[[nodiscard]] c64 complex_median_1d(ArrayRef<c64> slice,
                                    Allocator* alloc = nullptr) noexcept;
[[nodiscard]] Error quantile_1d(ArrayRef<f64> slice, ArrayRef<f64> probs,
                                i32 method, MutArrayRef<f64> out_q,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error mode_1d(ArrayRef<f64> slice, f64& out_val, f64& out_freq,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error corr_weighted_matrix(MatRef<f64> x, MatRef<f64> y,
                                         bool same_xy, ArrayRef<f64> weights,
                                         i32 kind, i32 rows_mode,
                                         MutMatRef<f64> out_r,
                                         MutMatRef<f64> out_p = {},
                                         i32 tail = 0,
                                         Allocator* alloc = nullptr);
[[nodiscard]] Error autocorr_1d(ArrayRef<f64> y, usize k_lags,
                                MutArrayRef<f64> out_acf,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error crosscorr_1d(ArrayRef<f64> y1, ArrayRef<f64> y2,
                                 usize k_lags, MutArrayRef<f64> out_ccf,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error parcorr_1d(ArrayRef<f64> y, usize k_lags,
                               MutArrayRef<f64> out_pacf,
                               Allocator* alloc = nullptr);
[[nodiscard]] f64 moments_skewness_1d(ArrayRef<f64> slice, i32 norm_flag,
                                      Allocator* alloc = nullptr);
[[nodiscard]] f64 moments_kurtosis_1d(ArrayRef<f64> slice, i32 norm_flag,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Error normalize_1d(ArrayRef<f64> src, i32 method, f64 param1,
                                 f64 param2, MutArrayRef<f64> dst, f64& out_c,
                                 f64& out_s, Allocator* alloc = nullptr);
[[nodiscard]] Error normalize_1d_f32(ArrayRef<f32> src, i32 method, f64 param1,
                                     f64 param2, MutArrayRef<f32> dst, f32& out_c,
                                     f32& out_s, Allocator* alloc = nullptr);
[[nodiscard]] Error rmse_1d(ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> w,
                            bool omit_nan, f64& out_err) noexcept;
[[nodiscard]] Error mape_1d(ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> w,
                            bool omit_nan, bool omit_zero,
                            f64& out_err) noexcept;
[[nodiscard]] Error nan_cov_matrix(MatRef<f64> x, i32 norm_flag,
                                   MutMatRef<f64> out_cov,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error nan_cov_matrix_pairwise(MatRef<f64> mat, i32 norm_flag,
                                            MutMatRef<f64> out_cov) noexcept;
[[nodiscard]] Error cov_matrix_f32(MatRef<f32> x, i32 norm_flag, bool omit_rows,
                                   MutMatRef<f32> out_cov,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error cov_matrix_f64(MatRef<f64> x, i32 norm_flag, bool omit_rows,
                                   MutMatRef<f64> out_cov,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error complex_cov_matrix_c32(MatRef<c32> x, i32 norm_flag, bool omit_rows,
                                           MutMatRef<c32> out_cov,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Error complex_cov_matrix_c64(MatRef<c64> x, i32 norm_flag, bool omit_rows,
                                           MutMatRef<c64> out_cov,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Error corrcoef_matrix_f32(MatRef<f32> x, bool omit_rows,
                                        MutMatRef<f32> out_r,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Error corrcoef_matrix_f64(MatRef<f64> x, bool omit_rows,
                                        MutMatRef<f64> out_r,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Error kruskal_group_stats(
    ArrayRef<f64> y, ArrayRef<f64> g, MutArrayRef<f64> out_gnames,
    MutArrayRef<usize> out_counts, MutArrayRef<f64> out_mean_ranks,
    usize& out_k, f64& out_sumt, Allocator* alloc = nullptr);
void dummyvar_from_indices(ArrayRef<i32> group_1based, usize k_cols,
                           MutMatRef<f64> out_cm) noexcept;
[[nodiscard]] Error filter_nan_rows(ArrayRef<f64> y, MatRef<f64> x,
                                    Array<f64>& out_y, Array<f64>& out_x,
                                    Allocator* alloc = nullptr);
[[nodiscard]] Error kmeans_pp_init(MatRef<f64> x_row_major, i32 k,
                                   RngStreams rng,
                                   MutArrayRef<f64> out_centers_row_major,
                                   Allocator* alloc = nullptr);

// ── Remaining drivers & helpers eliminating adapter loops ─────────────────────
[[nodiscard]] Error anova1_from_arrays(
    ArrayRef<f64> y, ArrayRef<f64> g, Anova1Result& out_res,
    Array<f64>* out_gnames = nullptr, Array<f64>* out_counts = nullptr,
    Array<f64>* out_means = nullptr, f64* out_s_pooled = nullptr,
    Allocator* alloc = nullptr);

struct Anova2RepResult {
    f64 p_cols = 0.0;
    f64 p_rows = 0.0;
    f64 p_inter = 0.0;
    f64 f_cols = 0.0;
    f64 f_rows = 0.0;
    f64 f_inter = 0.0;
    f64 df_cols = 0.0;
    f64 df_rows = 0.0;
    f64 df_inter = 0.0;
    f64 df_err = 0.0;
    f64 ss_cols = 0.0;
    f64 ss_rows = 0.0;
    f64 ss_inter = 0.0;
    f64 ss_err = 0.0;
};

[[nodiscard]] Error anova2_replicated_compute(
    MatRef<f64> y, usize reps, Anova2RepResult& out_res,
    Array<f64>* out_row_means = nullptr, Array<f64>* out_col_means = nullptr,
    Allocator* alloc = nullptr);

void stack_cols_with_group(MatRef<f64> x, MutArrayRef<f64> out_y,
                           MutArrayRef<f64> out_g) noexcept;

void prepend_ones_col(MatRef<f64> x, MutArrayRef<f64> out_x_aug) noexcept;

[[nodiscard]] Error chi2gof_auto_bin_and_test(
    ArrayRef<f64> x, ArrayRef<f64> edges_in, bool has_edges,
    ArrayRef<f64> ctrs_in, bool has_ctrs, i32 nbins, f64 emin,
    Array<f64>& out_O, Array<f64>& out_E, Array<f64>& out_edges,
    f64& out_chi2, f64& out_mean, f64& out_sd, Allocator* alloc = nullptr,
    ArrayRef<f64> expected_in = {});

void chi2gof_default_edges(f64 x0, f64 xK, usize k_bins,
                           MutArrayRef<f64> out_edges) noexcept;

[[nodiscard]] f64 digamma_f64(f64 z) noexcept;

void fill_fd_avar2(f64* p, f64 p0, f64 p1, f64 nL,
                   FunctionRef<f64(f64, f64)> eval_nL) noexcept;

void fill_fd_avar3(f64* p, f64 p0, f64 p1, f64 p2, f64 nL,
                   FunctionRef<f64(f64, f64, f64)> eval_nL) noexcept;

void normlike_fisher_avar(f64 mu, f64 sigma, ArrayRef<f64> x,
                          ArrayRef<f64> cens, ArrayRef<f64> freq,
                          f64* out_avar_2x2) noexcept;

[[nodiscard]] Error runstest_ud_signs(ArrayRef<f64> x, Array<f64>& out_signs,
                                      Allocator* alloc = nullptr);

[[nodiscard]] Error mode_ties_1d(ArrayRef<f64> x, usize stride, usize n,
                                 Array<f64>& out_tied,
                                 Allocator* alloc = nullptr);

void doubles_to_i32s(ArrayRef<f64> src, MutArrayRef<i32> dst) noexcept;

[[nodiscard]] Error sorted_unique_finite(ArrayRef<f64> x, Array<f64>& out_uniq,
                                         Allocator* alloc = nullptr);

[[nodiscard]] Error grpstats_matrix(MatRef<f64> x, ArrayRef<f64> g,
                                    ArrayRef<i32> agg_codes,
                                    Array<Array<f64>>& out_mats,
                                    Allocator* alloc = nullptr);

[[nodiscard]] Error bootstrp_run(
    RngStreams rng, ArrayRef<f64> x, usize rows, usize cols, usize nboot,
    FunctionRef<bool(ArrayRef<f64>, usize, usize, Array<f64>&)> eval_fn,
    Array<f64>& out_colmajor, usize& out_k, Allocator* alloc = nullptr,
    Array<f64>* out_bootsam_cm = nullptr);

[[nodiscard]] Error jackknife_run(
    ArrayRef<f64> x, usize rows, usize cols,
    FunctionRef<bool(ArrayRef<f64>, usize, usize, Array<f64>&)> eval_fn,
    Array<f64>& out_colmajor, usize& out_k, Allocator* alloc = nullptr);

[[nodiscard]] Error crossval_run(
    ArrayRef<f64> x, usize rows, usize xcols, ArrayRef<f64> y, usize ycols,
    usize k_folds,
    FunctionRef<f64(ArrayRef<f64>, usize, ArrayRef<f64>,
                    ArrayRef<f64>, usize, ArrayRef<f64>)> eval_fn,
    f64& out_mean_loss, Allocator* alloc = nullptr);

[[nodiscard]] Error fillmissing_knn_run(
    ArrayRef<f64> in_re, ArrayRef<f64> in_im, bool is_complex,
    usize rows, usize cols, bool along2, usize k_nn, i32 dist_mode,
    FunctionRef<f64(ArrayRef<f64>, ArrayRef<f64>, ArrayRef<u8>)> custom_dist,
    MutArrayRef<f64> out_re, MutArrayRef<f64> out_im,
    ArrayRef<u8> miss_in, MutArrayRef<u8> out_filled,
    Allocator* alloc = nullptr);

[[nodiscard]] Error fillmissing_series_run(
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
    MutArrayRef<u8> out_filled, Allocator* alloc = nullptr);

// ============================================================================
// Histogram Auto-Binning, Normalization, Discretize & Histc
// ============================================================================

/// Returns true if `x` is empty or non-decreasing without NaNs (`x[i] >= x[i - 1]`).
[[nodiscard]] bool is_nondecreasing(ArrayRef<f64> x) noexcept;

enum class HistBinMethod : u8 {
    Auto = 0,
    Scott,
    Fd,
    Integers,
    Sturges,
    Sqrt,
};

enum class HistNorm : u8 {
    Count = 0,
    Probability,
    CountDensity,
    Pdf,
    CumCount,
    Cdf,
};

struct HistBinSpec {
    HistBinMethod method = HistBinMethod::Auto;
    bool has_num_bins = false;
    f64 num_bins = 0.0;
    bool has_bin_width = false;
    f64 bin_width = 0.0;
    bool has_bin_limits = false;
    f64 lim_lo = 0.0;
    f64 lim_hi = 0.0;
};

/// Automatic histogram edge selection matching the reference binpicker / integer rules.
[[nodiscard]] Array<f64> hist_auto_edges(ArrayRef<f64> x, const HistBinSpec& spec,
                                         Allocator* alloc = nullptr);

/// Single-pass 1-D histogram count with optional 1-based bin indices (`0.0` out-of-range/NaN) and normalization.
[[nodiscard]] Error histcounts_1d(ArrayRef<f64> x, ArrayRef<f64> edges, HistNorm norm,
                                  MutArrayRef<f64> out_counts,
                                  MutArrayRef<f64> out_bin_1based = {}) noexcept;

/// 1-D discretization assigning 1-based bin index (`NaN` for out-of-range/NaN elements).
[[nodiscard]] Error discretize_1d(ArrayRef<f64> x, ArrayRef<f64> edges,
                                  MutArrayRef<f64> out_bins_1based) noexcept;

/// Legacy 1-D `histc` (`n_edges` bins where exact right endpoint lands in `n_edges - 1`).
[[nodiscard]] Error histc_1d(ArrayRef<f64> x, ArrayRef<f64> edges,
                             MutArrayRef<f64> out_counts,
                             MutArrayRef<f64> out_bin_1based = {}) noexcept;

/// Legacy 2-D `histc` along `dim == 1` (`n_edges x cols`) or `dim == 2` (`rows x n_edges`).
[[nodiscard]] Error histc_2d(MatRef<f64> x, ArrayRef<f64> edges, i32 dim,
                             MutMatRef<f64> out_counts,
                             MutArrayRef<f64> out_bin_1based = {}) noexcept;

/// General N-D strided `histc` (`outer * dim_len * inner` -> `outer * n_edges * inner`).
[[nodiscard]] Error histc_strided(ArrayRef<f64> x, ArrayRef<f64> edges,
                                  usize outer, usize dim_len, usize inner,
                                  MutArrayRef<f64> out_counts,
                                  MutArrayRef<f64> out_bin_1based = {}) noexcept;

/// 1-D discretization with selectable boundary inclusion (`included_right == true` uses `(e_k, e_{k+1}]`).
[[nodiscard]] Error discretize_1d_ex(ArrayRef<f64> x, ArrayRef<f64> edges,
                                     bool included_right,
                                     MutArrayRef<f64> out_bins_1based) noexcept;

/// Automatic bin edges for `discretize(x, n_bins)`.
[[nodiscard]] Array<f64> discretize_auto_edges(ArrayRef<f64> x, usize n_bins,
                                               Allocator* alloc = nullptr);

/// Map 1-based bin indices (`NaN` stays `NaN`) to explicit `values`.
[[nodiscard]] Error discretize_values_f64(ArrayRef<f64> bins_1based,
                                          ArrayRef<f64> values,
                                          MutArrayRef<f64> out) noexcept;

/// Specification for automatic 2-D bivariate histogram bin estimation.
struct Hist2BinSpec {
    HistBinMethod x_method = HistBinMethod::Auto;
    HistBinMethod y_method = HistBinMethod::Auto;
    bool has_num_bins = false;
    f64 num_bins_x = 0.0;
    f64 num_bins_y = 0.0;
    bool has_bin_width = false;
    f64 bin_width_x = 0.0;
    f64 bin_width_y = 0.0;
    bool has_x_limits = false;
    f64 x_lim_lo = 0.0;
    f64 x_lim_hi = 0.0;
    bool has_y_limits = false;
    f64 y_lim_lo = 0.0;
    f64 y_lim_hi = 0.0;
};

/// Compute automatic 2-D bin edges for `(x, y)` given `spec`.
[[nodiscard]] Error histcounts2_auto_edges(ArrayRef<f64> x, ArrayRef<f64> y,
                                           const Hist2BinSpec& spec,
                                           Array<f64>& out_xedges,
                                           Array<f64>& out_yedges,
                                           Allocator* alloc = nullptr);

/// 2-D bivariate histogram count (`nx x ny`) with normalization and optional 1-based bin indices.
[[nodiscard]] Error histcounts2_2d(ArrayRef<f64> x, ArrayRef<f64> y,
                                   ArrayRef<f64> xedges, ArrayRef<f64> yedges,
                                   HistNorm norm,
                                   MutMatRef<f64> out_counts,
                                   MutArrayRef<f64> out_binx_1based = {},
                                   MutArrayRef<f64> out_biny_1based = {}) noexcept;

// ============================================================================
// Group & Accumarray Kernels
// ============================================================================

enum class AccumOp : u8 { Sum = 0, Mean, Prod, Max, Min, Any, All };
enum class AccumError : u8 { Ok = 0, SubRange, SubNotInteger, SubOutOfBounds, SizeRank };

[[nodiscard]] AccumError accum_resolve_shape(MatRef<f64> subs, ArrayRef<usize> user_shape,
                                             Array<usize>& out_shape) noexcept;

[[nodiscard]] AccumError accumarray_f64(MatRef<f64> subs, ArrayRef<f64> vals,
                                        bool val_is_scalar, f64 scalar_val,
                                        ArrayRef<usize> shape, AccumOp op,
                                        f64 fill_val, MutArrayRef<f64> out,
                                        Allocator* scratch_alloc = nullptr);

[[nodiscard]] AccumError accumarray_c64(MatRef<f64> subs, ArrayRef<c64> vals,
                                        bool val_is_scalar, c64 scalar_val,
                                        ArrayRef<usize> shape, AccumOp op,
                                        c64 fill_val, MutArrayRef<c64> out,
                                        Allocator* scratch_alloc = nullptr);

struct AccumBucketsResult {
    usize total_cells = 0;
    Array<usize> counts;
    Array<usize> offsets;
    Array<f64> ordered;
    AccumBucketsResult() noexcept = default;
    explicit AccumBucketsResult(Allocator* alloc) noexcept
        : counts(alloc), offsets(alloc), ordered(alloc) {}
};

[[nodiscard]] AccumError accum_group_buckets_f64(MatRef<f64> subs, ArrayRef<f64> vals,
                                                 bool val_is_scalar, f64 scalar_val,
                                                 ArrayRef<usize> shape,
                                                 AccumBucketsResult& out,
                                                 Allocator* scratch_alloc = nullptr);

void group_assign_f64(ArrayRef<f64> g, Array<usize>& out_groups_1based,
                      Array<f64>& out_unique, Allocator* alloc = nullptr);

void group_assign_multi_f64(MatRef<f64> cols_mat, Array<usize>& out_groups_1based,
                            Array<f64>& out_unique_colmajor, usize& out_n_unique,
                            Allocator* alloc = nullptr);

void group_assign_str(ArrayRef<String> g, Array<usize>& out_groups_1based,
                      Array<String>& out_unique, Allocator* alloc = nullptr);

struct GroupBucketsResult {
    Array<f64> unique_vals;
    Array<Array<usize>> buckets;
    bool have_nan = false;
    GroupBucketsResult() noexcept = default;
    explicit GroupBucketsResult(Allocator* alloc) noexcept
        : unique_vals(alloc), buckets(alloc) {}
};

[[nodiscard]] GroupBucketsResult group_buckets_f64(ArrayRef<f64> g, Allocator* alloc = nullptr);

struct SplitapplyBucketsResult {
    Array<i32> gids;
    Array<Array<usize>> buckets;
    SplitapplyBucketsResult() noexcept = default;
    explicit SplitapplyBucketsResult(Allocator* alloc) noexcept
        : gids(alloc), buckets(alloc) {}
};

[[nodiscard]] SplitapplyBucketsResult splitapply_buckets_f64(ArrayRef<f64> g, Allocator* alloc = nullptr);

void gather_rows_f64(MatRef<f64> src, ArrayRef<usize> row_indices, MutMatRef<f64> dst) noexcept;
void gather_col_rows_f64(MatRef<f64> src, usize col, ArrayRef<usize> row_indices,
                         MutArrayRef<f64> dst) noexcept;
void scatter_col_rows_f64(ArrayRef<f64> vals, ArrayRef<usize> row_indices, usize col,
                          MutMatRef<f64> dst) noexcept;
void scatter_col_scalar_f64(f64 val, ArrayRef<usize> row_indices, usize col,
                            MutMatRef<f64> dst) noexcept;
void gather_vec_f64(ArrayRef<f64> src, ArrayRef<usize> indices, MutArrayRef<f64> dst) noexcept;
void vec2ind_f64(MatRef<f64> x, MutArrayRef<f64> out) noexcept;

struct GroupCountsResult {
    Array<f64> counts;
    Array<f64> groups;
    Array<f64> percents;
    GroupCountsResult() noexcept = default;
    explicit GroupCountsResult(Allocator* alloc) noexcept
        : counts(alloc), groups(alloc), percents(alloc) {}
};

struct GroupCountsStrResult {
    Array<f64> counts;
    Array<String> groups;
    Array<f64> percents;
    GroupCountsStrResult() noexcept = default;
    explicit GroupCountsStrResult(Allocator* alloc) noexcept
        : counts(alloc), groups(alloc), percents(alloc) {}
};

[[nodiscard]] GroupCountsResult groupcounts_f64(ArrayRef<f64> g, Allocator* alloc = nullptr);
[[nodiscard]] GroupCountsStrResult groupcounts_str(ArrayRef<String> g, Allocator* alloc = nullptr);

enum class GroupSummaryOp : u8 {
    Sum = 0,
    Mean,
    Median,
    Max,
    Min,
    Std,
    Var,
    NumUnique,
    Nnz,
    Mode,
    All,
    Any,
};

struct GroupSummaryResult {
    Array<f64> values;
    usize n_groups = 0;
    usize n_cols = 0;
    Array<f64> groups;
    Array<f64> counts;
    GroupSummaryResult() noexcept = default;
    explicit GroupSummaryResult(Allocator* alloc) noexcept
        : values(alloc), groups(alloc), counts(alloc) {}
};

[[nodiscard]] Result<GroupSummaryResult> groupsummary_f64(MatRef<f64> a, ArrayRef<f64> g,
                                                          GroupSummaryOp op,
                                                          Allocator* alloc = nullptr);

enum class GroupTransformOp : u8 { ZScore = 0, Norm, MeanCenter, Rescale, MeanFill, LinearFill };

[[nodiscard]] Error grouptransform_f64(MatRef<f64> a, ArrayRef<f64> g, GroupTransformOp op,
                                       MutMatRef<f64> out, Allocator* scratch_alloc = nullptr);

// ============================================================================
// Elementwise & Row-wise Set Operations
// ============================================================================

[[nodiscard]] Array<f64> unique_f64(ArrayRef<f64> x, bool stable, Allocator* alloc = nullptr);

struct UniqueIndexedF64 {
    Array<f64> values;
    Array<f64> ia_1based;
    Array<f64> ic_1based;
    UniqueIndexedF64() noexcept = default;
    explicit UniqueIndexedF64(Allocator* alloc) noexcept
        : values(alloc), ia_1based(alloc), ic_1based(alloc) {}
};

[[nodiscard]] UniqueIndexedF64 unique_indexed_f64(ArrayRef<f64> x, bool stable, bool last,
                                                  Allocator* alloc = nullptr);

struct UniqueIndexedC64 {
    Array<c64> values;
    Array<f64> ia_1based;
    Array<f64> ic_1based;
    UniqueIndexedC64() noexcept = default;
    explicit UniqueIndexedC64(Allocator* alloc) noexcept
        : values(alloc), ia_1based(alloc), ic_1based(alloc) {}
};

[[nodiscard]] UniqueIndexedC64 unique_indexed_c64(ArrayRef<c64> x, bool stable, bool last,
                                                  Allocator* alloc = nullptr);

struct UniqueIndexedStr {
    Array<String> values;
    Array<f64> ia_1based;
    Array<f64> ic_1based;
    UniqueIndexedStr() noexcept = default;
    explicit UniqueIndexedStr(Allocator* alloc) noexcept
        : values(alloc), ia_1based(alloc), ic_1based(alloc) {}
};

[[nodiscard]] UniqueIndexedStr unique_indexed_str(ArrayRef<String> x, bool stable, bool last,
                                                  Allocator* alloc = nullptr);

enum class BinarySetOp : u8 { Union = 0, Intersect, Diff, Xor };

void ismember_f64(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<u8> out_tf,
                  MutArrayRef<f64> out_loc_1based = {}, Allocator* scratch_alloc = nullptr);

void ismember_c64(ArrayRef<c64> a, ArrayRef<c64> b, MutArrayRef<u8> out_tf,
                  MutArrayRef<f64> out_loc_1based = {}, Allocator* scratch_alloc = nullptr);

void ismember_str(ArrayRef<String> a, ArrayRef<String> b, MutArrayRef<u8> out_tf,
                  MutArrayRef<f64> out_loc_1based = {}, Allocator* scratch_alloc = nullptr);

[[nodiscard]] Array<f64> set_op_f64(ArrayRef<f64> a, ArrayRef<f64> b, BinarySetOp op,
                                    bool stable, Allocator* alloc = nullptr);

[[nodiscard]] Array<c64> set_op_c64(ArrayRef<c64> a, ArrayRef<c64> b, BinarySetOp op,
                                    bool stable, Allocator* alloc = nullptr);

[[nodiscard]] Array<String> set_op_str(ArrayRef<String> a, ArrayRef<String> b, BinarySetOp op,
                                       bool stable, Allocator* alloc = nullptr);

struct SetOpIndices {
    Array<f64> ia_1based;
    Array<f64> ib_1based;
    SetOpIndices() noexcept = default;
    explicit SetOpIndices(Allocator* alloc) noexcept
        : ia_1based(alloc), ib_1based(alloc) {}
};

[[nodiscard]] SetOpIndices set_op_indices_f64(BinarySetOp op, ArrayRef<f64> a, ArrayRef<f64> b,
                                              ArrayRef<f64> result, bool want_ib,
                                              Allocator* alloc = nullptr);

[[nodiscard]] SetOpIndices set_op_indices_c64(BinarySetOp op, ArrayRef<c64> a, ArrayRef<c64> b,
                                              ArrayRef<c64> result, bool want_ib,
                                              Allocator* alloc = nullptr);

[[nodiscard]] SetOpIndices set_op_indices_str(BinarySetOp op, ArrayRef<String> a, ArrayRef<String> b,
                                              ArrayRef<String> result, bool want_ib,
                                              Allocator* alloc = nullptr);

struct UniqueRowsResult {
    Array<f64> rows_colmajor;
    usize out_rows = 0;
    usize cols = 0;
    Array<f64> ia_1based;
    Array<f64> ic_1based;
    UniqueRowsResult() noexcept = default;
    explicit UniqueRowsResult(Allocator* alloc) noexcept
        : rows_colmajor(alloc), ia_1based(alloc), ic_1based(alloc) {}
};

[[nodiscard]] UniqueRowsResult unique_rows_f64(MatRef<f64> x, bool stable, bool last,
                                               bool want_indices, Allocator* alloc = nullptr);

void ismember_rows_f64(MatRef<f64> a, MatRef<f64> b, MutArrayRef<u8> out_tf,
                       MutArrayRef<f64> out_loc_1based = {}, Allocator* scratch_alloc = nullptr);

struct SetOpRowsResult {
    Array<f64> rows_colmajor;
    usize out_rows = 0;
    usize cols = 0;
    Array<f64> ia_1based;
    Array<f64> ib_1based;
    SetOpRowsResult() noexcept = default;
    explicit SetOpRowsResult(Allocator* alloc) noexcept
        : rows_colmajor(alloc), ia_1based(alloc), ib_1based(alloc) {}
};

[[nodiscard]] SetOpRowsResult set_op_rows_f64(MatRef<f64> a, MatRef<f64> b, BinarySetOp op,
                                                bool want_indices, Allocator* alloc = nullptr);

[[nodiscard]] bool allunique_f64(ArrayRef<f64> x, Allocator* scratch_alloc = nullptr);
[[nodiscard]] usize numunique_f64(ArrayRef<f64> x, Allocator* scratch_alloc = nullptr);
[[nodiscard]] bool allunique_c64(ArrayRef<c64> x, Allocator* scratch_alloc = nullptr);
[[nodiscard]] usize numunique_c64(ArrayRef<c64> x, Allocator* scratch_alloc = nullptr);
[[nodiscard]] bool allunique_str(ArrayRef<String> x, Allocator* scratch_alloc = nullptr);
[[nodiscard]] usize numunique_str(ArrayRef<String> x, Allocator* scratch_alloc = nullptr);
void ismembertol_f64(ArrayRef<f64> a, ArrayRef<f64> s, f64 tol, MutArrayRef<u8> out_tf,
                     MutArrayRef<f64> out_loc_1based = {}) noexcept;
[[nodiscard]] Array<f64> uniquetol_f64(ArrayRef<f64> x, f64 tol, Allocator* alloc = nullptr);
[[nodiscard]] UniqueIndexedF64 uniquetol_indexed_f64(ArrayRef<f64> x, f64 tol,
                                                     Allocator* alloc = nullptr);

struct TolSetOptions {
    bool by_rows = false;
    bool has_data_scale = false;
    ArrayRef<f64> data_scale{};
    bool output_all_indices = false;
};

struct IsmemberTolResult {
    Array<u8> tf;
    Array<f64> loc_1based;
    Array<usize> all_offsets;
    Array<f64> all_indices_1based;
    IsmemberTolResult() noexcept = default;
    explicit IsmemberTolResult(Allocator* alloc) noexcept
        : tf(alloc), loc_1based(alloc), all_offsets(alloc), all_indices_1based(alloc) {}
};

struct UniqueTolResult {
    Array<f64> values;
    usize out_count = 0;
    usize cols = 1;
    Array<f64> ia_1based;
    Array<usize> all_offsets;
    Array<f64> all_ia_1based;
    Array<f64> ic_1based;
    UniqueTolResult() noexcept = default;
    explicit UniqueTolResult(Allocator* alloc) noexcept
        : values(alloc), ia_1based(alloc), all_offsets(alloc), all_ia_1based(alloc), ic_1based(alloc) {}
};

[[nodiscard]] IsmemberTolResult ismembertol_opts_f64(ArrayRef<f64> a, usize a_rows, usize a_cols,
                                                     ArrayRef<f64> b, usize b_rows, usize b_cols,
                                                     f64 tol, const TolSetOptions& opts,
                                                     bool want_loc, Allocator* alloc = nullptr);

[[nodiscard]] UniqueTolResult uniquetol_opts_f64(ArrayRef<f64> x, usize rows, usize cols,
                                                 f64 tol, const TolSetOptions& opts,
                                                 bool want_ia, bool want_ic,
                                                 Allocator* alloc = nullptr);

Error fillmissing_index_plan(usize rows, usize cols, bool along2, ArrayRef<u8> miss_in,
                             i32 method_code, i32 end_mode, ArrayRef<f64> sample_pts, f64 max_gap,
                             MutArrayRef<i64> out_src_lin, MutArrayRef<u8> out_fill_kind,
                             Allocator* alloc = nullptr);

} // namespace stem::stats
