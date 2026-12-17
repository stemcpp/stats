#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/string.h>
#include <stem/stats.h>

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        keel::eprintln("FAIL: %s", msg);
        ++g_failures;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* msg) {
    if (keel::abs(got - expected) > tol || keel::is_nan(got)) {
        keel::eprintln("FAIL: %s (got %.15g, expected %.15g, tol %.15g)", msg, got, expected, tol);
        ++g_failures;
    }
}

void print_vec(const char* key, keel::ArrayRef<keel::f64> vals) {
    keel::print("%s=", key);
    for (keel::usize i = 0; i < vals.size(); ++i) {
        if (i > 0) keel::print(",");
        keel::print("%.17g", vals[i]);
    }
    keel::println("");
}

void print_val(const char* key, keel::f64 v) {
    keel::println("%s=%.17g", key, v);
}

void test_continuous_distributions() {
    // Normal
    check_near(stem::stats::norm_cdf(0.0), 0.5, 1e-15, "norm_cdf(0)");
    check_near(stem::stats::norm_inv(stem::stats::norm_cdf(1.96, 2.0, 3.0), 2.0, 3.0), 1.96, 1e-12,
               "norm roundtrip");
    auto ns = stem::stats::norm_stat(2.0, 3.0);
    check_near(ns.mean, 2.0, 1e-15, "norm mean");
    check_near(ns.var, 9.0, 1e-15, "norm var");

    // Student's t
    check_near(stem::stats::t_cdf(0.0, 5.0), 0.5, 1e-15, "t_cdf(0)");
    check_near(stem::stats::t_inv(stem::stats::t_cdf(1.5, 7.0), 7.0), 1.5, 1e-10, "t roundtrip");
    check_near(stem::stats::t_inv(0.975, keel::Limits<keel::f64>::infinity()), 1.959963984540054,
               1e-12, "t_inv inf");

    // Chi2, F, Gamma, Beta
    check_near(stem::stats::chi2_inv(stem::stats::chi2_cdf(6.5, 4.0), 4.0), 6.5, 1e-10,
               "chi2 roundtrip");
    check_near(stem::stats::f_inv(stem::stats::f_cdf(2.5, 5.0, 10.0), 5.0, 10.0), 2.5, 1e-10,
               "f roundtrip");
    check_near(stem::stats::gam_inv(stem::stats::gam_cdf(3.2, 2.5, 1.5), 2.5, 1.5), 3.2, 1e-10,
               "gam roundtrip");
    check_near(stem::stats::beta_inv(stem::stats::beta_cdf(0.4, 2.0, 5.0), 2.0, 5.0), 0.4, 1e-10,
               "beta roundtrip");

    // Exp, Weibull, Lognormal, Uniform, Rayleigh, GEV
    check_near(stem::stats::exp_inv(stem::stats::exp_cdf(2.0, 3.0), 3.0), 2.0, 1e-13,
               "exp roundtrip");
    check_near(stem::stats::wbl_inv(stem::stats::wbl_cdf(1.5, 2.0, 3.0), 2.0, 3.0), 1.5, 1e-13,
               "wbl roundtrip");
    check_near(stem::stats::logn_inv(stem::stats::logn_cdf(2.5, 0.5, 0.8), 0.5, 0.8), 2.5, 1e-12,
               "logn roundtrip");
    check_near(stem::stats::unif_inv(stem::stats::unif_cdf(3.5, 1.0, 5.0), 1.0, 5.0), 3.5, 1e-14,
               "unif roundtrip");
    check_near(stem::stats::rayl_inv(stem::stats::rayl_cdf(2.0, 1.5), 1.5), 2.0, 1e-13,
               "rayl roundtrip");
    check_near(stem::stats::gev_inv(stem::stats::gev_cdf(1.2, 0.2, 1.5, 0.5), 0.2, 1.5, 0.5), 1.2,
               1e-12, "gev roundtrip");
}

void test_discrete_and_descriptive() {
    // Poisson
    const keel::f64 pc = stem::stats::poiss_cdf(3.0, 4.0);
    check_near(stem::stats::poiss_inv(pc, 4.0), 3.0, 1e-14, "poiss roundtrip");

    // Binomial
    const keel::f64 bc = stem::stats::bino_cdf(4.0, 10.0, 0.4);
    check_near(stem::stats::bino_inv(bc, 10.0, 0.4), 4.0, 1e-14, "bino roundtrip");
    check_near(stem::stats::bino_pdf(0.0, 5.0, 0.0), 1.0, 1e-15, "bino_pdf p=0");

    // Descriptive
    const keel::f64 xs[5] = {2.0, 4.0, 4.0, 4.0, 6.0};
    check_near(stem::stats::mean(xs), 4.0, 1e-15, "mean");
    check_near(stem::stats::var(xs, true), 1.6, 1e-15, "pop var");
    check_near(stem::stats::var(xs, false), 2.0, 1e-15, "sample var");
    check_near(stem::stats::median(xs).value(), 4.0, 1e-15, "median");
    check_near(stem::stats::corrcoef(xs, xs).value(), 1.0, 1e-14, "corrcoef self");
    check(keel::is_nan(stem::stats::mean({})), "empty mean is NaN");

    keel::f64 zs[5]{};
    check(stem::stats::zscore(xs, zs).is_ok(), "zscore ok");
    check_near(zs[1], 0.0, 1e-15, "zscore center");
}

void test_distance_and_linkage() {
    using namespace keel;
    namespace st = stem::stats;

    // 4 points in 2D (col-major 4x2): (0,0), (0,1), (10,0), (10,1)
    const f64 x[8] = {0.0, 0.0, 10.0, 10.0, 0.0, 1.0, 0.0, 1.0};
    f64 d[6]{};
    check(st::pdist(MatRef<f64>(x, 4, 2), st::DistanceMetric::Euclidean, d).is_ok(), "pdist ok");
    check_near(d[0], 1.0, 1e-14, "pdist(0,1)");
    check_near(d[5], 1.0, 1e-14, "pdist(2,3)");

    f64 sq[16]{}, back[6]{};
    check(st::squareform_to_matrix(d, MutMatRef<f64>(sq, 4, 4)).is_ok(), "squareform to mat");
    check(st::squareform_to_condensed(MatRef<f64>(sq, 4, 4), back).is_ok(), "squareform back");
    for (usize i = 0; i < 6; ++i) check_near(back[i], d[i], 1e-14, "squareform roundtrip");

    // Linkage -> 2 clusters should group {0,1} and {2,3} with 0-based labels
    f64 z[3 * 3]{};
    check(st::linkage(d, 4, st::LinkageMethod::Single, MutMatRef<f64>(z, 3, 3)).is_ok(),
          "linkage ok");
    i32 labels[4]{};
    check(st::cluster_maxclust(MatRef<f64>(z, 3, 3), 2, labels).is_ok(), "cluster_maxclust ok");
    check(labels[0] == labels[1] && labels[2] == labels[3] && labels[0] != labels[2],
          "cluster separation");
    check((labels[0] == 0 || labels[0] == 1) && (labels[2] == 0 || labels[2] == 1),
          "cluster_maxclust 0-based");

    f64 dcoph[6]{};
    auto coph = st::cophenet(MatRef<f64>(z, 3, 3), d, dcoph);
    check(coph.is_ok() && coph.value() > 0.99, "cophenet high corr");

    f64 inc[3 * 4]{};
    check(st::inconsistent(MatRef<f64>(z, 3, 3), 2, MutMatRef<f64>(inc, 3, 4)).is_ok(),
          "inconsistent ok");

    // QR Mahalanobis distance on well-conditioned 4x2 points
    const f64 ref_x[8] = {0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0};
    const f64 qry[2] = {0.75, 1.0}; // mean of ref_x
    f64 md2[1]{};
    check(st::mahal_qr(MatRef<f64>(ref_x, 4, 2), MatRef<f64>(qry, 1, 2), md2).is_ok(),
          "mahal_qr ok");
    check_near(md2[0], 0.0, 1e-12, "mahal_qr at mean == 0");
}

void test_lasso_and_anova() {
    using namespace keel;
    namespace st = stem::stats;

    // LASSO recovers y = 2 + 3*x1 + 0*x2 with small lambda
    const f64 x[10] = {1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 1.0, 4.0, 3.0, 5.0};
    const f64 y[5] = {5.0, 8.0, 11.0, 14.0, 17.0};
    const f64 lam[2] = {1e-5, 100.0};
    f64 b[4]{}, interc[2]{};
    check(st::lasso(MatRef<f64>(x, 5, 2), y, lam, 1.0, MutMatRef<f64>(b, 2, 2), interc).is_ok(),
          "lasso ok");
    check_near(b[0], 3.0, 1e-3, "lasso coef 1");
    check_near(b[1], 0.0, 1e-3, "lasso coef 2");
    check_near(interc[0], 2.0, 1e-2, "lasso intercept");
    check_near(b[2], 0.0, 1e-12, "lasso large lambda shrinks to 0");
    check_near(b[3], 0.0, 1e-12, "lasso large lambda shrinks to 0");

    // One-way ANOVA + Kruskal-Wallis
    const f64 vals[9] = {1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 20.0, 21.0, 22.0};
    const usize offs[4] = {0, 3, 6, 9};
    auto a1 = st::anova1_grouped(vals, offs);
    check(a1.is_ok(), "anova1 ok");
    check(a1.value().p < 1e-4 && a1.value().f > 100.0, "anova1 detects separated groups");

    auto kw = st::kruskal_wallis(vals, offs);
    check(kw.is_ok(), "kruskal_wallis ok");
    check(kw.value().p < 0.05 && kw.value().df == 2.0, "kruskal_wallis detects separated groups");

    // Two-way ANOVA & Friedman
    const f64 m2[9] = {1.0, 2.0, 3.0, 11.0, 12.0, 13.0, 21.0, 22.0, 23.0};
    auto a2 = st::anova2(MatRef<f64>(m2, 3, 3));
    check(a2.is_ok(), "anova2 ok");
    check_near(a2.value().ss_err, 0.0, 1e-12, "anova2 additive exact");

    auto fr = st::friedman(MatRef<f64>(m2, 3, 3), 1);
    check(fr.is_ok(), "friedman ok");
    check_near(fr.value().q, 6.0, 1e-12, "friedman Q");
}

void test_regress_pca_lda_cluster_tests() {
    using namespace keel;
    namespace st = stem::stats;

    // 1. regress / lscov / ridge / glmfit / glmval
    const f64 x_ols[10] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0};
    const f64 y_ols[5] = {3.1, 4.9, 7.1, 8.9, 11.0};
    f64 beta[2]{}, bint[4]{}, r[5]{}, rint[10]{};
    auto rs = st::regress(MatRef<f64>(x_ols, 5, 2), y_ols, 0.05, beta, MutMatRef<f64>(bint, 2, 2),
                          r, MutMatRef<f64>(rint, 5, 2));
    check(rs.is_ok(), "regress ok");
    check_near(beta[0], 1.0, 0.1, "regress intercept");
    check_near(beta[1], 2.0, 0.05, "regress slope");
    check(rs.value().r2 > 0.99, "regress r2");

    f64 lx[2]{}, lstd[2]{}, lS[4]{};
    auto lmse = st::lscov(MatRef<f64>(x_ols, 5, 2), y_ols, lx, lstd, MutMatRef<f64>(lS, 2, 2));
    check(lmse.is_ok(), "lscov ok");
    check_near(lx[1], beta[1], 1e-12, "lscov matches regress");

    const f64 x1[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    const f64 kv[1] = {0.0};
    f64 rb[2]{};
    check(st::ridge(MatRef<f64>(x1, 5, 1), y_ols, kv, false, MutMatRef<f64>(rb, 2, 1)).is_ok(),
          "ridge ok");
    check_near(rb[1], beta[1], 1e-10, "ridge k=0 matches OLS");

    auto gfit = st::glmfit(MatRef<f64>(x1, 5, 1), y_ols, st::GlmDist::Normal, st::GlmLink::Identity);
    check(gfit.is_ok(), "glmfit normal ok");
    check_near(gfit.value().beta[1], beta[1], 1e-8, "glmfit normal slope");
    f64 gpred[5]{};
    check(st::glmval(gfit.value().beta.as_ref(), MatRef<f64>(x1, 5, 1), st::GlmLink::Identity,
                     gpred)
              .is_ok(),
          "glmval ok");
    check_near(gpred[2], 7.0, 0.1, "glmval pred");

    // 2. pca / pcacov / pcares / lda_classify / nearcorr
    const f64 x_pca[8] = {1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0};
    f64 coeff[4]{}, score[8]{}, latent[2]{}, tsq[4]{}, expl[2]{}, mu[2]{};
    check(st::pca(MatRef<f64>(x_pca, 4, 2), MutMatRef<f64>(coeff, 2, 2),
                  MutMatRef<f64>(score, 4, 2), latent, tsq, expl, mu)
              .is_ok(),
          "pca ok");
    check_near(expl[0], 100.0, 1e-10, "pca collinear 100% explained");
    check_near(latent[1], 0.0, 1e-12, "pca second latent 0");

    f64 res[8]{}, recon[8]{};
    check(st::pcares(MatRef<f64>(x_pca, 4, 2), 1, MutMatRef<f64>(res, 4, 2),
                     MutMatRef<f64>(recon, 4, 2))
              .is_ok(),
          "pcares ok");
    check_near(res[0], 0.0, 1e-12, "pcares 1 component exact");

    // LDA on two well-separated 2D classes
    const f64 tr[16] = {0.0, 0.2, -0.2, 0.1, 10.0, 10.2, 9.8, 10.1,
                        0.1, -0.1, 0.2, -0.2, 10.1, 9.9, 10.2, 9.8};
    const f64 grp[8] = {1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0};
    const f64 smp[4] = {0.05, 9.95, 0.0, 10.0};
    auto lda = st::lda_classify(MatRef<f64>(tr, 8, 2), grp, MatRef<f64>(smp, 2, 2),
                                st::DiscrimType::Linear);
    check(lda.is_ok(), "lda ok");
    check_near(lda.value().pred[0], 1.0, 1e-12, "lda class 1");
    check_near(lda.value().pred[1], 2.0, 1e-12, "lda class 2");
    check_near(lda.value().train_error, 0.0, 1e-12, "lda 0 train error");

    // nearcorr on non-PSD symmetric unit-diagonal matrix
    const f64 bad_corr[9] = {1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0};
    f64 nc[9]{};
    check(st::nearcorr(MatRef<f64>(bad_corr, 3, 3), {}, 1e-8, 200, MutMatRef<f64>(nc, 3, 3)).is_ok(),
          "nearcorr ok");
    check_near(nc[0], 1.0, 1e-12, "nearcorr unit diag 0");
    check_near(nc[4], 1.0, 1e-12, "nearcorr unit diag 1");
    check_near(nc[8], 1.0, 1e-12, "nearcorr unit diag 2");

    // 3. kmedoids_pam_step / dbscan / silhouette
    const f64 pts[12] = {0.0, 0.1, 0.2, 10.0, 10.1, 10.2, 0.0, 0.1, -0.1, 10.0, 10.1, 9.9};
    const i32 init_m[2] = {0, 3};
    i32 km_idx[6]{}, km_med[2]{};
    f64 km_sumd[2]{};
    auto pam = st::kmedoids_pam_step(MatRef<f64>(pts, 6, 2), init_m, 50,
                                     st::DistanceMetric::Euclidean, 2.0, km_idx, km_med, km_sumd);
    check(pam.is_ok(), "kmedoids ok");
    check(km_idx[0] == km_idx[1] && km_idx[3] == km_idx[4] && km_idx[0] != km_idx[3],
          "kmedoids separates 2 clusters");

    i32 db_lbl[6]{};
    u8 db_core[6]{};
    check(st::dbscan(MatRef<f64>(pts, 6, 2), 1.0, 2, st::DistanceMetric::Euclidean, 2.0, false,
                     db_lbl, db_core)
              .is_ok(),
          "dbscan ok");
    check(db_lbl[0] == 0 && db_lbl[2] == 0 && db_lbl[3] == 1 && db_lbl[5] == 1,
          "dbscan separates 2 clusters (0-based)");

    f64 sil[6]{};
    check(st::silhouette(MatRef<f64>(pts, 6, 2), db_lbl, st::DistanceMetric::Euclidean, 2.0, sil)
              .is_ok(),
          "silhouette ok");
    check(sil[0] > 0.9 && sil[3] > 0.9, "silhouette high for well-separated clusters");

    // 4. adtest / dwtest
    const f64 norm_samp[10] = {-1.5, -1.0, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1.0, 1.5};
    auto ad = st::adtest(norm_samp, 0.05);
    check(ad.is_ok(), "adtest ok");
    check(ad.value().h == 0 && ad.value().p > 0.05, "adtest accepts normal sample");

    auto dw = st::dwtest(MatRef<f64>(x_ols, 5, 2), r, true);
    check(dw.is_ok(), "dwtest exact ok");
    check(dw.value().dw > 0.0 && dw.value().dw < 4.0 && dw.value().p_both >= 0.0 &&
              dw.value().p_both <= 1.0,
          "dwtest valid range");
}

void test_copulas_and_mvdist() {
    namespace st = stem::stats;
    using namespace keel;
    // 1. Copulas
    const f64 u[4] = {0.25, 0.75, 0.5, 0.5}; // 2 x 2 col-major: rows (0.25, 0.5), (0.75, 0.5)
    const f64 r_id[4] = {1.0, 0.0, 0.0, 1.0};
    const f64 r_pos[4] = {1.0, 0.5, 0.5, 1.0};
    const MatRef<f64> u_mat(u, 2, 2);
    const MatRef<f64> r_id_mat(r_id, 2, 2);
    const MatRef<f64> r_pos_mat(r_pos, 2, 2);
    f64 out[2]{};

    check(st::copula_pdf_gaussian(u_mat, r_id_mat, out).is_ok(), "copula gauss id");
    check_near(out[0], 1.0, 1e-12, "copula gauss indep pdf = 1");
    check(st::copula_cdf_gaussian_2d(u_mat, 0.0, out).is_ok(), "copula gauss cdf");
    check_near(out[0], 0.125, 1e-10, "copula gauss indep cdf");
    check(st::copula_cdf_gaussian_2d(u_mat, 0.5, out).is_ok(), "copula gauss corr");
    check(out[0] > 0.125, "positive rho increases copula cdf");

    check(st::copula_pdf_t(u_mat, r_pos_mat, 5.0, out).is_ok(), "copula t pdf");
    check(out[0] > 0.0 && out[1] > 0.0, "copula t pdf positive");

    check(st::copula_cdf_clayton(u_mat, 2.0, out).is_ok(), "clayton cdf");
    check(out[0] > 0.125, "clayton positive dependence");
    check(st::copula_pdf_clayton(u_mat, 2.0, out).is_ok(), "clayton pdf");
    check(out[0] > 0.0, "clayton pdf > 0");

    check(st::copula_cdf_frank(u_mat, 3.0, out).is_ok(), "frank cdf");
    check(out[0] > 0.125, "frank positive dependence");
    check(st::copula_pdf_frank(u_mat, 3.0, out).is_ok(), "frank pdf");
    check(out[0] > 0.0, "frank pdf > 0");

    check(st::copula_cdf_gumbel(u_mat, 2.0, out).is_ok(), "gumbel cdf");
    check(out[0] > 0.125, "gumbel positive dependence");
    check(st::copula_pdf_gumbel(u_mat, 2.0, out).is_ok(), "gumbel pdf");
    check(out[0] > 0.0, "gumbel pdf > 0");

    // 2. mvnpdf / mvtpdf / mnpdf
    const f64 x0[4] = {0.0, 1.0, 0.0, -1.0}; // 2 x 2 col-major: (0,0), (1,-1)
    const f64 sig[4] = {1.0, 0.0, 0.0, 1.0};
    const MatRef<f64> x0_mat(x0, 2, 2);
    check(st::mvnpdf_full(x0_mat, MatRef<f64>(sig, 2, 2), out).is_ok(), "mvnpdf_full ok");
    check_near(out[0], 1.0 / (2.0 * 3.14159265358979323846), 1e-12, "mvnpdf at 0");
    f64 out_d[2]{};
    const f64 dv[2] = {1.0, 1.0};
    check(st::mvnpdf_diag(x0_mat, dv, out_d).is_ok(), "mvnpdf_diag ok");
    check_near(out[1], out_d[1], 1e-12, "mvnpdf full == diag");

    const f64 df[2] = {5.0, 5.0};
    check(st::mvtpdf_full(x0_mat, r_pos_mat, df, out).is_ok(), "mvtpdf_full ok");
    check(out[0] > out[1] && out[1] > 0.0, "mvtpdf mode at origin");

    const f64 counts[3] = {2.0, 1.0, 1.0}; // 1 x 3
    const f64 probs[3] = {0.5, 0.25, 0.25};
    f64 mn_out[1]{};
    check(st::mnpdf_rows(MatRef<f64>(counts, 1, 3), MatRef<f64>(probs, 1, 3), mn_out).is_ok(),
          "mnpdf ok");
    check_near(mn_out[0], 0.1875, 1e-12, "mnpdf exact value");
}

void test_hypothesis_and_fits() {
    namespace st = stem::stats;
    using keel::f64;

    const f64 x[8] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    const f64 y[8] = {10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0};

    // 1. ttest_1sample & ttest_2sample
    auto tt = st::ttest_1sample(x, 4.5, 0.05, st::TestTail::Both);
    check(tt.is_ok(), "ttest_1sample ok");
    check(tt.value().h == 0 && keel::abs(tt.value().tstat) < 1e-12 && tt.value().p > 0.99,
          "ttest_1sample mean=4.5");

    auto tt2 = st::ttest_2sample(x, y, 0.05, st::TestTail::Both, true);
    check(tt2.is_ok(), "ttest_2sample eq ok");
    check(tt2.value().h == 1 && tt2.value().p < 1e-4, "ttest_2sample rejects");

    // 2. ztest_1sample, vartest_1sample, vartest_2sample
    auto zt = st::ztest_1sample(x, 4.5, 2.0, 0.05, st::TestTail::Both);
    check(zt.is_ok(), "ztest_1sample ok");
    check(zt.value().h == 0 && keel::abs(zt.value().zval) < 1e-12, "ztest_1sample zero z");

    auto vt = st::vartest_1sample(x, 6.0, 0.05, st::TestTail::Both);
    check(vt.is_ok(), "vartest_1sample ok");
    check(vt.value().h == 0 && vt.value().df == 7.0, "vartest_1sample df");

    auto vt2 = st::vartest_2sample(x, y, 0.05, st::TestTail::Both);
    check(vt2.is_ok(), "vartest_2sample ok");
    check(vt2.value().h == 0 && keel::abs(vt2.value().fstat - 1.0) < 1e-12,
          "vartest_2sample equal var");

    // 3. kstest_1sample & kstest_2sample
    const f64 stdnorm[10] = {-1.5, -1.0, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1.0, 1.5};
    auto ks = st::kstest_1sample(stdnorm, {}, {}, 0.05, st::TestTail::Both);
    check(ks.is_ok(), "kstest_1sample ok");
    check(ks.value().h == 0 && ks.value().p > 0.05, "kstest_1sample accepts std normal");

    auto ks2 = st::kstest_2sample(x, y, 0.05, st::TestTail::Both);
    check(ks2.is_ok(), "kstest_2sample ok");
    check(ks2.value().h == 1 && ks2.value().ksstat == 1.0, "kstest_2sample disjoint");

    // 4. jbtest
    auto jb = st::jbtest(stdnorm, 0.05, keel::Limits<f64>::quiet_nan());
    check(jb.is_ok(), "jbtest ok");
    check(jb.value().h == 0 && jb.value().jbstat >= 0.0, "jbtest accepts normal");

    // 5. signtest, fishertest, chi2gof_freq
    auto sg = st::signtest(x, {}, 4.5, 0.05, st::TestTail::Both);
    check(sg.is_ok(), "signtest ok");
    check(sg.value().h == 0 && sg.value().p > 0.99, "signtest median=4.5");

    auto ft = st::fishertest(10.0, 1.0, 1.0, 10.0, 0.05, st::TestTail::Both);
    check(ft.is_ok(), "fishertest ok");
    check(ft.value().h == 1 && ft.value().p < 0.005 && ft.value().odds_ratio > 50.0,
          "fishertest strong association");

    const f64 obs[4] = {25.0, 25.0, 25.0, 25.0};
    const f64 exp_f[4] = {25.0, 25.0, 25.0, 25.0};
    auto cg = st::chi2gof_freq(obs, exp_f, 0, 0.05);
    check(cg.is_ok(), "chi2gof ok");
    check(cg.value().h == 0 && cg.value().chi2stat == 0.0 && cg.value().df == 3.0,
          "chi2gof exact fit");

    // 6. vartestn
    const f64 vx[8] = {1.0, 2.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0};
    const f64 vg[8] = {1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0};
    auto vtn = st::vartestn(vx, vg, st::VarTestNMethod::Bartlett);
    check(vtn.is_ok(), "vartestn bartlett ok");
    check(vtn.value().p > 0.99, "vartestn equal variance");

    // 7. runstest, ranksum, signrank, ansaribradley, lillietest
    const f64 runs_x[10] = {1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0, 10.0, 10.0};
    auto rt = st::runstest(runs_x, 5.0, 0.05, st::TestTail::Both, true);
    check(rt.is_ok(), "runstest ok");
    check(rt.value().nruns == 2 && rt.value().h == 1, "runstest 2 runs rejects");

    auto rs = st::ranksum(x, y, 0.05, st::TestTail::Both, st::RankMethod::Auto);
    check(rs.is_ok(), "ranksum ok");
    check(rs.value().h == 1 && rs.value().p < 0.005, "ranksum disjoint");

    auto sr = st::signrank(x, {}, 4.5, 0.05, st::TestTail::Both, st::RankMethod::Auto);
    check(sr.is_ok(), "signrank ok");
    check(sr.value().h == 0 && sr.value().p > 0.9, "signrank symmetric");

    auto ab = st::ansaribradley(x, x, 0.05, st::TestTail::Both);
    check(ab.is_ok(), "ansaribradley ok");
    check(ab.value().h == 0, "ansaribradley equal scale");

    auto lt = st::lillietest(stdnorm, 0.05);
    check(lt.is_ok(), "lillietest ok");
    check(lt.value().h == 0 && lt.value().p > 0.05, "lillietest accepts normal");

    // 8. Distribution MLE fitters & CIs
    const f64 pos_data[12] = {0.8, 1.1, 1.4, 1.7, 2.0, 2.3, 2.6, 3.0, 3.5, 4.1, 4.8, 5.9};
    auto gf = st::gamfit(pos_data, {}, {}, 0.05, true);
    check(gf.is_ok(), "gamfit ok");
    check(gf.value().p1 > 0.0 && gf.value().p2 > 0.0 && gf.value().ci1_lo < gf.value().p1 &&
              gf.value().p1 < gf.value().ci1_hi,
          "gamfit ci");

    auto wf = st::wblfit(pos_data, {}, {}, 0.05, true);
    check(wf.is_ok(), "wblfit ok");
    check(wf.value().p1 > 0.0 && wf.value().p2 > 0.0 && wf.value().ci1_lo < wf.value().p1 &&
              wf.value().p1 < wf.value().ci1_hi,
          "wblfit ci");

    const f64 unit_data[10] = {0.12, 0.21, 0.30, 0.38, 0.45, 0.52, 0.61, 0.69, 0.78, 0.88};
    auto bf = st::betafit(unit_data, 0.05, true);
    check(bf.is_ok(), "betafit ok");
    check(bf.value().p1 > 0.0 && bf.value().p2 > 0.0 && bf.value().ci1_lo < bf.value().p1 &&
              bf.value().p1 < bf.value().ci1_hi,
          "betafit ci");

    const f64 nb_data[10] = {0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 12.0};
    auto nbf = st::nbinfit(nb_data, 0.05, true);
    check(nbf.is_ok(), "nbinfit ok");
    check(nbf.value().p1 > 0.0 && nbf.value().p2 > 0.0 && nbf.value().p2 < 1.0,
          "nbinfit valid params");

    const f64 ev_data[10] = {-2.1, -1.2, -0.5, 0.1, 0.6, 1.0, 1.4, 1.9, 2.3, 2.8};
    auto evf = st::evfit(ev_data, {}, {}, 0.05, true);
    check(evf.is_ok(), "evfit ok");
    check(evf.value().p2 > 0.0 && evf.value().ci1_lo < evf.value().p1 &&
              evf.value().p1 < evf.value().ci1_hi,
          "evfit ci");

    const f64 gp_data[12] = {0.1, 0.25, 0.4, 0.7, 1.1, 1.6, 2.3, 3.5, 5.2, 8.1, 13.5, 22.0};
    auto gpf = st::gpfit(gp_data, 0.05, true);
    check(gpf.is_ok(), "gpfit ok");
    check(gpf.value().p2 > 0.0 && gpf.value().ci2_lo < gpf.value().p2 &&
              gpf.value().p2 < gpf.value().ci2_hi,
          "gpfit ci");

    auto gevf = st::gevfit(ev_data, 0.05, true);
    check(gevf.is_ok(), "gevfit ok");
    check(gevf.value().p2 > 0.0 && gevf.value().ci2_lo < gevf.value().p2 &&
              gevf.value().p2 < gevf.value().ci2_hi,
          "gevfit ci");
}

void test_extra_distributions_and_fits() {
    namespace st = stem::stats;
    using namespace keel;
    // 1. Extra continuous & discrete distributions
    check_near(st::gp_cdf(st::gp_inv(0.7, 0.25, 2.0, 1.0), 0.25, 2.0, 1.0), 0.7, 1e-12,
               "gp inv/cdf");
    check(st::gp_pdf(2.5, 0.0, 2.0, 1.0) > 0.0 && st::gp_stat(0.2, 2.0, 1.0).mean > 1.0,
          "gp pdf/stat");

    check_near(st::ev_cdf(st::ev_inv(0.6, 1.0, 2.0), 1.0, 2.0), 0.6, 1e-12, "ev inv/cdf");
    check(st::ev_pdf(1.0, 1.0, 2.0) > 0.0 && st::ev_stat(1.0, 2.0).var > 0.0, "ev pdf/stat");

    check_near(st::rice_cdf(st::rice_inv(0.5, 2.0, 1.0), 2.0, 1.0), 0.5, 1e-9, "rice inv/cdf");
    check(st::rice_pdf(2.0, 2.0, 1.0) > 0.0 && st::rice_stat(2.0, 1.0).mean > 2.0,
          "rice pdf/stat");

    check_near(st::ncx2_cdf(st::ncx2_inv(0.75, 4.0, 3.0), 4.0, 3.0), 0.75, 1e-9, "ncx2 inv/cdf");
    check_near(st::ncx2_stat(4.0, 3.0).mean, 7.0, 1e-12, "ncx2 mean");

    check_near(st::naka_cdf(st::naka_inv(0.5, 2.0, 3.0), 2.0, 3.0), 0.5, 1e-10, "naka inv/cdf");
    check(st::naka_pdf(1.5, 2.0, 3.0) > 0.0 && st::naka_stat(2.0, 3.0).mean > 0.0,
          "naka pdf/stat");

    check_near(st::geo_pdf(2.0, 0.3), 0.49 * 0.3, 1e-12, "geo pdf");
    check(st::geo_inv(st::geo_cdf(3.0, 0.3), 0.3) == 3.0, "geo inv/cdf");
    check_near(st::geo_stat(0.25).mean, 3.0, 1e-12, "geo mean");

    check_near(st::unid_pdf(3.0, 6.0), 1.0 / 6.0, 1e-12, "unid pdf");
    check_near(st::unid_cdf(3.0, 6.0), 0.5, 1e-12, "unid cdf");
    check(st::unid_inv(0.5, 6.0) == 3.0, "unid inv");

    check(st::nbin_pdf(2.0, 3.0, 0.4) > 0.0, "nbin pdf");
    check(st::nbin_inv(st::nbin_cdf(4.0, 3.0, 0.4), 3.0, 0.4) == 4.0, "nbin inv/cdf");

    check(st::hyge_pdf(2.0, 20.0, 7.0, 5.0) > 0.0, "hyge pdf");
    check(st::hyge_inv(st::hyge_cdf(2.0, 20.0, 7.0, 5.0), 20.0, 7.0, 5.0) == 2.0, "hyge inv/cdf");

    // 2. Fitters & likelihoods
    const f64 xs[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    auto nf = st::normfit(xs, {}, {}, 0.05);
    check(nf.is_ok(), "normfit ok");
    check_near(nf.value().p1, 3.5, 1e-12, "normfit mu");
    check(nf.value().ci1_lo < nf.value().p1 && nf.value().p1 < nf.value().ci1_hi, "normfit mu ci");

    const u8 cens[6] = {0, 0, 0, 0, 1, 1};
    auto nfc = st::normfit(xs, cens, {}, 0.05);
    check(nfc.is_ok(), "normfit cens ok");
    check(nfc.value().p1 > 3.5, "normfit right-censored shifts mu up");

    auto ef = st::expfit(xs, {}, {}, 0.05);
    check(ef.is_ok(), "expfit ok");
    check_near(ef.value().p1, 3.5, 1e-12, "expfit mu");
    auto pf = st::poissfit(xs, 0.05);
    check(pf.is_ok() && pf.value().ci_lo < pf.value().p1, "poissfit ok");
    auto uf = st::unifit(xs, 0.05);
    check(uf.is_ok() && uf.value().p1 == 1.0 && uf.value().p2 == 6.0, "unifit ok");
    auto bf = st::binofit_scalar(5.0, 10.0, 0.05);
    check(bf.is_ok() && bf.value().ci_lo < 0.5 && bf.value().ci_hi > 0.5, "binofit ok");
    auto rf = st::raylfit(xs, 0.05);
    check(rf.is_ok() && rf.value().p1 > 0.0, "raylfit ok");

    check(st::normlike(3.5, 1.5, xs) > 0.0, "normlike");
    auto exp_av = st::explike_with_avar(3.5, xs);
    check(exp_av.is_ok() && exp_av.value().nll > 0.0 && exp_av.value().avar > 0.0,
          "explike + avar");
    auto logn_av = st::lognlike_with_avar(1.0, 0.5, xs);
    check(logn_av.is_ok() && logn_av.value().nll > 0.0 && logn_av.value().avar_view()(0, 0) > 0.0,
          "lognlike + avar");
    // Far from MLE (det(I) < 0, indefinite but non-singular observed Fisher matrix):
    const f64 far_xs[3] = {100.0, 200.0, 300.0};
    auto logn_far = st::lognlike_with_avar(0.0, 10.0, far_xs);
    check(logn_far.is_ok() && keel::is_finite(logn_far.value().nll) &&
              keel::is_finite(logn_far.value().avar_view()(0, 0)) &&
              keel::is_finite(logn_far.value().avar_view()(1, 1)) &&
              logn_far.value().avar_view()(0, 1) == logn_far.value().avar_view()(1, 0),
          "lognlike_with_avar indefinite non-singular Fisher");
    check(st::gamlike(2.0, 1.5, xs) > 0.0, "gamlike");
    const f64 udata[4] = {0.2, 0.4, 0.6, 0.8};
    check(keel::is_finite(st::betalike(2.0, 2.0, udata)), "betalike");
    check(st::wbllike(3.0, 2.0, xs) > 0.0, "wbllike");
    check(keel::is_finite(st::evlike(3.0, 1.5, xs)), "evlike");
    check(keel::is_finite(st::gevlike(0.1, 1.5, 2.0, xs)), "gevlike");
    check(keel::is_finite(st::gplike(0.2, 1.5, xs)), "gplike");
}

void test_mvdist_robust_canon_multcompare() {
    namespace st = stem::stats;
    using namespace keel;
    // 1. cholcov & corrcov
    const f64 cov[4] = {4.0, 1.2, 1.2, 9.0};
    auto cc = st::cholcov(MatRef<f64>(cov, 2, 2));
    check(cc.is_ok() && cc.value().non_pd_count == 0 && cc.value().rows == 2, "cholcov PD");
    const f64 psd[4] = {1.0, 1.0, 1.0, 1.0};
    auto cc_psd = st::cholcov(MatRef<f64>(psd, 2, 2));
    check(cc_psd.is_ok() && cc_psd.value().non_pd_count == 0 && cc_psd.value().rows == 1 &&
              cc_psd.value().t[0] > 0.0 && cc_psd.value().t[1] > 0.0,
          "cholcov PSD rank 1");
    const f64 psd42[4] = {4.0, 2.0, 2.0, 1.0};
    auto cc_psd42 = st::cholcov(MatRef<f64>(psd42, 2, 2));
    check(cc_psd42.is_ok() && cc_psd42.value().rows == 1 && cc_psd42.value().cols == 2,
          "cholcov PSD [4 2; 2 1] shape");
    if (cc_psd42.is_ok() && cc_psd42.value().t.size() == 2u) {
        check_near(cc_psd42.value().t[0], 2.0, 1e-12, "cholcov PSD canonical sign t(0,0)=+2");
        check_near(cc_psd42.value().t[1], 1.0, 1e-12, "cholcov PSD canonical sign t(0,1)=+1");
    }

    f64 rmat[4] = {};
    f64 sig[2] = {};
    check(st::corrcov(MatRef<f64>(cov, 2, 2), MutMatRef<f64>(rmat, 2, 2), sig).is_ok(),
          "corrcov ok");
    check_near(sig[0], 2.0, 1e-12, "corrcov sig0");
    check_near(rmat[1], 0.2, 1e-12, "corrcov rho");

    // 2. genz_sov_mvncdf & mvtcdf_mc
    const f64 eye3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const f64 neg_inf[3] = {-keel::Limits<f64>::infinity(), -keel::Limits<f64>::infinity(),
                            -keel::Limits<f64>::infinity()};
    const f64 zeros3[3] = {0.0, 0.0, 0.0};
    const f64 p3 = st::genz_sov_mvncdf(MatRef<f64>(eye3, 3, 3), neg_inf, zeros3, 4000, 1e-4).value();
    check_near(p3, 0.125, 1e-3, "genz_sov_mvncdf orthant");

    const f64 eye2[4] = {1, 0, 0, 1};
    const f64 lo2[2] = {-100.0, -100.0};
    const f64 hi2[2] = {0.0, 0.0};
    const f64 pt2 = st::mvtcdf_mc(MatRef<f64>(eye2, 2, 2), 10.0, lo2, hi2, 10000).value();
    check_near(pt2, 0.25, 0.02, "mvtcdf_mc orthant");

    // 3. robustfit & robustcov
    const f64 xrf[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8}; // 8 x 2 col-major
    const f64 yrf[8] = {3, 5, 7, 9, 11, 13, 15, 100.0};                  // outlier at end
    f64 beta[2] = {};
    auto s_rob = st::robustfit(MatRef<f64>(xrf, 8, 2), yrf, st::RobustWeight::Bisquare,
                               keel::Limits<f64>::quiet_nan(), beta);
    check(s_rob.is_ok(), "robustfit ok");
    check_near(beta[0], 1.0, 0.05, "robustfit intercept resists outlier");
    check_near(beta[1], 2.0, 0.05, "robustfit slope resists outlier");

    const f64 xrc[20] = {0, 1, -1, 0.5, -0.5, 0.2, -0.2, 0.1, -0.1, 50.0,
                         0, 0.5, -0.5, 0.2, -0.2, 0.1, -0.1, 0.3, -0.3, -50.0};
    f64 rc_sig[4] = {};
    f64 rc_mu[2] = {};
    check(st::robustcov(MatRef<f64>(xrc, 10, 2), MutMatRef<f64>(rc_sig, 2, 2), rc_mu).is_ok(),
          "robustcov ok");
    check(keel::abs(rc_mu[0]) < 1.0 && keel::abs(rc_mu[1]) < 1.0, "robustcov ignores outlier");

    // 4. partialcorri & canoncorr
    const f64 xpc[12] = {1, 2, 3, 4, 5, 6, 2, 1, 4, 3, 6, 5}; // 6 x 2
    const f64 ypc[6] = {3, 4, 7, 8, 11, 12};                  // 6 x 1
    f64 r_pc[2] = {};
    check(st::partialcorri(MatRef<f64>(xpc, 6, 2), MatRef<f64>(ypc, 6, 1), {},
                           MutMatRef<f64>(r_pc, 2, 1))
              .is_ok(),
          "partialcorri ok");
    check(r_pc[0] > 0.9, "partialcorri strong positive");

    const f64 xcc[16] = {1, 2, 3, 4, 5, 6, 7, 8, 2, 1, 5, 3, 7, 4, 8, 6}; // 8 x 2
    const f64 ycc[16] = {2, 4, 6, 8, 10, 12, 14, 16, 1, 3, 2, 5, 4, 7, 6, 9};
    f64 ca[4] = {}, cb[4] = {}, cr[2] = {};
    check(st::canoncorr(MatRef<f64>(xcc, 8, 2), MatRef<f64>(ycc, 8, 2), MutMatRef<f64>(ca, 2, 2),
                        MutMatRef<f64>(cb, 2, 2), cr)
              .is_ok(),
          "canoncorr ok");
    check_near(cr[0], 1.0, 1e-10, "canoncorr first r=1");

    // 5. studentized_range & multcompare (0-based group indices)
    const f64 q95 = st::studentized_range_inv(0.95, 3, 12.0);
    check_near(st::studentized_range_cdf(q95, 3, 12.0), 0.95, 1e-9, "studentized_range roundtrip");
    const f64 means[3] = {1.0, 2.0, 10.0};
    const f64 cnts[3] = {5.0, 5.0, 5.0};
    f64 mc[18] = {};
    check(st::multcompare(means, cnts, 0.5, 12.0, 0.05, st::McCorrection::TukeyKramer,
                          MutMatRef<f64>(mc, 3, 6))
              .is_ok(),
          "multcompare ok");
    check(mc[0] == 0.0 && mc[3 + 1] == 2.0, "multcompare 0-based group indices");
    check(mc[5 * 3 + 1] < 1e-4, "multcompare detects group 0 vs 2 difference");
}

void test_ranks_outliers_smoothing_qmc_kmeans() {
    namespace st = stem::stats;
    using namespace keel;
    // 1. tiedrank
    const f64 tr_in[6] = {10, 20, 30, 20, 10, 40};
    f64 tr_out[6] = {};
    auto tieadj = st::tiedrank(tr_in, tr_out);
    check(tieadj.is_ok(), "tiedrank ok");
    check_near(tr_out[0], 1.5, 1e-12, "tiedrank[0]");
    check_near(tr_out[1], 3.5, 1e-12, "tiedrank[1]");
    check_near(tieadj.value(), 6.0, 1e-12, "tiedrank tieadj");

    // 2. correlation p-values
    check_near(st::corr_pearson_pval(st::CorrTail::Both, 0.0, 10), 1.0, 1e-12, "pearson p(0)=1");
    auto klu = st::corr_kendall_exact_lu(1.0, 5);
    check(klu.is_ok(), "kendall exact ok");
    check_near(klu.value().lower, 1.0 / 120.0, 1e-12, "kendall exact tau=1 n=5");
    const f64 sp_p = st::corr_spearman_no_ties_pval(st::CorrTail::Both, 0.75, 15).value();
    check_near(sp_p, 0.00190680714071311, 1e-12, "spearman AS89");
    const f64 sp_tail = st::corr_spearman_no_ties_pval(st::CorrTail::Both, 0.9, 15).value();
    check_near(sp_tail, 0.0, 1e-15, "spearman AS89 extreme tail clamp");

    // 3. grubbs & gesd outliers
    const f64 ox[10] = {1, 2, 1.5, 1.2, 1.8, 1.4, 1.6, 1.3, 1.7, 50.0};
    u8 omask[10] = {};
    auto ob_g = st::grubbs_outliers(ox, 0.05, omask);
    check(ob_g.is_ok() && omask[9] == 1 && omask[0] == 0, "grubbs detects outlier");
    auto ob_e = st::gesd_outliers(ox, 0.05, -1, omask);
    check(ob_e.is_ok() && omask[9] == 1 && omask[0] == 0, "gesd detects outlier");

    // 4. smoothing & hampel
    const f64 sig[7] = {1, 2, 3, 100, 5, 6, 7};
    f64 dst[7] = {};
    u8 hmask[7] = {};
    check(st::hampel_1d(sig, 2, 3.0, dst, hmask).is_ok() && hmask[3] == 1,
          "hampel_1d detects spike");
    auto sg_b = st::smooth_sgolay_matrix(5, 2);
    check(sg_b.is_ok(), "sgolay matrix ok");
    const f64 lin[7] = {1, 2, 3, 4, 5, 6, 7};
    check(st::smooth_sgolay(ArrayRef<f64>(lin), MatRef<f64>(sg_b.value().as_ref(), 5, 5),
                            MutArrayRef<f64>(dst))
              .is_ok(),
          "sgolay ok");
    check_near(dst[3], 4.0, 1e-12, "sgolay preserves linear");
    check(st::smooth_local_regress(ArrayRef<f64>(lin), 5, 1, MutArrayRef<f64>(dst)).is_ok(),
          "lowess ok");
    check_near(dst[3], 4.0, 1e-12, "lowess preserves linear");
    check(st::smooth_gaussian(ArrayRef<f64>(lin), 2, 2, 1.0, false, MutArrayRef<f64>(dst)).is_ok(),
          "gaussian ok");
    check_near(dst[3], 4.0, 1e-12, "gaussian symmetric preserves linear");

    // 5. halton_net
    f64 hnet[8] = {};
    check(st::halton_net(1, 0, false, MutMatRef<f64>(hnet, 4, 2)).is_ok(), "halton_net ok");
    check_near(hnet[0], 0.5, 1e-12, "halton[0,0]");
    check_near(hnet[4], 1.0 / 3.0, 1e-12, "halton[0,1]");

    // 6. kmeans_lloyd (6 x 2 col-major points, 2 x 2 col-major centroids)
    const f64 kmx[12] = {0.0, 0.1, -0.1, 10.0, 10.1, 9.9, 0.0, 0.1, 0.1, 10.0, 9.9, 10.1};
    f64 kmc[4] = {0.0, 10.0, 0.0, 10.0};
    i32 kidx[6] = {};
    f64 ksumd[2] = {};
    auto ktot = st::kmeans_lloyd(MatRef<f64>(kmx, 6, 2), 50, MutMatRef<f64>(kmc, 2, 2), kidx, ksumd);
    check(ktot.is_ok(), "kmeans_lloyd ok");
    check(kidx[0] == 0 && kidx[3] == 1 && ktot.value() < 0.2, "kmeans_lloyd clusters");

    // 7. pdist cosine row-normalization invariance (collinear rows get uniform tie distance)
    const f64 cos_x[12] = {100.0, 90.0, 10.0, 10.0, 90.0, 50.0,
                           100.0, 90.0, 10.0, 20.0, 70.0, 50.0};
    f64 cos_d[15] = {};
    check(st::pdist(MatRef<f64>(cos_x, 6, 2), st::DistanceMetric::Cosine, cos_d).is_ok(),
          "pdist cosine ok");
    check(cos_d[0] == cos_d[1] && cos_d[0] == cos_d[4] && cos_d[0] == cos_d[5] &&
              cos_d[0] == cos_d[8] && cos_d[0] == cos_d[11],
          "pdist cosine collinear pairs identical");
    f64 cos_z[15] = {};
    check(st::linkage(cos_d, 6, st::LinkageMethod::Weighted, MutMatRef<f64>(cos_z, 5, 3)).is_ok(),
          "linkage weighted on cosine ok");
    check(cos_z[0] == 2.0 && cos_z[5] == 5.0, "linkage weighted first merge (2, 5) 0-based");
}

void test_hardening_regressions() {
    namespace st = stem::stats;
    using namespace keel;
    const f64 inf = Limits<f64>::infinity();
    const f64 nan = Limits<f64>::quiet_nan();

    // 1. Infinite argument PDF/CDF safety (no Inf*0 or Inf-Inf NaN)
    check(st::t_pdf(inf, 5.0) == 0.0, "t_pdf(+Inf) == 0");
    check_near(st::t_pdf(1.0, 1e12), st::norm_pdf(1.0, 0.0, 1.0), 1e-11, "t_pdf huge nu");
    check(st::chi2_pdf(inf, 4.0) == 0.0, "chi2_pdf(+Inf) == 0");
    check(is_inf(st::chi2_pdf(0.0, 0.0)), "chi2_pdf(0,0) == Inf");
    check(st::chi2_cdf(0.0, 0.0) == 1.0, "chi2_cdf(0,0) == 1");
    check(st::f_pdf(inf, 5.0, 10.0) == 0.0, "f_pdf(+Inf) == 0");
    check(st::gam_pdf(inf, 3.0, 2.0) == 0.0, "gam_pdf(+Inf) == 0");
    check(st::wbl_pdf(inf, 2.0, 3.0) == 0.0, "wbl_pdf(+Inf) == 0");
    check(st::wbl_pdf(100.0, 1.0, 50.0) == 0.0, "wbl_pdf large r,b no NaN");
    check(st::rayl_pdf(inf, 2.0) == 0.0, "rayl_pdf(+Inf) == 0");
    check(st::gev_pdf(-inf, 0.0, 1.0, 0.0) == 0.0, "gev_pdf(-Inf, k=0) == 0");
    check(st::gev_pdf(inf, 0.2, 1.0, 0.0) == 0.0, "gev_pdf(+Inf) == 0");
    check(st::ev_pdf(inf, 0.0, 1.0) == 0.0, "ev_pdf(+Inf) == 0");
    check(st::poiss_pdf(inf, 4.0) == 0.0, "poiss_pdf(+Inf) == 0");
    check(is_nan(st::bino_pdf(1.0, inf, 0.5)), "bino_pdf(n=Inf) == NaN");
    check(st::nbin_pdf(inf, 3.0, 0.4) == 0.0, "nbin_pdf(+Inf) == 0");
    check(is_nan(st::unid_pdf(1.0, inf)), "unid_pdf(n=Inf) == NaN");

    // 2. Discrete inverse CDFs at large parameters (no underflow / hang)
    check_near(st::bino_inv(0.5, 5000.0, 0.5), 2500.0, 1.0, "bino_inv large n=5000");
    check(st::poiss_inv(1.0 - 1e-15, 5.0) >= 20.0 && st::poiss_inv(1.0 - 1e-15, 5.0) < 100.0,
           "poiss_inv extreme p terminates");
    check_near(st::poiss_inv(0.5, 1000.0), 1000.0, 1.0, "poiss_inv large lambda");
    const f64 nb_q = st::nbin_inv(0.5, 500.0, 0.2);
    check(is_finite(nb_q) && nb_q > 1900.0 && nb_q < 2100.0, "nbin_inv large r=500");
    check_near(st::hyge_cdf(500.0, 2000.0, 1000.0, 1000.0), 0.525, 0.05, "hyge_cdf large m=2000");
    check_near(st::hyge_inv(0.5, 2000.0, 1000.0, 1000.0), 500.0, 1.0, "hyge_inv large m=2000");

    // 3. Overflow-free Rice, Noncentral Chi2, Nakagami
    const f64 rp_big = st::rice_pdf(100.0, 100.0, 1.0);
    check(is_finite(rp_big) && rp_big > 0.3 && rp_big < 0.5, "rice_pdf large s=100 no NaN");
    const auto rs_big = st::rice_stat(1e6, 1.0);
    check_near(rs_big.mean, 1e6, 1e-3, "rice_stat huge s mean");
    check_near(rs_big.var, 1.0, 1e-6, "rice_stat huge s var");
    check(is_inf(st::ncx2_pdf(0.0, 1.0, 2.0)), "ncx2_pdf(0, 1, 2) == Inf");
    check_near(st::ncx2_pdf(0.0, 2.0, 2.0), 0.5 * keel::exp(-1.0), 1e-14, "ncx2_pdf(0, 2, 2)");
    const f64 nc_big_pdf = st::ncx2_pdf(2004.0, 4.0, 2000.0);
    check(is_finite(nc_big_pdf) && nc_big_pdf > 0.0, "ncx2_pdf large lambda=2000");
    const f64 nc_big_cdf = st::ncx2_cdf(2004.0, 4.0, 2000.0);
    check(nc_big_cdf > 0.45 && nc_big_cdf < 0.55, "ncx2_cdf large lambda=2000");
    check(is_finite(st::naka_pdf(1.0, 200.0, 1.0)) && st::naka_pdf(1.0, 200.0, 1.0) > 0.0,
          "naka_pdf large mu=200");
    const auto nk_big = st::naka_stat(200.0, 4.0);
    check(is_finite(nk_big.mean) && is_finite(nk_big.var) && nk_big.var > 0.0,
          "naka_stat large mu=200");

    // 4. Descriptive edge cases
    const f64 one_nan[1] = {nan};
    check(is_nan(st::var(one_nan, true)), "var([NaN], pop) is NaN");
    check(st::cov({}, {}).error().code == ErrorCode::InvalidArgument,
          "cov empty -> InvalidArgument");
    const f64 const_v[3] = {5.0, 5.0, 5.0};
    check(st::corrcoef(const_v, const_v).error().code == ErrorCode::Singular,
          "corrcoef zero variance -> Singular");
    check(st::quantile(const_v, 1.5).error().code == ErrorCode::InvalidArgument,
          "quantile p>1 -> InvalidArgument");
    const f64 big_x[4] = {1e150, 2e150, 3e150, 5e150};
    check(is_finite(st::skewness(big_x, false)), "skewness large scale finite");
    check(is_finite(st::kurtosis(big_x, false)), "kurtosis large scale finite");

    // 5. Distance edge cases (non-binary Jaccard, Minkowski p=Inf, Cosine scaling)
    const f64 jac_x[6] = {1.0, 1.0, 2.0, 3.0, 0.0, 0.0}; // 2x3 col-major: [1,2,0], [1,3,0]
    f64 jac_d[1]{};
    check(st::pdist(MatRef<f64>(jac_x, 2, 3), st::DistanceMetric::Jaccard, jac_d).is_ok(),
          "pdist jaccard non-binary ok");
    check_near(jac_d[0], 0.5, 1e-14, "pdist jaccard non-binary == 0.5");
    const f64 zero_x[4] = {0.0, 0.0, 0.0, 0.0};
    check(st::pdist(MatRef<f64>(zero_x, 2, 2), st::DistanceMetric::Jaccard, jac_d).is_ok() &&
              is_nan(jac_d[0]),
          "pdist jaccard all-zero == NaN");
    const f64 m_x[4] = {0.0, 3.0, 0.0, 4.0};
    f64 m_d[1]{};
    check(st::pdist(MatRef<f64>(m_x, 2, 2), st::DistanceMetric::Minkowski, inf, {}, m_d).is_ok(),
          "pdist minkowski p=Inf ok");
    check_near(m_d[0], 4.0, 1e-14, "pdist minkowski p=Inf == chebychev");
    check(st::pdist(MatRef<f64>(m_x, 2, 2), st::DistanceMetric::Minkowski, -1.0, {}, m_d).code ==
              ErrorCode::InvalidArgument,
          "pdist minkowski p<0 invalid");

    // 6. Corrupted linkage tree rejected safely
    const f64 bad_z[3] = {0.0, 99.0, 0.5};
    i32 lbl2[2]{};
    check(st::cluster_maxclust(MatRef<f64>(bad_z, 1, 3), 1, lbl2).code ==
              ErrorCode::InvalidArgument,
          "cluster_maxclust rejects invalid node id");
    f64 bad_inc[4]{};
    check(st::inconsistent(MatRef<f64>(bad_z, 1, 3), 2, MutMatRef<f64>(bad_inc, 1, 4)).code ==
              ErrorCode::InvalidArgument,
          "inconsistent rejects invalid node id");

    // 7. LASSO constant column + ANOVA empty groups / constant data
    const f64 x_const[8] = {5.0, 5.0, 5.0, 5.0, 1.0, 2.0, 3.0, 4.0};
    const f64 y_const[4] = {2.0, 4.0, 6.0, 8.0};
    const f64 lam1[1] = {0.01};
    f64 lb[2]{}, li[1]{};
    check(st::lasso(MatRef<f64>(x_const, 4, 2), y_const, lam1, 1.0, MutMatRef<f64>(lb, 2, 1), li)
                  .is_ok() &&
              is_finite(lb[0]) && lb[0] == 0.0 && is_finite(lb[1]),
          "lasso constant col no NaN");
    const f64 a_vals[2] = {1.0, 2.0};
    const usize a_offs[4] = {0, 1, 1, 2};
    auto a1 = st::anova1_grouped(a_vals, a_offs);
    check(a1.is_ok() && a1.value().df_within == 0.0, "anova1_grouped no usize underflow");
    const f64 const_m[4] = {3.0, 3.0, 3.0, 3.0};
    auto a2 = st::anova2(MatRef<f64>(const_m, 2, 2));
    check(a2.is_ok() && is_nan(a2.value().f_cols) && a2.value().ss_err == 0.0,
          "anova2 constant matrix NaN F");

    // 8. One-sided hypothesis test CIs & kstest_2sample with ties & vartestn O'Brien
    const f64 tx[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const f64 ty[6] = {2.0, 3.0, 4.0, 5.0, 6.0, 7.0};
    auto tt2_r = st::ttest_2sample(tx, ty, 0.05, st::TestTail::Right, true);
    check(tt2_r.is_ok() && is_inf(tt2_r.value().ci_hi) && tt2_r.value().ci_hi > 0.0 &&
              is_finite(tt2_r.value().ci_lo),
          "ttest_2sample right tail CI");
    auto tt2_l = st::ttest_2sample(tx, ty, 0.05, st::TestTail::Left, true);
    check(tt2_l.is_ok() && is_inf(tt2_l.value().ci_lo) && tt2_l.value().ci_lo < 0.0 &&
              is_finite(tt2_l.value().ci_hi),
          "ttest_2sample left tail CI");
    auto zt_r = st::ztest_1sample(tx, 3.0, 1.5, 0.05, st::TestTail::Right);
    check(zt_r.is_ok() && is_inf(zt_r.value().ci_hi) && is_finite(zt_r.value().ci_lo),
          "ztest right tail CI");
    auto vt_l = st::vartest_1sample(tx, 3.0, 0.05, st::TestTail::Left);
    check(vt_l.is_ok() && vt_l.value().ci_lo == 0.0 && is_finite(vt_l.value().ci_hi),
          "vartest left tail CI");
    const f64 ks_t1[3] = {1.0, 1.0, 2.0};
    const f64 ks_t2[4] = {1.0, 1.0, 1.0, 2.0};
    auto ks_ties_r = st::kstest_2sample(ks_t1, ks_t2, 0.05, st::TestTail::Right);
    check(ks_ties_r.is_ok(), "kstest_2sample ties ok");
    check_near(ks_ties_r.value().ksstat, 0.0, 1e-14, "kstest_2sample ties d_plus == 0");
    auto ks_ties_l = st::kstest_2sample(ks_t1, ks_t2, 0.05, st::TestTail::Left);
    check(ks_ties_l.is_ok(), "kstest_2sample ties left ok");
    check_near(ks_ties_l.value().ksstat, 1.0 / 12.0, 1e-14, "kstest_2sample ties d_minus == 1/12");

    const f64 ob_x[4] = {1.0, 2.0, 3.0, 4.0};
    const f64 ob_g[4] = {1.0, 1.0, 2.0, 2.0};
    auto vtn_ob = st::vartestn(ob_x, ob_g, st::VarTestNMethod::OBrien);
    check(vtn_ob.is_ok() && is_nan(vtn_ob.value().p),
          "vartestn O'Brien size-2 groups no div-by-0");

    // 9. Copulas & mvdist boundary/singularity regressions
    check_near(st::bivnorm_cdf(0.5, -0.2, 1.0), st::norm_cdf(-0.2), 1e-14, "bivnorm rho=1");
    check_near(st::bivnorm_cdf(0.5, 0.2, -1.0), st::norm_cdf(0.5) - st::norm_cdf(-0.2), 1e-14,
               "bivnorm rho=-1");
    check(is_nan(st::bivnorm_cdf(0.0, 0.0, 1.5)), "bivnorm invalid rho");
    const f64 uf[2] = {0.3, 0.7};
    f64 cf[1]{};
    check(st::copula_pdf_frank(MatRef<f64>(uf, 1, 2), 0.0, cf).is_ok(), "frank pdf alpha=0 ok");
    check_near(cf[0], 1.0, 1e-14, "frank pdf alpha=0 == 1");
    check(st::copula_cdf_frank(MatRef<f64>(uf, 1, 2), 0.0, cf).is_ok(), "frank cdf alpha=0 ok");
    check_near(cf[0], 0.21, 1e-14, "frank cdf alpha=0 == u*v");

    const f64 sing_c[4] = {1.0, 1.0, 1.0, 1.0};
    const f64 xv2[2] = {0.0, 0.0};
    const f64 df1[1] = {5.0};
    f64 mvt_out[1]{};
    check(st::mvtpdf_full(MatRef<f64>(xv2, 1, 2), MatRef<f64>(sing_c, 2, 2), df1, mvt_out).code ==
              ErrorCode::Singular,
          "mvtpdf singular corr rejected");

    // 10. Distribution fits at large scale & likelihood validation
    const f64 wbl_big[6] = {1000.0, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0};
    auto wf = st::wblfit(wbl_big, {}, {}, 0.05, false);
    check(wf.is_ok() && is_finite(wf.value().p1) && is_finite(wf.value().p2) &&
              wf.value().p1 > 999.0 && wf.value().p2 > 100.0,
          "wblfit large scale no overflow");
    const f64 neg_x[2] = {-1.0, 2.0};
    check(is_nan(st::explike(2.0, neg_x)), "explike negative x -> NaN");
    check(is_inf(st::gplike(0.2, -1.0, wbl_big)) && st::gplike(0.2, -1.0, wbl_big) < 0.0,
          "gplike negative sigma -> -Inf");
    check(is_nan(st::gplike(0.2, 0.0, wbl_big)), "gplike zero sigma -> NaN");
    const f64 gp_neg_ok[3] = {-1.0, 1.0, 2.0};
    check_near(st::gplike(0.5, 1.0, gp_neg_ok), 1.21639532432449, 1e-12,
               "gplike negative x within support");
    const f64 gev_viol[3] = {-100.0, -1.0, 0.0};
    check(is_nan(st::gevlike(0.5, 1.0, 0.0, gev_viol)), "gevlike support violation -> NaN");

    // 11. Spearman small-n tail orientation, Grubbs n<3, GESD DOF, smoothers OOB, halton_net
    const f64 sp_right = st::corr_spearman_no_ties_pval(st::CorrTail::Right, 0.942857142857, 6).value();
    const f64 sp_left = st::corr_spearman_no_ties_pval(st::CorrTail::Left, 0.942857142857, 6).value();
    check(sp_right < 0.02 && sp_left > 0.98, "spearman n<10 right vs left tail orientation");

    const f64 g2[2] = {10.0, 20.0};
    u8 g2_mask[2] = {1, 1};
    auto g2_b = st::grubbs_outliers(g2, 0.05, g2_mask);
    check(g2_b.is_ok() && g2_mask[0] == 0 && g2_mask[1] == 0, "grubbs n=2 flags no outliers");

    // Smoothers OOB & invalid deg guard (no ASan violation)
    f64 sm_dst[2] = {99.0, 99.0};
    check(st::smooth_local_regress(ArrayRef<f64>(g2), 5, 1, MutArrayRef<f64>(sm_dst)).code ==
              ErrorCode::InvalidArgument,
          "smooth_local_regress rejects frame_len > n");
    check(st::smooth_local_regress(ArrayRef<f64>(g2), 2, 5, MutArrayRef<f64>(sm_dst)).code ==
              ErrorCode::InvalidArgument,
          "smooth_local_regress rejects deg > 2");
    check(sm_dst[0] == 99.0, "smooth_local_regress guards frame_len>n and deg>2");

    f64 h_bad[4]{};
    check(st::halton_net(-1, 0, true, MutMatRef<f64>(h_bad, 2, 2)).code ==
              ErrorCode::InvalidArgument,
          "halton_net rejects negative skip");

    // 12. Studentized range NaN df & canoncorr unit variance scaling
    check(is_nan(st::studentized_range_cdf(3.0, 3, nan)), "studentized_range_cdf NaN df -> NaN");
    const f64 xcc[16] = {1, 2, 3, 4, 5, 6, 7, 8, 2, 1, 5, 3, 7, 4, 8, 6};
    const f64 ycc[16] = {2, 4, 6, 8, 10, 12, 14, 16, 1, 3, 2, 5, 4, 7, 6, 9};
    f64 ca[4]{}, cb[4]{}, cr[2]{};
    check(st::canoncorr(MatRef<f64>(xcc, 8, 2), MatRef<f64>(ycc, 8, 2), MutMatRef<f64>(ca, 2, 2),
                        MutMatRef<f64>(cb, 2, 2), cr)
              .is_ok(),
          "canoncorr ok");
    // Column 1 of X is 1..8 with sample var = 6.0 -> |ca[0]| == 1/sqrt(6)
    check_near(keel::abs(ca[0]), 1.0 / keel::sqrt(6.0), 1e-12, "canoncorr unit variance scaling");

    // 13. adtest dynamic critical value & dwtest approximate exact-moment parity
    const f64 norm10[10] = {-1.5, -1.0, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1.0, 1.5};
    auto ad01 = st::adtest(norm10, 0.01);
    auto ad05 = st::adtest(norm10, 0.05);
    check(ad01.is_ok() && ad05.is_ok() && ad01.value().cv > ad05.value().cv + 0.2,
          "adtest cv varies with alpha");
    const f64 dwr[5] = {0.1, -0.1, 0.1, -0.1, 0.0};
    const f64 dwx[10] = {1, 1, 1, 1, 1, 1, 2, 3, 4, 5};
    auto dw_ap = st::dwtest(MatRef<f64>(dwx, 5, 2), dwr, false);
    check(dw_ap.is_ok(), "dwtest approx ok");
    check_near(dw_ap.value().p_both, 0.21510439330176645, 1e-12, "dwtest approx matches MATLAB");
}

void dump_reference() {
    namespace st = stem::stats;
    using namespace keel;

    // 1. Continuous distributions
    const f64 d_norm[5] = {st::norm_pdf(1.2, 0.5, 2.0), st::norm_cdf(1.2, 0.5, 2.0),
                           st::norm_inv(0.85, 0.5, 2.0), st::norm_stat(0.5, 2.0).mean,
                           st::norm_stat(0.5, 2.0).var};
    print_vec("DIST_NORM", d_norm);
    const f64 d_t[5] = {st::t_pdf(1.3, 7.0), st::t_cdf(1.3, 7.0), st::t_inv(0.9, 7.0),
                        st::t_stat(7.0).mean, st::t_stat(7.0).var};
    print_vec("DIST_T", d_t);
    const f64 d_chi2[5] = {st::chi2_pdf(4.2, 5.0), st::chi2_cdf(4.2, 5.0), st::chi2_inv(0.95, 5.0),
                           st::chi2_stat(5.0).mean, st::chi2_stat(5.0).var};
    print_vec("DIST_CHI2", d_chi2);
    const f64 d_f[5] = {st::f_pdf(2.1, 5.0, 12.0), st::f_cdf(2.1, 5.0, 12.0),
                        st::f_inv(0.95, 5.0, 12.0), st::f_stat(5.0, 12.0).mean,
                        st::f_stat(5.0, 12.0).var};
    print_vec("DIST_F", d_f);
    const f64 d_gam[5] = {st::gam_pdf(3.2, 2.5, 1.5), st::gam_cdf(3.2, 2.5, 1.5),
                          st::gam_inv(0.8, 2.5, 1.5), st::gam_stat(2.5, 1.5).mean,
                          st::gam_stat(2.5, 1.5).var};
    print_vec("DIST_GAM", d_gam);
    const f64 d_beta[5] = {st::beta_pdf(0.4, 2.0, 5.0), st::beta_cdf(0.4, 2.0, 5.0),
                           st::beta_inv(0.7, 2.0, 5.0), st::beta_stat(2.0, 5.0).mean,
                           st::beta_stat(2.0, 5.0).var};
    print_vec("DIST_BETA", d_beta);
    const f64 d_exp[5] = {st::exp_pdf(2.0, 3.0), st::exp_cdf(2.0, 3.0), st::exp_inv(0.6, 3.0),
                          st::exp_stat(3.0).mean, st::exp_stat(3.0).var};
    print_vec("DIST_EXP", d_exp);
    const f64 d_wbl[5] = {st::wbl_pdf(1.8, 2.0, 3.0), st::wbl_cdf(1.8, 2.0, 3.0),
                          st::wbl_inv(0.75, 2.0, 3.0), st::wbl_stat(2.0, 3.0).mean,
                          st::wbl_stat(2.0, 3.0).var};
    print_vec("DIST_WBL", d_wbl);
    const f64 d_logn[5] = {st::logn_pdf(2.5, 0.5, 0.8), st::logn_cdf(2.5, 0.5, 0.8),
                           st::logn_inv(0.6, 0.5, 0.8), st::logn_stat(0.5, 0.8).mean,
                           st::logn_stat(0.5, 0.8).var};
    print_vec("DIST_LOGN", d_logn);
    const f64 d_unif[5] = {st::unif_pdf(2.5, 1.0, 5.0), st::unif_cdf(2.5, 1.0, 5.0),
                           st::unif_inv(0.4, 1.0, 5.0), st::unif_stat(1.0, 5.0).mean,
                           st::unif_stat(1.0, 5.0).var};
    print_vec("DIST_UNIF", d_unif);
    const f64 d_rayl[5] = {st::rayl_pdf(2.0, 1.5), st::rayl_cdf(2.0, 1.5), st::rayl_inv(0.7, 1.5),
                           st::rayl_stat(1.5).mean, st::rayl_stat(1.5).var};
    print_vec("DIST_RAYL", d_rayl);
    const f64 d_gev[5] = {st::gev_pdf(1.2, 0.2, 1.5, 0.5), st::gev_cdf(1.2, 0.2, 1.5, 0.5),
                          st::gev_inv(0.8, 0.2, 1.5, 0.5), st::gev_stat(0.2, 1.5, 0.5).mean,
                          st::gev_stat(0.2, 1.5, 0.5).var};
    print_vec("DIST_GEV", d_gev);
    const f64 d_gp[5] = {st::gp_pdf(2.5, 0.25, 2.0, 1.0), st::gp_cdf(2.5, 0.25, 2.0, 1.0),
                         st::gp_inv(0.7, 0.25, 2.0, 1.0), st::gp_stat(0.25, 2.0, 1.0).mean,
                         st::gp_stat(0.25, 2.0, 1.0).var};
    print_vec("DIST_GP", d_gp);
    const f64 d_ev[5] = {st::ev_pdf(0.5, 1.0, 2.0), st::ev_cdf(0.5, 1.0, 2.0),
                         st::ev_inv(0.6, 1.0, 2.0), st::ev_stat(1.0, 2.0).mean,
                         st::ev_stat(1.0, 2.0).var};
    print_vec("DIST_EV", d_ev);
    const f64 d_rice[5] = {st::rice_pdf(2.2, 1.5, 1.2), st::rice_cdf(2.2, 1.5, 1.2),
                           st::rice_inv(0.6, 1.5, 1.2), st::rice_stat(1.5, 1.2).mean,
                           st::rice_stat(1.5, 1.2).var};
    print_vec("DIST_RICE", d_rice);
    const f64 d_ncx2[5] = {st::ncx2_pdf(6.5, 4.0, 3.0), st::ncx2_cdf(6.5, 4.0, 3.0),
                           st::ncx2_inv(0.75, 4.0, 3.0), st::ncx2_stat(4.0, 3.0).mean,
                           st::ncx2_stat(4.0, 3.0).var};
    print_vec("DIST_NCX2", d_ncx2);
    const f64 d_naka[5] = {st::naka_pdf(1.5, 2.5, 3.0), st::naka_cdf(1.5, 2.5, 3.0),
                           st::naka_inv(0.65, 2.5, 3.0), st::naka_stat(2.5, 3.0).mean,
                           st::naka_stat(2.5, 3.0).var};
    print_vec("DIST_NAKA", d_naka);

    // 2. Discrete distributions
    const f64 d_poiss[5] = {st::poiss_pdf(3.0, 4.5), st::poiss_cdf(3.0, 4.5),
                            st::poiss_inv(0.8, 4.5), st::poiss_stat(4.5).mean,
                            st::poiss_stat(4.5).var};
    print_vec("DIST_POISS", d_poiss);
    const f64 d_bino[5] = {st::bino_pdf(4.0, 12.0, 0.35), st::bino_cdf(4.0, 12.0, 0.35),
                           st::bino_inv(0.75, 12.0, 0.35), st::bino_stat(12.0, 0.35).mean,
                           st::bino_stat(12.0, 0.35).var};
    print_vec("DIST_BINO", d_bino);
    const f64 d_geo[5] = {st::geo_pdf(2.0, 0.3), st::geo_cdf(2.0, 0.3), st::geo_inv(0.8, 0.3),
                          st::geo_stat(0.3).mean, st::geo_stat(0.3).var};
    print_vec("DIST_GEO", d_geo);
    const f64 d_unid[5] = {st::unid_pdf(3.0, 6.0), st::unid_cdf(3.0, 6.0), st::unid_inv(0.55, 6.0),
                           st::unid_stat(6.0).mean, st::unid_stat(6.0).var};
    print_vec("DIST_UNID", d_unid);
    const f64 d_nbin[5] = {st::nbin_pdf(5.0, 3.0, 0.4), st::nbin_cdf(5.0, 3.0, 0.4),
                           st::nbin_inv(0.7, 3.0, 0.4), st::nbin_stat(3.0, 0.4).mean,
                           st::nbin_stat(3.0, 0.4).var};
    print_vec("DIST_NBIN", d_nbin);
    const f64 d_hyge[5] = {st::hyge_pdf(2.0, 20.0, 7.0, 5.0), st::hyge_cdf(2.0, 20.0, 7.0, 5.0),
                           st::hyge_inv(0.8, 20.0, 7.0, 5.0), st::hyge_stat(20.0, 7.0, 5.0).mean,
                           st::hyge_stat(20.0, 7.0, 5.0).var};
    print_vec("DIST_HYGE", d_hyge);

    // 3. Descriptive statistics
    const f64 dx[8] = {1.2, 2.5, 2.5, 4.0, 5.3, 7.1, 8.9, 12.4};
    const f64 dy[8] = {2.1, 3.0, 4.2, 5.1, 6.8, 7.5, 10.2, 11.9};
    const f64 desc[13] = {
        st::mean(dx),                    st::var(dx, false),            st::var(dx, true),
        st::stddev(dx, false),           st::skewness(dx, false),       st::skewness(dx, true),
        st::kurtosis(dx, false),         st::kurtosis(dx, true),        st::cov(dx, dy, false).value(),
        st::corrcoef(dx, dy).value(),    st::quantile(dx, 0.35).value(), st::median(dx).value(),
        st::iqr(dx).value()};
    print_vec("DESC_BASIC", desc);

    // 4. Pairwise distances (4 x 3 col-major)
    const f64 px[12] = {1.0, 2.0, 0.0, 4.0, 0.0, 3.0, 1.0, 2.0, 2.0, 1.0, 5.0, 0.0};
    const MatRef<f64> px_mat(px, 4, 3);
    f64 pd[6]{};
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Euclidean, pd));
    print_vec("PDIST_EUC", pd);
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Cityblock, pd));
    print_vec("PDIST_L1", pd);
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Chebychev, pd));
    print_vec("PDIST_CHEB", pd);
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Minkowski, 3.0, {}, pd));
    print_vec("PDIST_MINK3", pd);
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Cosine, pd));
    print_vec("PDIST_COS", pd);
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Correlation, pd));
    print_vec("PDIST_CORR", pd);
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Spearman, pd));
    print_vec("PDIST_SPEAR", pd);
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Seuclidean, pd));
    print_vec("PDIST_SEUC", pd);
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Hamming, pd));
    print_vec("PDIST_HAM", pd);
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Jaccard, pd));
    print_vec("PDIST_JAC", pd);
    // Binary 4x4 matrix (col-major) where MATLAB and SciPy Jaccard agree identically
    const f64 px_bin[16] = {1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0};
    keel::discard(st::pdist(MatRef<f64>(px_bin, 4, 4), st::DistanceMetric::Jaccard, pd));
    print_vec("PDIST_JAC_BIN", pd);

    const f64 mx_ref[10] = {1.0, 2.0, 3.0, 4.0, 6.0, 2.0, 1.0, 4.0, 3.0, 7.0}; // 5x2 col-major
    const f64 my_qry[4] = {2.5, 5.0, 3.0, 1.0};                               // 2x2 col-major
    f64 md2[2]{};
    keel::discard(st::mahal_qr(MatRef<f64>(mx_ref, 5, 2), MatRef<f64>(my_qry, 2, 2), md2));
    print_vec("MAHAL_QR", md2);

    // 5. Linkage, cophenet, inconsistent, silhouette
    keel::discard(st::pdist(px_mat, st::DistanceMetric::Euclidean, pd));
    f64 z_avg[9]{}, z_ward[9]{}, dcoph[6]{}, inc[12]{};
    keel::discard(st::linkage(pd, 4, st::LinkageMethod::Average, MutMatRef<f64>(z_avg, 3, 3)));
    keel::discard(st::linkage(pd, 4, st::LinkageMethod::Ward, MutMatRef<f64>(z_ward, 3, 3)));
    const f64 coph_r = st::cophenet(MatRef<f64>(z_avg, 3, 3), pd, dcoph).value();
    keel::discard(st::inconsistent(MatRef<f64>(z_avg, 3, 3), 2, MutMatRef<f64>(inc, 3, 4)));
    print_vec("LINK_AVG", z_avg);
    print_vec("LINK_WARD", z_ward);
    print_val("COPHENET_R", coph_r);
    print_vec("INCONSIST_AVG", inc);

    const i32 slbl[4] = {0, 0, 1, 1};
    f64 sil[4]{};
    keel::discard(st::silhouette(px_mat, slbl, st::DistanceMetric::Euclidean, 2.0, sil));
    print_vec("SILHOUETTE", sil);

    // 6. ANOVA & nonparametric rank tests
    const f64 a1_v[9] = {1.2, 2.4, 3.1, 5.5, 6.1, 7.3, 10.2, 11.8, 12.1};
    const usize a1_o[4] = {0, 3, 6, 9};
    const auto a1 = st::anova1_grouped(a1_v, a1_o).value();
    const f64 a1_arr[4] = {a1.p, a1.f, a1.ss_between, a1.ss_within};
    print_vec("ANOVA1", a1_arr);

    const auto kw = st::kruskal_wallis(a1_v, a1_o).value();
    const f64 kw_arr[2] = {kw.p, kw.h};
    print_vec("KRUSKAL", kw_arr);

    const f64 a2_m[12] = {1.0, 2.5, 4.1, 5.2, 2.1, 3.8, 5.0, 6.7, 3.4, 5.1, 6.2, 8.0}; // 4x3
    const auto a2 = st::anova2(MatRef<f64>(a2_m, 4, 3)).value();
    const f64 a2_arr[6] = {a2.p_cols, a2.p_rows, a2.f_cols, a2.f_rows, a2.ss_cols, a2.ss_err};
    print_vec("ANOVA2", a2_arr);

    const auto fr = st::friedman(MatRef<f64>(a2_m, 4, 3), 1).value();
    const f64 fr_arr[2] = {fr.p, fr.q};
    print_vec("FRIEDMAN", fr_arr);

    // 7. Regression: regress, lscov, ridge, glmfit
    const f64 rx[18] = {1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 2, 1, 4, 3, 6, 5}; // 6x3
    const f64 ry[6] = {5.2, 6.8, 11.1, 12.9, 17.3, 18.8};
    f64 rbeta[3]{}, rbint[6]{}, rres[6]{}, rrint[12]{};
    const auto rstat = st::regress(MatRef<f64>(rx, 6, 3), ry, 0.05, rbeta,
                                   MutMatRef<f64>(rbint, 3, 2), rres, MutMatRef<f64>(rrint, 6, 2))
                           .value();
    print_vec("REGRESS_BETA", rbeta);
    print_vec("REGRESS_BINT", rbint);
    const f64 rstat_arr[4] = {rstat.r2, rstat.f, rstat.p_f, rstat.sigma2};
    print_vec("REGRESS_STATS", rstat_arr);

    const f64 lw[6] = {1.0, 2.0, 1.5, 0.5, 2.5, 1.0};
    f64 lxb[3]{}, lstd[3]{}, lS[9]{};
    const f64 lmse =
        st::lscov(MatRef<f64>(rx, 6, 3), ry, ArrayRef<f64>(lw), lxb, lstd, MutMatRef<f64>(lS, 3, 3))
            .value();
    print_vec("LSCOV_W_X", lxb);
    print_vec("LSCOV_W_STD", lstd);
    print_val("LSCOV_W_MSE", lmse);

    const f64 rdg_x[12] = {1, 2, 3, 4, 5, 6, 2, 1, 4, 3, 6, 5}; // 6x2
    const f64 rdg_k[2] = {0.0, 2.5};
    f64 rdg_b0[6]{}, rdg_b1[4]{};
    keel::discard(st::ridge(MatRef<f64>(rdg_x, 6, 2), ry, rdg_k, false, MutMatRef<f64>(rdg_b0, 3, 2)));
    keel::discard(st::ridge(MatRef<f64>(rdg_x, 6, 2), ry, rdg_k, true, MutMatRef<f64>(rdg_b1, 2, 2)));
    print_vec("RIDGE_UNSCALED", rdg_b0);
    print_vec("RIDGE_SCALED", rdg_b1);

    const f64 gx[8] = {-2.0, -1.5, -0.8, -0.2, 0.3, 0.9, 1.6, 2.2};
    const f64 gy_bin[8] = {0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0};
    const f64 gy_poi[8] = {1.0, 1.0, 2.0, 3.0, 4.0, 7.0, 11.0, 18.0};
    const auto g_bin =
        st::glmfit(MatRef<f64>(gx, 8, 1), gy_bin, st::GlmDist::Binomial, st::GlmLink::Logit).value();
    const auto g_poi =
        st::glmfit(MatRef<f64>(gx, 8, 1), gy_poi, st::GlmDist::Poisson, st::GlmLink::Log).value();
    print_vec("GLMFIT_BIN_BETA", g_bin.beta.as_ref());
    print_val("GLMFIT_BIN_DEV", g_bin.deviance);
    print_vec("GLMFIT_POI_BETA", g_poi.beta.as_ref());
    print_val("GLMFIT_POI_DEV", g_poi.deviance);

    // 8. PCA, nearcorr
    const f64 xp[15] = {1.0, 2.0, 3.5, 4.1, 6.2, 2.1, 1.8, 4.0, 5.2, 5.9,
                        0.5, 1.5, 2.0, 3.8, 4.7}; // 5x3
    f64 p_coeff[9]{}, p_score[15]{}, p_lat[3]{}, p_tsq[5]{}, p_exp[3]{}, p_mu[3]{};
    keel::discard(st::pca(MatRef<f64>(xp, 5, 3), MutMatRef<f64>(p_coeff, 3, 3),
                  MutMatRef<f64>(p_score, 5, 3), p_lat, p_tsq, p_exp, p_mu));
    print_vec("PCA_COEFF", p_coeff);
    print_vec("PCA_LATENT", p_lat);
    print_vec("PCA_TSQ", p_tsq);
    print_vec("PCA_EXPLAINED", p_exp);

    const f64 bad_c[9] = {1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0};
    f64 nc[9]{};
    keel::discard(st::nearcorr(MatRef<f64>(bad_c, 3, 3), {}, 1e-10, 500, MutMatRef<f64>(nc, 3, 3)));
    print_vec("NEARCORR", nc);

    // 9. Copulas & Multivariate Densities
    const f64 cu[4] = {0.25, 0.75, 0.4, 0.8}; // 2x2 col-major: (0.25,0.4), (0.75,0.8)
    const f64 cr2[4] = {1.0, 0.6, 0.6, 1.0};
    const MatRef<f64> cu_mat(cu, 2, 2);
    const MatRef<f64> cr2_mat(cr2, 2, 2);
    f64 cout2[2]{};
    print_val("BIVNORM_CDF", st::bivnorm_cdf(0.8, -0.4, 0.65));
    keel::discard(st::copula_pdf_gaussian(cu_mat, cr2_mat, cout2));
    print_vec("COP_GAUSS_PDF", cout2);
    keel::discard(st::copula_cdf_gaussian_2d(cu_mat, 0.6, cout2));
    print_vec("COP_GAUSS_CDF", cout2);
    keel::discard(st::copula_pdf_t(cu_mat, cr2_mat, 5.0, cout2));
    print_vec("COP_T_PDF", cout2);
    keel::discard(st::copula_pdf_clayton(cu_mat, 2.5, cout2));
    print_vec("COP_CLAYTON_PDF", cout2);
    keel::discard(st::copula_cdf_clayton(cu_mat, 2.5, cout2));
    print_vec("COP_CLAYTON_CDF", cout2);
    keel::discard(st::copula_pdf_frank(cu_mat, 3.0, cout2));
    print_vec("COP_FRANK_PDF", cout2);
    keel::discard(st::copula_cdf_frank(cu_mat, 3.0, cout2));
    print_vec("COP_FRANK_CDF", cout2);
    keel::discard(st::copula_pdf_gumbel(cu_mat, 2.2, cout2));
    print_vec("COP_GUMBEL_PDF", cout2);
    keel::discard(st::copula_cdf_gumbel(cu_mat, 2.2, cout2));
    print_vec("COP_GUMBEL_CDF", cout2);

    const f64 mvx[4] = {0.5, -1.2, -0.3, 0.7}; // 2x2 col-major
    const f64 mvs[4] = {2.0, 0.7, 0.7, 1.5};
    const f64 mvdf[2] = {5.0, 10.0};
    const MatRef<f64> mvx_mat(mvx, 2, 2);
    const MatRef<f64> mvs_mat(mvs, 2, 2);
    keel::discard(st::mvnpdf_full(mvx_mat, mvs_mat, cout2));
    print_vec("MVNPDF", cout2);
    keel::discard(st::mvtpdf_full(mvx_mat, cr2_mat, mvdf, cout2));
    print_vec("MVTPDF", cout2);
    const f64 mnc[3] = {3.0, 2.0, 1.0};
    const f64 mnp[3] = {0.5, 0.3, 0.2};
    f64 mno[1]{};
    keel::discard(st::mnpdf_rows(MatRef<f64>(mnc, 1, 3), MatRef<f64>(mnp, 1, 3), mno));
    print_val("MNPDF", mno[0]);

    f64 cor_r[4]{}, cor_s[2]{};
    keel::discard(st::corrcov(mvs_mat, MutMatRef<f64>(cor_r, 2, 2), cor_s));
    print_vec("CORRCOV_R", cor_r);
    print_vec("CORRCOV_S", cor_s);

    // 10. Hypothesis tests
    const f64 hx[8] = {1.2, 2.4, 3.1, 4.5, 5.0, 6.2, 7.1, 8.9};
    const f64 hy[8] = {3.0, 4.1, 5.8, 6.2, 7.5, 8.9, 9.4, 11.2};
    const auto t1 = st::ttest_1sample(hx, 3.5, 0.05, st::TestTail::Both).value();
    const f64 t1_arr[5] = {t1.p, t1.ci_lo, t1.ci_hi, t1.tstat, t1.sd};
    print_vec("TTEST1", t1_arr);

    const auto t2eq = st::ttest_2sample(hx, hy, 0.05, st::TestTail::Both, true).value();
    const auto t2un = st::ttest_2sample(hx, hy, 0.05, st::TestTail::Both, false).value();
    const auto t2r = st::ttest_2sample(hx, hy, 0.05, st::TestTail::Right, true).value();
    const f64 t2eq_arr[5] = {t2eq.p, t2eq.ci_lo, t2eq.ci_hi, t2eq.tstat, t2eq.df};
    const f64 t2un_arr[5] = {t2un.p, t2un.ci_lo, t2un.ci_hi, t2un.tstat, t2un.df};
    const f64 t2r_arr[2] = {t2r.p, t2r.ci_lo};
    print_vec("TTEST2_EQ", t2eq_arr);
    print_vec("TTEST2_UNEQ", t2un_arr);
    print_vec("TTEST2_RIGHT", t2r_arr);

    const auto zt = st::ztest_1sample(hx, 3.5, 2.5, 0.05, st::TestTail::Both).value();
    const f64 zt_arr[4] = {zt.p, zt.ci_lo, zt.ci_hi, zt.zval};
    print_vec("ZTEST", zt_arr);

    const auto vt1 = st::vartest_1sample(hx, 5.0, 0.05, st::TestTail::Both).value();
    const f64 vt1_arr[4] = {vt1.p, vt1.ci_lo, vt1.ci_hi, vt1.chisqstat};
    print_vec("VARTEST1", vt1_arr);

    const auto vt2 = st::vartest_2sample(hx, hy, 0.05, st::TestTail::Both).value();
    const f64 vt2_arr[4] = {vt2.p, vt2.ci_lo, vt2.ci_hi, vt2.fstat};
    print_vec("VARTEST2", vt2_arr);

    const f64 ks_x[10] = {-1.2, -0.8, -0.3, 0.1, 0.4, 0.7, 1.1, 1.5, 1.9, 2.3};
    const auto ks1 = st::kstest_1sample(ks_x, {}, {}, 0.05, st::TestTail::Both).value();
    const f64 ks1_arr[2] = {ks1.p, ks1.ksstat};
    print_vec("KSTEST1", ks1_arr);
    const auto ks2 = st::kstest_2sample(hx, hy, 0.05, st::TestTail::Both).value();
    const f64 ks2_arr[2] = {ks2.p, ks2.ksstat};
    print_vec("KSTEST2", ks2_arr);

    const auto sgn = st::signtest(hx, hy, 0.0, 0.05, st::TestTail::Both).value();
    const f64 sgn_arr[2] = {sgn.p, as<f64>(sgn.sign)};
    print_vec("SIGNTEST", sgn_arr);

    const auto fsh = st::fishertest(8.0, 2.0, 1.0, 9.0, 0.05, st::TestTail::Both).value();
    const f64 fsh_arr[2] = {fsh.p, fsh.odds_ratio};
    print_vec("FISHERTEST", fsh_arr);

    const f64 c_obs[4] = {18.0, 22.0, 31.0, 29.0};
    const f64 c_exp[4] = {25.0, 25.0, 25.0, 25.0};
    const auto c2g = st::chi2gof_freq(c_obs, c_exp, 0, 0.05).value();
    const f64 c2g_arr[3] = {c2g.p, c2g.chi2stat, c2g.df};
    print_vec("CHI2GOF", c2g_arr);

    const f64 vn_x[9] = {1.1, 2.5, 3.2, 10.0, 10.2, 10.5, 20.0, 24.0, 29.0};
    const f64 vn_g[9] = {1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0};
    const auto v_bart = st::vartestn(vn_x, vn_g, st::VarTestNMethod::Bartlett).value();
    const auto v_bf = st::vartestn(vn_x, vn_g, st::VarTestNMethod::BrownForsythe).value();
    const f64 vb_arr[2] = {v_bart.p, v_bart.stat};
    const f64 vbf_arr[2] = {v_bf.p, v_bf.stat};
    print_vec("VARTESTN_BART", vb_arr);
    print_vec("VARTESTN_BF", vbf_arr);

    const f64 rns_x[10] = {1.0, 2.0, 1.5, 8.0, 9.0, 2.0, 1.0, 7.0, 8.5, 9.5};
    const auto rns = st::runstest(rns_x, 5.0, 0.05, st::TestTail::Both, true).value();
    const f64 rns_arr[2] = {rns.p, as<f64>(rns.nruns)};
    print_vec("RUNSTEST", rns_arr);

    const auto rks_ex =
        st::ranksum(hx, hy, 0.05, st::TestTail::Both, st::RankMethod::Exact).value();
    const auto rks_ap =
        st::ranksum(hx, hy, 0.05, st::TestTail::Both, st::RankMethod::Approximate).value();
    const f64 rke_arr[2] = {rks_ex.p, rks_ex.stat};
    const f64 rka_arr[3] = {rks_ap.p, rks_ap.stat, rks_ap.zval};
    print_vec("RANKSUM_EX", rke_arr);
    print_vec("RANKSUM_AP", rka_arr);

    const f64 sr_x[10] = {1.0, 2.5, 3.1, 4.8, 5.2, 6.7, 7.9, 8.4, 9.1, 10.5};
    const auto snr_ex =
        st::signrank(sr_x, {}, 4.0, 0.05, st::TestTail::Both, st::RankMethod::Exact).value();
    const auto snr_ap =
        st::signrank(sr_x, {}, 4.0, 0.05, st::TestTail::Both, st::RankMethod::Approximate).value();
    const f64 sre_arr[2] = {snr_ex.p, snr_ex.stat};
    const f64 sra_arr[3] = {snr_ap.p, snr_ap.stat, snr_ap.zval};
    print_vec("SIGNRANK_EX", sre_arr);
    print_vec("SIGNRANK_AP", sra_arr);

    const auto ab = st::ansaribradley(hx, hy, 0.05, st::TestTail::Both).value();
    const f64 ab_arr[2] = {ab.p, ab.stat};
    print_vec("ANSARI", ab_arr);

    const f64 dw_r[5] = {0.1, -0.1, 0.1, -0.1, 0.0};
    const f64 dw_x[10] = {1, 1, 1, 1, 1, 1, 2, 3, 4, 5};
    const auto dw_ex = st::dwtest(MatRef<f64>(dw_x, 5, 2), dw_r, true).value();
    const auto dw_ap = st::dwtest(MatRef<f64>(dw_x, 5, 2), dw_r, false).value();
    const f64 dwe_arr[2] = {dw_ex.dw, dw_ex.p_both};
    const f64 dwa_arr[2] = {dw_ap.dw, dw_ap.p_both};
    print_vec("DWTEST_EX", dwe_arr);
    print_vec("DWTEST_AP", dwa_arr);

    // 11. Distribution MLE fitters & likelihoods
    const f64 pos_d[12] = {0.8, 1.1, 1.4, 1.7, 2.0, 2.3, 2.6, 3.0, 3.5, 4.1, 4.8, 5.9};
    const f64 uni_d[10] = {0.12, 0.21, 0.30, 0.38, 0.45, 0.52, 0.61, 0.69, 0.78, 0.88};
    const f64 nb_d[10] = {0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 12.0};
    const f64 ev_d[10] = {-2.1, -1.2, -0.5, 0.1, 0.6, 1.0, 1.4, 1.9, 2.3, 2.8};
    const f64 gp_d[12] = {0.1, 0.25, 0.4, 0.7, 1.1, 1.6, 2.3, 3.5, 5.2, 8.1, 13.5, 22.0};

    const auto nf = st::normfit(pos_d, {}, {}, 0.05).value();
    const f64 nf_arr[6] = {nf.p1, nf.p2, nf.ci1_lo, nf.ci1_hi, nf.ci2_lo, nf.ci2_hi};
    print_vec("FIT_NORM", nf_arr);

    const auto ef = st::expfit(pos_d, {}, {}, 0.05).value();
    const f64 ef_arr[3] = {ef.p1, ef.ci_lo, ef.ci_hi};
    print_vec("FIT_EXP", ef_arr);

    const auto pf = st::poissfit(nb_d, 0.05).value();
    const f64 pf_arr[3] = {pf.p1, pf.ci_lo, pf.ci_hi};
    print_vec("FIT_POISS", pf_arr);

    const auto uf = st::unifit(pos_d, 0.05).value();
    const f64 uf_arr[6] = {uf.p1, uf.p2, uf.ci1_lo, uf.ci1_hi, uf.ci2_lo, uf.ci2_hi};
    print_vec("FIT_UNIF", uf_arr);

    const auto bf = st::binofit_scalar(7.0, 20.0, 0.05).value();
    const f64 bf_arr[3] = {bf.p1, bf.ci_lo, bf.ci_hi};
    print_vec("FIT_BINO", bf_arr);

    const auto rf = st::raylfit(pos_d, 0.05).value();
    const f64 rf_arr[3] = {rf.p1, rf.ci_lo, rf.ci_hi};
    print_vec("FIT_RAYL", rf_arr);

    const auto gf = st::gamfit(pos_d, {}, {}, 0.05, true).value();
    const f64 gf_arr[2] = {gf.p1, gf.p2};
    print_vec("FIT_GAM", gf_arr);

    const auto wf = st::wblfit(pos_d, {}, {}, 0.05, true).value();
    const f64 wf_arr[2] = {wf.p1, wf.p2};
    print_vec("FIT_WBL", wf_arr);

    const auto btf = st::betafit(uni_d, 0.05, true).value();
    const f64 btf_arr[2] = {btf.p1, btf.p2};
    print_vec("FIT_BETA", btf_arr);

    const auto nbf = st::nbinfit(nb_d, 0.05, true).value();
    const f64 nbf_arr[2] = {nbf.p1, nbf.p2};
    print_vec("FIT_NBIN", nbf_arr);

    const auto evf = st::evfit(ev_d, {}, {}, 0.05, true).value();
    const f64 evf_arr[2] = {evf.p1, evf.p2};
    print_vec("FIT_EV", evf_arr);

    const auto gpf = st::gpfit(gp_d, 0.05, true).value();
    const f64 gpf_arr[2] = {gpf.p1, gpf.p2};
    print_vec("FIT_GP", gpf_arr);

    const auto gevf = st::gevfit(ev_d, 0.05, true).value();
    const f64 gevf_arr[3] = {gevf.p1, gevf.p2, gevf.p3};
    print_vec("FIT_GEV", gevf_arr);

    const f64 likes[9] = {
        st::normlike(2.5, 1.5, pos_d),    st::explike(2.5, pos_d),
        st::lognlike(0.8, 0.5, pos_d),    st::gamlike(2.5, 1.2, pos_d),
        st::betalike(2.0, 2.5, uni_d),    st::wbllike(3.0, 2.0, pos_d),
        st::evlike(1.0, 1.5, ev_d),       st::gevlike(0.1, 1.5, 0.5, ev_d),
        st::gplike(0.2, 2.0, gp_d)};
    print_vec("LIKELIHOODS", likes);

    // 12. Robust, canonical, studentized range, tiedrank, corr pvals, halton
    const f64 xrf[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8};
    const f64 yrf[8] = {3.1, 4.9, 7.2, 8.8, 11.1, 13.0, 14.9, 100.0};
    f64 rfb[2]{};
    keel::discard(st::robustfit(MatRef<f64>(xrf, 8, 2), yrf, st::RobustWeight::Bisquare,
                        Limits<f64>::quiet_nan(), rfb));
    print_vec("ROBUSTFIT_BISQ", rfb);

    const f64 xcc[16] = {1, 2, 3, 4, 5, 6, 7, 8, 2, 1, 5, 3, 7, 4, 8, 6};
    const f64 ycc[16] = {2, 4, 6, 8, 10, 12, 14, 16, 1, 3, 2, 5, 4, 7, 6, 9};
    f64 cca[4]{}, ccb[4]{}, ccr[2]{};
    keel::discard(st::canoncorr(MatRef<f64>(xcc, 8, 2), MatRef<f64>(ycc, 8, 2), MutMatRef<f64>(cca, 2, 2),
                        MutMatRef<f64>(ccb, 2, 2), ccr));
    print_vec("CANONCORR_R", ccr);
    print_vec("CANONCORR_A", cca);

    const f64 srng[2] = {st::studentized_range_cdf(3.773, 3, 12.0),
                         st::studentized_range_inv(0.95, 3, 12.0)};
    print_vec("STUD_RANGE", srng);

    const f64 tr_in[6] = {10, 20, 30, 20, 10, 40};
    f64 tr_out[6]{};
    const f64 tieadj = st::tiedrank(tr_in, tr_out).value();
    print_vec("TIEDRANK", tr_out);
    print_val("TIEDRANK_ADJ", tieadj);

    const f64 cpv[4] = {
        st::corr_pearson_pval(st::CorrTail::Both, 0.75, 12),
        st::corr_kendall_normal_pval(st::CorrTail::Both, 0.5, 12),
        st::corr_spearman_no_ties_pval(st::CorrTail::Both, 0.85, 15).value(),
        st::corr_spearman_no_ties_pval(st::CorrTail::Right, 0.8285714285714286, 6).value()};
    print_vec("CORR_PVALS", cpv);

    f64 hnet[8]{};
    keel::discard(st::halton_net(1, 0, false, MutMatRef<f64>(hnet, 4, 2)));
    print_vec("HALTON", hnet);
}

void test_kde_ecdf_kendall_detrend_outliers() {
    using namespace keel;
    namespace st = stem::stats;

    // 1. weighted_midranks & kendall_tau_b
    const f64 rx[4] = {10.0, 20.0, 20.0, 30.0};
    const f64 rw[4] = {1.0, 2.0, 2.0, 1.0};
    f64 rout[4]{};
    check(st::weighted_midranks(rx, rw, rout).is_ok(), "weighted_midranks ok");
    check_near(rout[0], 1.0, 1e-12, "wmidrank[0]");
    check_near(rout[1], 3.5, 1e-12, "wmidrank[1]");
    check_near(rout[2], 3.5, 1e-12, "wmidrank[2]");
    check_near(rout[3], 6.0, 1e-12, "wmidrank[3]");

    const f64 ky[4] = {1.0, 2.0, 3.0, 4.0};
    check_near(st::kendall_tau_b(ky, ky), 1.0, 1e-14, "kendall_tau_b self");
    const f64 ky_rev[4] = {4.0, 3.0, 2.0, 1.0};
    check_near(st::kendall_tau_b(ky, ky_rev), -1.0, 1e-14, "kendall_tau_b rev");

    // 2. ksdensity_1d (PDF + CDF + ICDF roundtrip)
    const f64 kx[8] = {-2.0, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 2.0};
    const f64 qpts[3] = {-1.0, 0.0, 1.0};
    auto kd_pdf = st::ksdensity_1d(kx, {}, qpts, usize{0}, 0.0, st::KsKernel::Normal, st::KsMode::Pdf);
    check(kd_pdf.is_ok(), "ksdensity_1d pdf ok");
    check(kd_pdf->f[1] > kd_pdf->f[0], "ksdensity_1d peak at 0");
    check_near(kd_pdf->f[0], kd_pdf->f[2], 1e-14, "ksdensity_1d symmetric");

    auto kd_cdf = st::ksdensity_1d(kx, {}, qpts, usize{0}, kd_pdf->bandwidth, st::KsKernel::Normal,
                                   st::KsMode::Cdf);
    check(kd_cdf.is_ok(), "ksdensity_1d cdf ok");
    check_near(kd_cdf->f[1], 0.5, 1e-14, "ksdensity_1d cdf(0)=0.5");

    const f64 probs[1] = {kd_cdf->f[2]};
    auto kd_icdf = st::ksdensity_1d(kx, {}, probs, usize{0}, kd_pdf->bandwidth,
                                    st::KsKernel::Normal, st::KsMode::Icdf);
    check(kd_icdf.is_ok(), "ksdensity_1d icdf ok");
    check_near(kd_icdf->f[0], 1.0, 1e-5, "ksdensity_1d icdf roundtrip");

    // 3. ecdf_1d + ecdfhist_1d
    const f64 ey[5] = {1.0, 2.0, 2.0, 4.0, 5.0};
    auto ec = st::ecdf_1d(ey, {}, st::EcdfMode::Cdf, 0.05, true);
    check(ec.is_ok(), "ecdf_1d ok");
    check(ec->f.size() == usize{5}, "ecdf_1d distinct steps + 1");
    check_near(ec->f[0], 0.0, 1e-15, "ecdf f[0]=0");
    check_near(ec->f[2], 0.6, 1e-15, "ecdf f at x=2");
    check_near(ec->f[4], 1.0, 1e-15, "ecdf f[last]=1");
    check(keel::is_nan(ec->flo[0]) && keel::is_nan(ec->flo[4]), "ecdf end bounds NaN");

    f64 hn[2]{}, hc[2]{};
    check(st::ecdfhist_1d(ec->f.as_ref(), ec->x.as_ref(), usize{2}, hn, hc).is_ok(),
          "ecdfhist_1d ok");
    check_near((hn[0] + hn[1]) * 2.0, 1.0, 1e-14, "ecdfhist density integral = 1");

    // 4. detect_outliers_1d + detect_moving_outliers_1d
    const f64 ox[7] = {1.0, 1.1, 0.9, 100.0, 1.0, 1.05, 0.95};
    u8 omask[7]{};
    auto ob = st::detect_outliers_1d(ox, st::OutlierMethod::Median, 3.0, 0.0, 100.0, omask);
    check(ob.is_ok(), "detect_outliers_1d median ok");
    check(omask[3] == u8{1} && omask[0] == u8{0}, "detect_outliers_1d spike flagged");

    u8 mmask[7]{};
    check(st::detect_moving_outliers_1d(ox, true, 3.0, i64{2}, i64{2}, {}, 0.0, 0.0, false, mmask)
              .is_ok(),
          "detect_moving_outliers_1d ok");
    check(mmask[3] == u8{1} && mmask[1] == u8{0}, "detect_moving_outliers_1d spike flagged");

    // 5. detrend_1d (linear trend -> exact zero residual)
    const f64 dy[6] = {3.0, 5.0, 7.0, 9.0, 11.0, 13.0};
    f64 dout[6]{};
    check(st::detrend_1d(dy, {}, i32{1}, {}, false, false, true, dout).is_ok(), "detrend_1d ok");
    for (usize i = usize{0}; i < usize{6}; ++i) {
        check_near(dout[i], 0.0, 1e-12, "detrend_1d linear zero residual");
    }

    // 6. fill_missing_1d + geomean_1d + harmmean_1d + eval_calinski_harabasz + partialcorr_xyz
    const f64 qnan = keel::Limits<f64>::quiet_nan();
    f64 fm[5] = {qnan, 2.0, qnan, 6.0, qnan};
    check(st::fill_missing_1d(fm, st::FillMissingMethod::Linear).is_ok(), "fill_missing_1d linear");
    check_near(fm[0], 0.0, 1e-12, "fill_missing_1d leading extrap");
    check_near(fm[2], 4.0, 1e-12, "fill_missing_1d interior interp");
    check_near(fm[4], 8.0, 1e-12, "fill_missing_1d trailing extrap");

    const f64 gm_in[3] = {1.0, 2.0, 4.0};
    check_near(st::geomean_1d(gm_in), 2.0, 1e-12, "geomean_1d");
    check_near(st::harmmean_1d(gm_in), 12.0 / 7.0, 1e-12, "harmmean_1d");

    const f64 cx[12] = {0.0, 0.1, -0.1, 10.0, 10.1, 9.9,
                        0.0, -0.1, 0.1, 10.0, 9.9, 10.1}; // 6x2 col-major
    const i32 clbl[6] = {0, 0, 0, 1, 1, 1};
    const f64 ch = st::eval_calinski_harabasz(keel::MatRef<f64>(cx, usize{6}, usize{2}), clbl, i32{2});
    const f64 db = st::eval_davies_bouldin(keel::MatRef<f64>(cx, usize{6}, usize{2}), clbl, i32{2});
    const f64 sil = st::eval_mean_silhouette(keel::MatRef<f64>(cx, usize{6}, usize{2}), clbl, i32{2});
    check(ch > 1000.0, "eval_calinski_harabasz well-separated");
    check(db < 0.05, "eval_davies_bouldin well-separated");
    check(sil > 0.95, "eval_mean_silhouette well-separated");

    const f64 z_ctrl[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    const f64 x_pc[5] = {2.0, 5.0, 6.0, 9.0, 10.0}; // 2*z + [0,1,0,1,0]
    const f64 y_pc[5] = {3.0, 7.0, 9.0, 13.0, 15.0}; // 3*z + [0,1,0,1,0]
    f64 r_pc[1]{};
    check(st::partialcorr_xyz(keel::MatRef<f64>(x_pc, usize{5}, usize{1}),
                              keel::MatRef<f64>(y_pc, usize{5}, usize{1}),
                              keel::MatRef<f64>(z_ctrl, usize{5}, usize{1}),
                              keel::MutMatRef<f64>(r_pc, usize{1}, usize{1}))
              .is_ok(),
          "partialcorr_xyz ok");
    check_near(r_pc[0], 1.0, 1e-12, "partialcorr_xyz exact residual corr = 1");
}

static void test_stage5b_kernels_and_drivers() {
    using namespace keel;
    namespace st = stem::stats;

    // 1. Moving window & spline helpers
    const f64 mv_src[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    f64 mv_dst[5]{};
    check(st::moving_1d(mv_src, st::MovingOp::Mean, i64{1}, i64{1},
                        st::MovingEndpoint::Shrink, 0.0, false, i32{0}, mv_dst).is_ok(),
          "moving_1d mean ok");
    check_near(mv_dst[0], 1.5, 1e-12, "moving_1d mean[0]");
    check_near(mv_dst[2], 3.0, 1e-12, "moving_1d mean[2]");
    check(st::is_strictly_increasing(mv_src), "is_strictly_increasing true");

    // 2. Resampling & combinatorics & RNG
    keel::u64 rng_state = keel::u64{0x123456789abcdef0ULL};
    auto gen_u32 = [&rng_state]() -> keel::u32 {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        return keel::as<keel::u32>((rng_state * keel::u64{0x2545F4914F6CDD1DULL}) >> 32);
    };
    st::RngStreams rng{};
    rng.next_u32 = gen_u32;
    const i64 c52 = st::combnk_count(usize{5}, usize{2});
    check(c52 == i64{10}, "combnk_count(5,2)==10");
    const f64 comb_vals[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    f64 comb_out[20]{};
    check(st::combnk_matrix(comb_vals, usize{2}, keel::MutMatRef<f64>(comb_out, usize{10}, usize{2})).is_ok(),
          "combnk_matrix ok");

    f64 lhs_out[20]{};
    check(st::lhs_design(usize{10}, usize{2}, true, st::LhsCriterion::None, usize{1}, rng,
                         keel::MutMatRef<f64>(lhs_out, usize{10}, usize{2})).is_ok(),
          "lhs_design ok");
    check(lhs_out[0] >= 0.0 && lhs_out[0] <= 1.0, "lhs_design in [0,1]");

    // 3. Fitlm OLS & ADF & Quantile/Mode/Moments/ErrorMetrics
    const f64 lx[4] = {1.0, 2.0, 3.0, 4.0};
    const f64 ly[4] = {3.0, 5.0, 7.0, 9.0};
    auto lm_res = st::fitlm_ols(keel::MatRef<f64>(lx, usize{4}, usize{1}), ly);
    check(lm_res.is_ok(), "fitlm_ols ok");
    check_near(lm_res->beta[0], 1.0, 1e-10, "fitlm_ols intercept");
    check_near(lm_res->beta[1], 2.0, 1e-10, "fitlm_ols slope");

    const f64 q_probs[1] = {0.5};
    f64 q_out[1]{};
    check(st::quantile_1d(mv_src, q_probs, i32{0}, q_out).is_ok(), "quantile_1d ok");
    check_near(q_out[0], 3.0, 1e-12, "quantile_1d median");
    f64 rmse_val = 0.0;
    check(st::rmse_1d(mv_src, mv_src, {}, true, rmse_val).is_ok(), "rmse_1d ok");
    check_near(rmse_val, 0.0, 1e-12, "rmse_1d exact zero");

    // 4. Drivers: anova1_from_arrays, anova2_replicated_compute, bootstrp_run, jackknife_run, crossval_run
    const f64 ay[6] = {1.0, 2.0, 3.0, 10.0, 11.0, 12.0};
    const f64 ag[6] = {1.0, 1.0, 1.0, 2.0, 2.0, 2.0};
    st::Anova1Result a1r{};
    keel::Array<f64> gn, gc, gm;
    f64 sp = 0.0;
    check(st::anova1_from_arrays(ay, ag, a1r, &gn, &gc, &gm, &sp).is_ok(), "anova1_from_arrays ok");
    check(gn.size() == usize{2} && gm[0] < gm[1], "anova1_from_arrays means");

    const f64 a2y[16] = {1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0,
                         5.0, 6.0, 7.0, 8.0, 6.0, 7.0, 8.0, 9.0};
    st::Anova2RepResult a2r{};
    check(st::anova2_replicated_compute(keel::MatRef<f64>(a2y, usize{4}, usize{4}), usize{2}, a2r).is_ok(),
          "anova2_replicated_compute ok");
    check(a2r.df_inter == 3.0, "anova2_replicated_compute df_inter");

    keel::Array<f64> bs_out;
    usize bs_k = usize{0};
    const f64 bx[4] = {1.0, 2.0, 3.0, 4.0};
    check(st::bootstrp_run(
              rng, bx, usize{4}, usize{1}, usize{5},
              [](keel::ArrayRef<f64> s, usize nr, usize, keel::Array<f64>& out) -> bool {
                  f64 sum = 0.0;
                  for (usize i = 0; i < nr; ++i) sum += s[i];
                  out.push_back(sum / keel::as<f64>(nr));
                  return true;
              },
              bs_out, bs_k)
              .is_ok(),
          "bootstrp_run ok");
    check(bs_k == usize{1} && bs_out.size() == usize{5}, "bootstrp_run shape");

    keel::Array<f64> jk_out;
    usize jk_k = usize{0};
    check(st::jackknife_run(
              bx, usize{4}, usize{1},
              [](keel::ArrayRef<f64> s, usize nr, usize, keel::Array<f64>& out) -> bool {
                  f64 sum = 0.0;
                  for (usize i = 0; i < nr; ++i) sum += s[i];
                  out.push_back(sum / keel::as<f64>(nr));
                  return true;
              },
              jk_out, jk_k)
              .is_ok(),
          "jackknife_run ok");
    check(jk_k == usize{1} && jk_out.size() == usize{4}, "jackknife_run shape");

    // 5. fillmissing_knn_run + fillmissing_series_run
    const f64 nanv = keel::Limits<f64>::quiet_nan();
    const f64 fm_in[6] = {1.0, nanv, 3.0, 1.0, 2.0, 3.0};
    f64 fm_out[6]{};
    keel::u8 fm_miss[6] = {u8{0}, u8{1}, u8{0}, u8{0}, u8{0}, u8{0}};
    keel::u8 fm_filled[6]{};
    check(st::fillmissing_series_run(
              fm_in, {}, false, usize{3}, usize{2}, false, fm_miss, i32{5},
              {}, {}, i32{0}, {}, {}, {}, keel::Limits<f64>::infinity(),
              i64{0}, i64{0}, 0.0, 0.0, false, false, 0.0, 0.0, {}, {},
              fm_out, {}, fm_filled).is_ok(),
          "fillmissing_series_run ok");
    check_near(fm_out[1], 2.0, 1e-12, "fillmissing_series_run interp");
    check(fm_filled[1] == u8{1} && fm_filled[0] == u8{0}, "fillmissing_series_run mask");

    // 6. Noncentral t and F distributions
    check_near(st::nct_cdf(st::nct_inv(0.75, 5.0, 1.5), 5.0, 1.5), 0.75, 1e-10, "nct_inv roundtrip");
    check(st::nct_pdf(1.5, 5.0, 1.5) > 0.0, "nct_pdf positive");
    check_near(st::ncf_cdf(st::ncf_inv(0.75, 4.0, 8.0, 2.0), 4.0, 8.0, 2.0), 0.75, 1e-10, "ncf_inv roundtrip");
    check(st::ncf_pdf(2.0, 4.0, 8.0, 2.0) > 0.0, "ncf_pdf positive");

    // 7. Histogram auto-binning, normalization, discretize_1d & histc_1d / histc_2d
    const f64 asc_edges[4] = {0.0, 1.0, 2.0, 3.0};
    const f64 bad_edges[3] = {0.0, 2.0, 1.0};
    check(st::is_nondecreasing(asc_edges), "is_nondecreasing true");
    check(!st::is_nondecreasing(bad_edges), "is_nondecreasing false");

    const f64 hx[6] = {-0.5, 0.0, 0.5, 1.5, 3.0, nanv};
    f64 hcounts[3]{};
    f64 hbins[6]{};
    check(st::histcounts_1d(hx, asc_edges, st::HistNorm::Count, hcounts, hbins).is_ok(), "histcounts count");
    check_near(hcounts[0], 2.0, 1e-12, "hc bin 0");
    check_near(hcounts[1], 1.0, 1e-12, "hc bin 1");
    check_near(hcounts[2], 1.0, 1e-12, "hc bin 2");
    check_near(hbins[0], 0.0, 1e-12, "hc idx 0");
    check_near(hbins[4], 3.0, 1e-12, "hc idx 4");
    check_near(hbins[5], 0.0, 1e-12, "hc idx 5");

    f64 hcdf[3]{};
    check(st::histcounts_1d(hx, asc_edges, st::HistNorm::Cdf, hcdf).is_ok(), "histcounts cdf");
    check_near(hcdf[2], 4.0 / 6.0, 1e-12, "hc cdf last");

    f64 dbins[6]{};
    check(st::discretize_1d(hx, asc_edges, dbins).is_ok(), "discretize ok");
    check(keel::is_nan(dbins[0]) && keel::is_nan(dbins[5]), "discretize nan");
    check_near(dbins[1], 1.0, 1e-12, "discretize in-range");

    f64 hccounts[4]{};
    f64 hcbins[6]{};
    check(st::histc_1d(hx, asc_edges, hccounts, hcbins).is_ok(), "histc_1d ok");
    check_near(hccounts[2], 0.0, 1e-12, "histc_1d bin 2");
    check_near(hccounts[3], 1.0, 1e-12, "histc_1d exact last edge");
    check_near(hcbins[4], 4.0, 1e-12, "histc_1d bin idx last");

    // 2x2 matrix col-major: [[0.5, 2.0], [3.0, 5.0]]
    const f64 hm[4] = {0.5, 3.0, 2.0, 5.0};
    f64 hm_out[8]{};
    f64 hm_bins[4]{};
    check(st::histc_2d(keel::MatRef<f64>(hm, 2u, 2u), asc_edges, 2,
                       keel::MutMatRef<f64>(hm_out, 2u, 4u), hm_bins)
              .is_ok(),
          "histc_2d dim=2 ok");
    check_near(hm_out[0], 1.0, 1e-12, "histc_2d row 0 bin 0");
    check_near(hm_out[4], 1.0, 1e-12, "histc_2d row 0 bin 2");
    check_near(hm_out[5], 0.0, 1e-12, "histc_2d row 1 bin 2");
    check_near(hm_out[7], 1.0, 1e-12, "histc_2d row 1 bin 3");

    st::HistBinSpec spec{};
    spec.method = st::HistBinMethod::Sturges;
    const auto auto_e = st::hist_auto_edges(hm, spec);
    check(auto_e.size() >= 2u && st::is_nondecreasing(auto_e.as_ref()), "hist_auto_edges");
}

void test_group_accum_and_setops() {
    namespace st = stem::stats;
    using keel::f64;
    using keel::u8;
    using keel::usize;
    using keel::c64;
    const f64 nanv = keel::kNaN;

    // 1. accum_resolve_shape + accumarray_f64
    {
        keel::Array<usize> shape;
        check(st::accum_resolve_shape(keel::MatRef<f64>{}, {}, shape) == st::AccumError::Ok,
              "accum_resolve_shape empty");
        check(shape.size() == usize{1} && shape[0] == usize{0},
              "accum_resolve_shape empty dims");

        const f64 subs_2c[2] = {1.0, 2.0};
        const usize bad_user[1] = {usize{3}};
        check(st::accum_resolve_shape(keel::MatRef<f64>(subs_2c, usize{1}, usize{2}), bad_user, shape) ==
                  st::AccumError::SizeRank,
              "accum_resolve_shape sizeRank");

        const f64 subs_bad_int[2] = {1.0, 2.3};
        check(st::accum_resolve_shape(keel::MatRef<f64>(subs_bad_int, usize{2}, usize{1}), {}, shape) ==
                  st::AccumError::SubNotInteger,
              "accum_resolve_shape subNotInteger");

        const f64 subs_bad_rng[2] = {0.0, -1.0};
        check(st::accum_resolve_shape(keel::MatRef<f64>(subs_bad_rng, usize{2}, usize{1}), {}, shape) ==
                  st::AccumError::SubRange,
              "accum_resolve_shape subRange");

        // Near-integer tolerance + 2D subs + reducers
        const f64 subs2d[8] = {1.0, 2.0 + 1e-11, 2.0, 1.0,
                               1.0, 1.0,         1.0, 2.0};
        check(st::accum_resolve_shape(keel::MatRef<f64>(subs2d, usize{4}, usize{2}), {}, shape) == st::AccumError::Ok,
              "accum_resolve_shape 2d ok");
        check(shape.size() == usize{2} && shape[0] == usize{2} && shape[1] == usize{2},
              "accum_resolve_shape 2d values");

        const f64 vals2d[4] = {10.0, 2.0, 6.0, 5.0};
        f64 out2d[4]{};
        check(st::accumarray_f64(keel::MatRef<f64>(subs2d, usize{4}, usize{2}), vals2d, false, 0.0,
                                 shape.as_ref(), st::AccumOp::Mean, -1.0, out2d) == st::AccumError::Ok,
              "accumarray 2d mean ok");
        check_near(out2d[0], 10.0, 1e-12, "accumarray mean (1,1)");
        check_near(out2d[1], 4.0, 1e-12, "accumarray mean (2,1)");
        check_near(out2d[2], 5.0, 1e-12, "accumarray mean (1,2)");
        check_near(out2d[3], -1.0, 1e-12, "accumarray mean fill");

        check(st::accumarray_f64(keel::MatRef<f64>(subs2d, usize{4}, usize{2}), vals2d, false, 0.0,
                                 shape.as_ref(), st::AccumOp::Max, 0.0, out2d) == st::AccumError::Ok,
              "accumarray 2d max ok");
        check_near(out2d[1], 6.0, 1e-12, "accumarray max (2,1)");

        check(st::accumarray_f64(keel::MatRef<f64>(subs2d, usize{4}, usize{2}), vals2d, false, 0.0,
                                 shape.as_ref(), st::AccumOp::Min, 99.0, out2d) == st::AccumError::Ok,
              "accumarray 2d min ok");
        check_near(out2d[1], 2.0, 1e-12, "accumarray min (2,1)");
        check_near(out2d[3], 99.0, 1e-12, "accumarray min fill");

        check(st::accumarray_f64(keel::MatRef<f64>(subs2d, usize{4}, usize{2}), vals2d, false, 0.0,
                                 shape.as_ref(), st::AccumOp::Prod, 1.0, out2d) == st::AccumError::Ok,
              "accumarray 2d prod ok");
        check_near(out2d[1], 12.0, 1e-12, "accumarray prod (2,1)");

        const f64 bool_vals[4] = {1.0, 0.0, 1.0, 0.0};
        check(st::accumarray_f64(keel::MatRef<f64>(subs2d, usize{4}, usize{2}), bool_vals, false, 0.0,
                                 shape.as_ref(), st::AccumOp::All, 0.0, out2d) == st::AccumError::Ok,
              "accumarray 2d all ok");
        check_near(out2d[0], 1.0, 1e-12, "accumarray all (1,1)");
        check_near(out2d[1], 0.0, 1e-12, "accumarray all (2,1)");
        check(st::accumarray_f64(keel::MatRef<f64>(subs2d, usize{4}, usize{2}), bool_vals, false, 0.0,
                                 shape.as_ref(), st::AccumOp::Any, 0.0, out2d) == st::AccumError::Ok,
              "accumarray 2d any ok");
        check_near(out2d[1], 1.0, 1e-12, "accumarray any (2,1)");
        check_near(out2d[2], 0.0, 1e-12, "accumarray any (1,2)");

        // Parallel L2-resident 1D sum fast path (scalar u32 path & f64 vector path & deterministic bad row)
        const usize big_n = usize{70000};
        const usize big_bins = usize{16};
        keel::Array<f64> big_subs(big_n);
        keel::Array<f64> big_vals(big_n);
        for (usize i = 0u; i < big_n; ++i) {
            big_subs[i] = keel::as<f64>((i % big_bins) + 1u);
            big_vals[i] = 2.5;
        }
        const usize par_shape[1] = {big_bins};
        f64 par_out[16]{};
        check(st::accumarray_f64(keel::MatRef<f64>(big_subs.as_ref(), big_n, usize{1}), {}, true, 3.0,
                                 par_shape, st::AccumOp::Sum, 0.0, par_out) == st::AccumError::Ok,
              "accumarray parallel scalar sum ok");
        check_near(par_out[0], 3.0 * keel::as<f64>(big_n / big_bins), 1e-9, "accumarray parallel scalar bin 0");

        check(st::accumarray_f64(keel::MatRef<f64>(big_subs.as_ref(), big_n, usize{1}), big_vals.as_ref(), false, 0.0,
                                 par_shape, st::AccumOp::Sum, 0.0, par_out) == st::AccumError::Ok,
              "accumarray parallel vec sum ok");
        check_near(par_out[1], 2.5 * keel::as<f64>(big_n / big_bins), 1e-9, "accumarray parallel vec bin 1");

        big_subs[usize{50000}] = 1.5;
        big_subs[usize{60000}] = 999.0;
        check(st::accumarray_f64(keel::MatRef<f64>(big_subs.as_ref(), big_n, usize{1}), {}, true, 1.0,
                                 par_shape, st::AccumOp::Sum, 0.0, par_out) == st::AccumError::SubNotInteger,
              "accumarray parallel deterministic earliest bad row");
    }

    // 2. Group operations
    {
        const f64 g_in[6] = {20.0, 10.0, nanv, 20.0, 10.0, nanv};
        keel::Array<usize> g_ids;
        keel::Array<f64> g_uniq;
        st::group_assign_f64(g_in, g_ids, g_uniq);
        check(g_uniq.size() == usize{2} && g_uniq[0] == 10.0 && g_uniq[1] == 20.0, "group_assign unique");
        check(g_ids[0] == usize{2} && g_ids[1] == usize{1} && g_ids[2] == usize{0}, "group_assign ids");

        const f64 gm_in[8] = {1.0, 2.0, 1.0, nanv,  10.0, 10.0, 10.0, 20.0};
        keel::Array<usize> gm_ids;
        keel::Array<f64> gm_uniq;
        usize gm_n = 0u;
        st::group_assign_multi_f64(keel::MatRef<f64>(gm_in, usize{4}, usize{2}), gm_ids, gm_uniq, gm_n);
        check(gm_n == usize{2} && gm_ids[0] == usize{1} && gm_ids[1] == usize{2} &&
                  gm_ids[2] == usize{1} && gm_ids[3] == usize{0},
              "group_assign_multi_f64");

        const auto gc = st::groupcounts_f64(g_in);
        check(gc.counts.size() == usize{3} && gc.counts[0] == 2.0 && gc.counts[1] == 2.0 && gc.counts[2] == 2.0,
              "groupcounts counts");
        check(keel::is_nan(gc.groups[2]), "groupcounts trailing NaN");
        check_near(gc.percents[0], 100.0 / 3.0, 1e-12, "groupcounts percents");

        // 6x2 col-major matrix
        const f64 a_mat[12] = {1.0, 2.0, 10.0, 3.0, 4.0, 20.0,
                               5.0, 6.0, 30.0, 7.0, 8.0, 40.0};
        const f64 a_g[6] = {2.0, 1.0, nanv, 2.0, 1.0, nanv};
        auto gs_mean = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                            st::GroupSummaryOp::Mean);
        check(gs_mean.is_ok(), "groupsummary mean ok");
        check(gs_mean->n_groups == usize{3} && gs_mean->n_cols == usize{2}, "groupsummary shape");
        check_near(gs_mean->values[0], 3.0, 1e-12, "groupsummary g1 c0");
        check_near(gs_mean->values[1], 2.0, 1e-12, "groupsummary g2 c0");
        check_near(gs_mean->values[2], 15.0, 1e-12, "groupsummary nan c0");
        check_near(gs_mean->values[3], 7.0, 1e-12, "groupsummary g1 c1");

        auto gs_bad = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), g_uniq.as_ref(),
                                           st::GroupSummaryOp::Sum);
        check(gs_bad.is_err(), "groupsummary bad g len");

        // grouptransform linearfill
        const f64 lf_in[5] = {1.0, nanv, nanv, 4.0, nanv};
        const f64 lf_g[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
        f64 lf_out[5]{};
        check(st::grouptransform_f64(keel::MatRef<f64>(lf_in, usize{5}, usize{1}), lf_g,
                                     st::GroupTransformOp::LinearFill,
                                     keel::MutMatRef<f64>(lf_out, usize{5}, usize{1}))
                  .is_ok(),
              "grouptransform linearfill ok");
        check_near(lf_out[1], 2.0, 1e-12, "grouptransform linearfill interp 1");
        check_near(lf_out[2], 3.0, 1e-12, "grouptransform linearfill interp 2");
        check_near(lf_out[4], 5.0, 1e-12, "grouptransform linearfill extrap");

        f64 zs_out[12]{};
        check(st::grouptransform_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                     st::GroupTransformOp::ZScore,
                                     keel::MutMatRef<f64>(zs_out, usize{6}, usize{2}))
                  .is_ok(),
              "grouptransform zscore ok");
        check_near(zs_out[0] + zs_out[3], 0.0, 1e-12, "grouptransform zscore zero sum");

        auto gs_med = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                           st::GroupSummaryOp::Median);
        check(gs_med.is_ok() && gs_med->values[0] == 3.0 && gs_med->values[2] == 15.0, "groupsummary median");
        auto gs_max = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                           st::GroupSummaryOp::Max);
        check(gs_max.is_ok() && gs_max->values[0] == 4.0 && gs_max->values[2] == 20.0, "groupsummary max");
        auto gs_min = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                           st::GroupSummaryOp::Min);
        check(gs_min.is_ok() && gs_min->values[0] == 2.0 && gs_min->values[2] == 10.0, "groupsummary min");
        auto gs_var = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                           st::GroupSummaryOp::Var);
        auto gs_std = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                           st::GroupSummaryOp::Std);
        check(gs_var.is_ok() && gs_std.is_ok(), "groupsummary var/std ok");
        check_near(gs_var->values[0], 2.0, 1e-12, "groupsummary var");
        check_near(gs_std->values[0], keel::sqrt(2.0), 1e-12, "groupsummary std");
        auto gs_nu = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                          st::GroupSummaryOp::NumUnique);
        auto gs_nnz = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                           st::GroupSummaryOp::Nnz);
        auto gs_mode = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                            st::GroupSummaryOp::Mode);
        auto gs_all = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                           st::GroupSummaryOp::All);
        auto gs_any = st::groupsummary_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                           st::GroupSummaryOp::Any);
        check(gs_nu.is_ok() && gs_nu->values[0] == 2.0, "groupsummary numunique");
        check(gs_nnz.is_ok() && gs_nnz->values[0] == 2.0, "groupsummary nnz");
        check(gs_mode.is_ok() && gs_mode->values[0] == 2.0, "groupsummary mode");
        check(gs_all.is_ok() && gs_all->values[0] == 1.0, "groupsummary all");
        check(gs_any.is_ok() && gs_any->values[0] == 1.0, "groupsummary any");

        f64 gt_out[12]{};
        check(st::grouptransform_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                     st::GroupTransformOp::MeanCenter,
                                     keel::MutMatRef<f64>(gt_out, usize{6}, usize{2})).is_ok(),
              "grouptransform meancenter");
        check_near(gt_out[0], -1.0, 1e-12, "grouptransform meancenter val");
        check(st::grouptransform_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                     st::GroupTransformOp::Norm,
                                     keel::MutMatRef<f64>(gt_out, usize{6}, usize{2})).is_ok(),
              "grouptransform norm");
        check_near(gt_out[0], 1.0 / keel::sqrt(10.0), 1e-12, "grouptransform norm val");
        check(st::grouptransform_f64(keel::MatRef<f64>(a_mat, usize{6}, usize{2}), a_g,
                                     st::GroupTransformOp::Rescale,
                                     keel::MutMatRef<f64>(gt_out, usize{6}, usize{2})).is_ok(),
              "grouptransform rescale");
        check_near(gt_out[0], 0.0, 1e-12, "grouptransform rescale lo");
        check_near(gt_out[3], 1.0, 1e-12, "grouptransform rescale hi");
        const f64 mf_in[4] = {2.0, nanv, 6.0, 10.0};
        const f64 mf_g[4] = {1.0, 1.0, 1.0, 2.0};
        f64 mf_out[4]{};
        check(st::grouptransform_f64(keel::MatRef<f64>(mf_in, usize{4}, usize{1}), mf_g,
                                     st::GroupTransformOp::MeanFill,
                                     keel::MutMatRef<f64>(mf_out, usize{4}, usize{1})).is_ok(),
              "grouptransform meanfill");
        check_near(mf_out[1], 4.0, 1e-12, "grouptransform meanfill val");
    }

    // 3. Elementwise set ops
    {
        const f64 ux[7] = {3.0, nanv, 1.0, 3.0, 2.0, nanv, 1.0};
        const auto u_sorted = st::unique_f64(ux, false);
        check(u_sorted.size() == usize{5} && u_sorted[0] == 1.0 && u_sorted[2] == 3.0 &&
                  keel::is_nan(u_sorted[3]) && keel::is_nan(u_sorted[4]),
              "unique_f64 sorted");
        const auto u_stable = st::unique_f64(ux, true);
        check(u_stable.size() == usize{5} && u_stable[0] == 3.0 && keel::is_nan(u_stable[1]) &&
                  u_stable[2] == 1.0 && u_stable[3] == 2.0,
              "unique_f64 stable");

        const auto u_idx = st::unique_indexed_f64(ux, false, true);
        check(u_idx.values.size() == usize{5} && u_idx.ia_1based[2] == 4.0 && u_idx.ic_1based[0] == 3.0,
              "unique_indexed_f64 last");
        const auto u_idx_st = st::unique_indexed_f64(ux, true, true);
        check(u_idx_st.values.size() == usize{5} && keel::is_nan(u_idx_st.values[0]) &&
                  u_idx_st.values[1] == 3.0 && u_idx_st.ia_1based[1] == 4.0 &&
                  u_idx_st.values[4] == 1.0 && u_idx_st.ia_1based[4] == 7.0,
              "unique_indexed_f64 stable+last");

        const c64 cx[4] = {c64{0.0, 2.0}, c64{nanv, 1.0}, c64{2.0, 0.0}, c64{2.0, 0.0}};
        const auto uc = st::unique_indexed_c64(cx, false, false);
        check(uc.values.size() == usize{3} && uc.values[0] == c64{2.0, 0.0} &&
                  uc.values[1] == c64{0.0, 2.0} && keel::is_nan(uc.values[2].real()),
              "unique_indexed_c64 mag+angle+nan");
        const auto uc_st = st::unique_indexed_c64(cx, true, true);
        check(uc_st.values.size() == usize{3} && uc_st.values[0] == c64{0.0, 2.0} && uc_st.ia_1based[2] == 4.0,
              "unique_indexed_c64 stable+last");

        keel::Array<keel::String> sx;
        sx.push_back(keel::String("b"));
        sx.push_back(keel::String("a"));
        sx.push_back(keel::String("b"));
        const auto us = st::unique_indexed_str(sx.as_ref(), false, true);
        check(us.values.size() == usize{2} && us.values[0] == "a" && us.values[1] == "b" &&
                  us.ia_1based[1] == 3.0 && us.ic_1based[0] == 2.0,
              "unique_indexed_str");
        const auto us_st = st::unique_indexed_str(sx.as_ref(), true, true);
        check(us_st.values.size() == usize{2} && us_st.values[0] == "b" && us_st.ia_1based[0] == 3.0,
              "unique_indexed_str stable+last");

        const f64 sa[4] = {3.0, 1.0, 2.0, nanv};
        const f64 sb[3] = {2.0, 4.0, 1.0};
        u8 tf[4]{};
        f64 loc[4]{};
        st::ismember_f64(sa, sb, tf, loc);
        check(tf[0] == u8{0} && tf[1] == u8{1} && tf[2] == u8{1} && tf[3] == u8{0}, "ismember_f64 tf");
        check_near(loc[1], 3.0, 1e-12, "ismember_f64 loc");

        const auto sunion = st::set_op_f64(sa, sb, st::BinarySetOp::Union, false);
        check(sunion.size() == usize{4} && sunion[0] == 1.0 && sunion[3] == 4.0, "set_op union");
        const auto sinter = st::set_op_f64(sa, sb, st::BinarySetOp::Intersect, false);
        check(sinter.size() == usize{2} && sinter[0] == 1.0 && sinter[1] == 2.0, "set_op intersect");
        const auto sdiff = st::set_op_f64(sa, sb, st::BinarySetOp::Diff, false);
        check(sdiff.size() == usize{1} && sdiff[0] == 3.0, "set_op diff");
        const auto sxor = st::set_op_f64(sa, sb, st::BinarySetOp::Xor, false);
        check(sxor.size() == usize{3} && sxor[0] == 3.0 && sxor[1] == 4.0 && keel::is_nan(sxor[2]), "set_op xor");
        const auto idx_u = st::set_op_indices_f64(st::BinarySetOp::Union, sa, sb, sunion.as_ref(), true);
        check(idx_u.ia_1based.size() == usize{3} && idx_u.ib_1based.size() == usize{1} &&
                  idx_u.ib_1based[0] == 2.0,
              "set_op_indices_f64 union");
        const auto idx_i = st::set_op_indices_f64(st::BinarySetOp::Intersect, sa, sb, sinter.as_ref(), true);
        check(idx_i.ia_1based.size() == usize{2} && idx_i.ib_1based.size() == usize{2} &&
                  idx_i.ia_1based[0] == 2.0 && idx_i.ib_1based[0] == 3.0,
              "set_op_indices_f64 intersect");

        const c64 ca[2] = {c64{1.0, 1.0}, c64{2.0, 0.0}};
        const c64 cb[2] = {c64{2.0, 0.0}, c64{0.0, 3.0}};
        u8 ctf[2]{};
        f64 cloc[2]{};
        st::ismember_c64(ca, cb, ctf, cloc);
        check(ctf[0] == u8{0} && ctf[1] == u8{1} && cloc[1] == 1.0, "ismember_c64");
        const auto cu = st::set_op_c64(ca, cb, st::BinarySetOp::Union, false);
        const auto ci = st::set_op_c64(ca, cb, st::BinarySetOp::Intersect, false);
        const auto cd = st::set_op_c64(ca, cb, st::BinarySetOp::Diff, false);
        const auto cxor = st::set_op_c64(ca, cb, st::BinarySetOp::Xor, false);
        check(cu.size() == usize{3} && ci.size() == usize{1} && cd.size() == usize{1}, "set_op_c64 u/i/d");
        check(cxor.size() == usize{2} && cxor[0] == c64{1.0, 1.0} && cxor[1] == c64{0.0, 3.0}, "set_op_c64 xor");
    }

    // 4. Row-wise set ops & tolerance queries
    {
        // 4x2 col-major: rows [3 1; 1 2; 3 1; nan 0]
        const f64 rm[8] = {3.0, 1.0, 3.0, nanv,
                           1.0, 2.0, 1.0, 0.0};
        const auto ur = st::unique_rows_f64(keel::MatRef<f64>(rm, usize{4}, usize{2}), false, false, true);
        check(ur.out_rows == usize{3} && ur.cols == usize{2}, "unique_rows out_rows");
        check(ur.rows_colmajor[0] == 1.0 && ur.rows_colmajor[1] == 3.0 && keel::is_nan(ur.rows_colmajor[2]),
              "unique_rows col 0");
        check_near(ur.ia_1based[0], 2.0, 1e-12, "unique_rows ia");
        const auto ur_st = st::unique_rows_f64(keel::MatRef<f64>(rm, usize{4}, usize{2}), true, true, true);
        check(ur_st.out_rows == usize{3} && ur_st.rows_colmajor[0] == 1.0 &&
                  ur_st.rows_colmajor[1] == 3.0 && ur_st.ia_1based[0] == 2.0 && ur_st.ia_1based[1] == 3.0,
              "unique_rows stable+last");

        // 2x2 col-major: rows [3 1; 9 9]
        const f64 rb[4] = {3.0, 9.0, 1.0, 9.0};
        u8 rtf[4]{};
        f64 rloc[4]{};
        st::ismember_rows_f64(keel::MatRef<f64>(rm, usize{4}, usize{2}),
                              keel::MatRef<f64>(rb, usize{2}, usize{2}), rtf, rloc);
        check(rtf[0] == u8{1} && rtf[1] == u8{0} && rtf[2] == u8{1} && rtf[3] == u8{0}, "ismember_rows tf");
        check_near(rloc[0], 1.0, 1e-12, "ismember_rows loc");

        const auto runion = st::set_op_rows_f64(keel::MatRef<f64>(rm, usize{4}, usize{2}),
                                                keel::MatRef<f64>(rb, usize{2}, usize{2}),
                                                st::BinarySetOp::Union, true);
        check(runion.out_rows == usize{4}, "set_op_rows union");
        const auto rinter = st::set_op_rows_f64(keel::MatRef<f64>(rm, usize{4}, usize{2}),
                                                keel::MatRef<f64>(rb, usize{2}, usize{2}),
                                                st::BinarySetOp::Intersect, true);
        check(rinter.out_rows == usize{1} && rinter.ia_1based[0] == 1.0 && rinter.ib_1based[0] == 1.0,
              "set_op_rows intersect");
        const auto rdiff = st::set_op_rows_f64(keel::MatRef<f64>(rm, usize{4}, usize{2}),
                                               keel::MatRef<f64>(rb, usize{2}, usize{2}),
                                               st::BinarySetOp::Diff, true);
        check(rdiff.out_rows == usize{2}, "set_op_rows diff");
        const auto rxor = st::set_op_rows_f64(keel::MatRef<f64>(rm, usize{4}, usize{2}),
                                              keel::MatRef<f64>(rb, usize{2}, usize{2}),
                                              st::BinarySetOp::Xor, true);
        check(rxor.out_rows == usize{3} && rxor.ia_1based.size() == usize{2} && rxor.ib_1based.size() == usize{1},
              "set_op_rows xor");

        const f64 au1[4] = {1.0, 2.0, nanv, nanv};
        const f64 au2[4] = {1.0, 2.0, 1.0, nanv};
        check(st::allunique_f64(au1), "allunique true");
        check(!st::allunique_f64(au2), "allunique false");
        check(st::numunique_f64(au1) == usize{4}, "numunique 4");

        const f64 tol_a[3] = {1.0, 1.0001, 5.0};
        const f64 tol_s[2] = {1.0, 2.0};
        u8 tol_tf[3]{};
        st::ismembertol_f64(tol_a, tol_s, 1e-3, tol_tf);
        check(tol_tf[0] == u8{1} && tol_tf[1] == u8{1} && tol_tf[2] == u8{0}, "ismembertol");

        const f64 ut_x[5] = {1.0, 1.0005, 1.002, nanv, 3.0};
        const auto ut_out = st::uniquetol_f64(ut_x, 1e-3);
        check(ut_out.size() == usize{3} && ut_out[0] == 1.0 && ut_out[1] == 3.0 && keel::is_nan(ut_out[2]),
              "uniquetol");
        const auto ut_idx = st::uniquetol_indexed_f64(ut_x, 1e-3);
        check(ut_idx.values.size() == usize{3} && ut_idx.ia_1based[0] == 1.0 && ut_idx.ic_1based[1] == 1.0,
              "uniquetol_indexed");

        // String setops, allunique/numunique c64/str, complex set_op_indices, ismembertol loc
        keel::Array<keel::String> sa_str;
        sa_str.push_back(keel::String("b"));
        sa_str.push_back(keel::String("a"));
        sa_str.push_back(keel::String("c"));
        keel::Array<keel::String> sb_str;
        sb_str.push_back(keel::String("c"));
        sb_str.push_back(keel::String("b"));
        u8 stf[3]{};
        f64 sloc[3]{};
        st::ismember_str(sa_str.as_ref(), sb_str.as_ref(), stf, sloc);
        check(stf[0] == u8{1} && stf[1] == u8{0} && stf[2] == u8{1} && sloc[0] == 2.0 && sloc[2] == 1.0,
              "ismember_str");
        const auto su_str = st::set_op_str(sa_str.as_ref(), sb_str.as_ref(), st::BinarySetOp::Union, false);
        check(su_str.size() == usize{3} && su_str[0] == "a" && su_str[1] == "b" && su_str[2] == "c", "set_op_str union");
        const auto si_str = st::set_op_indices_str(st::BinarySetOp::Intersect, sa_str.as_ref(), sb_str.as_ref(),
                                                   sb_str.as_ref(), true);
        check(si_str.ia_1based.size() == usize{2} && si_str.ia_1based[0] == 3.0 && si_str.ib_1based[0] == 1.0,
              "set_op_indices_str");
        check(st::allunique_str(sa_str.as_ref()) && st::numunique_str(sa_str.as_ref()) == usize{3},
              "allunique/numunique str");

        const c64 ca2[3] = {c64{1.0, 1.0}, c64{2.0, 0.0}, c64{1.0, 1.0}};
        check(!st::allunique_c64(ca2) && st::numunique_c64(ca2) == usize{2}, "allunique/numunique c64");
        const c64 cb2[2] = {c64{2.0, 0.0}, c64{0.0, 3.0}};
        const auto ci2 = st::set_op_c64(ca2, cb2, st::BinarySetOp::Intersect, false);
        const auto ci2_idx = st::set_op_indices_c64(st::BinarySetOp::Intersect, ca2, cb2, ci2.as_ref(), true);
        check(ci2_idx.ia_1based.size() == usize{1} && ci2_idx.ia_1based[0] == 2.0 && ci2_idx.ib_1based[0] == 1.0,
              "set_op_indices_c64");
        f64 tol_loc[3]{};
        st::ismembertol_f64(tol_a, tol_s, 1e-3, tol_tf, tol_loc);
        check(tol_loc[0] == 1.0 && tol_loc[1] == 1.0 && tol_loc[2] == 0.0, "ismembertol loc");
    }

    // 5. histc_strided, discretize_1d_ex, histcounts2_2d, splitapply_buckets, vec2ind, nn_dist, accumarray_c64
    {
        const f64 hc_in[6] = {0.5, 1.5, 2.5, 0.2, 1.8, 3.0};
        const f64 hc_ed[4] = {0.0, 1.0, 2.0, 3.0};
        f64 hc_cnt[8]{};
        f64 hc_bin[6]{};
        check(st::histc_strided(hc_in, hc_ed, usize{2}, usize{3}, usize{1}, hc_cnt, hc_bin).is_ok(),
              "histc_strided ok");
        check(hc_cnt[0] == 1.0 && hc_cnt[1] == 1.0 && hc_cnt[2] == 1.0 && hc_cnt[3] == 0.0, "histc_strided col0");
        check(hc_cnt[4] == 1.0 && hc_cnt[5] == 1.0 && hc_cnt[6] == 0.0 && hc_cnt[7] == 1.0, "histc_strided col1");

        const f64 disc_x[4] = {0.0, 1.0, 2.0, 3.0};
        const f64 disc_e[4] = {0.0, 1.0, 2.0, 3.0};
        f64 disc_l[4]{};
        f64 disc_r[4]{};
        check(st::discretize_1d_ex(disc_x, disc_e, false, disc_l).is_ok(), "discretize left");
        check(st::discretize_1d_ex(disc_x, disc_e, true, disc_r).is_ok(), "discretize right");
        check(disc_l[1] == 2.0 && disc_r[1] == 1.0 && disc_r[2] == 2.0, "discretize right boundary");
        const f64 disc_vals[3] = {10.0, 20.0, 30.0};
        f64 disc_mapped[4]{};
        check(st::discretize_values_f64(disc_l, disc_vals, disc_mapped).is_ok(), "discretize_values");
        check(disc_mapped[1] == 20.0, "discretize_values mapped");

        const f64 h2x[4] = {0.2, 0.8, 1.2, 1.9};
        const f64 h2y[4] = {0.5, 1.5, 0.5, 1.5};
        const f64 xe[3] = {0.0, 1.0, 2.0};
        const f64 ye[3] = {0.0, 1.0, 2.0};
        f64 h2c[4]{};
        f64 bx[4]{};
        f64 by[4]{};
        check(st::histcounts2_2d(h2x, h2y, xe, ye, st::HistNorm::Count,
                                 keel::MutMatRef<f64>(h2c, usize{2}, usize{2}), bx, by).is_ok(),
              "histcounts2_2d");
        check(h2c[0] == 1.0 && h2c[1] == 1.0 && h2c[2] == 1.0 && h2c[3] == 1.0, "histcounts2_2d counts");
        check(bx[0] == 1.0 && by[1] == 2.0, "histcounts2_2d bins");

        st::Hist2BinSpec h2spec;
        h2spec.has_num_bins = true;
        h2spec.num_bins_x = 2.0;
        h2spec.num_bins_y = 2.0;
        keel::Array<f64> axe, aye;
        check(st::histcounts2_auto_edges(h2x, h2y, h2spec, axe, aye).is_ok(), "histcounts2_auto_edges");
        check(axe.size() == usize{3} && aye.size() == usize{3}, "histcounts2_auto_edges len");

        const f64 sp_g[5] = {2.0, 1.0, nanv, 2.0, 0.0};
        const auto sp_b = st::splitapply_buckets_f64(sp_g);
        check(sp_b.gids.size() == usize{2} && sp_b.gids[0] == 1 && sp_b.gids[1] == 2, "splitapply_buckets gids");
        check(sp_b.buckets[0].size() == usize{1} && sp_b.buckets[1].size() == usize{2}, "splitapply_buckets sizes");

        const f64 v2i_m[6] = {0.0, 1.0, 0.0,  0.0, 0.0, 1.0};
        f64 v2i_out[2]{};
        st::vec2ind_f64(keel::MatRef<f64>(v2i_m, usize{3}, usize{2}), v2i_out);
        check(v2i_out[0] == 2.0 && v2i_out[1] == 3.0, "vec2ind_f64");

        const f64 w_m[6] = {1.0, 4.0, 2.0, 5.0, 3.0, 6.0}; // 2x3 col-major: [1 2 3; 4 5 6]
        const f64 p_m[6] = {1.0, 2.0, 3.0, 0.0, 1.0, 2.0}; // 3x2 col-major: [1 0; 2 1; 3 2]
        f64 d_out[4]{};
        st::nn_dist_cross_f64(keel::MatRef<f64>(w_m, usize{2}, usize{3}),
                              keel::MatRef<f64>(p_m, usize{3}, usize{2}),
                              keel::MutMatRef<f64>(d_out, usize{2}, usize{2}));
        check_near(d_out[0], 0.0, 1e-12, "nn_dist_cross_f64 (0,0)");
        check_near(d_out[1], keel::sqrt(27.0), 1e-12, "nn_dist_cross_f64 (1,0)");
        check_near(d_out[2], keel::sqrt(3.0), 1e-12, "nn_dist_cross_f64 (0,1)");
        check_near(d_out[3], keel::sqrt(48.0), 1e-12, "nn_dist_cross_f64 (1,1)");

        const f64 ac_subs[3] = {1.0, 2.0, 1.0};
        const c64 ac_vals[3] = {c64{1.0, 2.0}, c64{3.0, -1.0}, c64{4.0, 1.0}};
        const usize ac_shape[1] = {usize{2}};
        c64 ac_out[2]{};
        check(st::accumarray_c64(keel::MatRef<f64>(ac_subs, usize{3}, usize{1}), ac_vals, false, c64{},
                                 ac_shape, st::AccumOp::Sum, c64{}, ac_out) == st::AccumError::Ok,
              "accumarray_c64");
        check_near(ac_out[0].real(), 5.0, 1e-12, "accumarray_c64 re0");
        check_near(ac_out[0].imag(), 3.0, 1e-12, "accumarray_c64 im0");
    }
}

void test_wave5_2_extracts() {
    using namespace keel;
    namespace st = stem::stats;

    // 1. Noncentral t and F moments (nct_stat, ncf_stat)
    {
        const auto s1 = st::nct_stat(10.0, 2.0);
        check_near(s1.mean, 2.1674446159, 1e-9, "nct_stat(10, 2) mean");
        check_near(s1.var, 1.5521838371, 1e-9, "nct_stat(10, 2) var");

        const auto s2 = st::nct_stat(5.0, 1.5);
        check_near(s2.mean, 1.7841241162, 1e-9, "nct_stat(5, 1.5) mean");
        check_near(s2.var, 2.2335678048, 1e-9, "nct_stat(5, 1.5) var");

        const auto s_nu1 = st::nct_stat(1.0, 1.0);
        check(is_nan(s_nu1.mean) && is_nan(s_nu1.var), "nct_stat nu=1 -> NaN");

        const auto s_nu15 = st::nct_stat(1.5, 1.0);
        check(!is_nan(s_nu15.mean) && is_nan(s_nu15.var), "nct_stat nu=1.5 -> mean finite, var NaN");

        const auto s_nu2 = st::nct_stat(2.0, 1.0);
        check_near(s_nu2.mean, keel::sqrt(keel::kPi), 1e-12, "nct_stat nu=2 mean");
        check(is_nan(s_nu2.var), "nct_stat nu=2 var NaN");

        const auto s_inf = st::nct_stat(Limits<f64>::infinity(), 2.5);
        check_near(s_inf.mean, 2.5, 1e-15, "nct_stat inf mean");
        check_near(s_inf.var, 1.0, 1e-15, "nct_stat inf var");

        const auto s_huge = st::nct_stat(1e9, 2.5);
        check_near(s_huge.mean, 2.5 * (1.0 + 0.75e-9), 1e-12, "nct_stat huge nu mean");
        check_near(s_huge.var, 1.0 + 2e-9 + 2.5 * 2.5 * 0.5e-9, 1e-12, "nct_stat huge nu var");

        const auto s_zero = st::nct_stat(5.0, 0.0);
        const auto t5 = st::t_stat(5.0);
        check_near(s_zero.mean, t5.mean, 1e-15, "nct_stat delta=0 mean");
        check_near(s_zero.var, t5.var, 1e-15, "nct_stat delta=0 var");

        const auto s_bad = st::nct_stat(-1.0, 1.0);
        check(is_nan(s_bad.mean) && is_nan(s_bad.var), "nct_stat bad nu -> NaN");

        const auto f1 = st::ncf_stat(5.0, 10.0, 3.0);
        check_near(f1.mean, 2.0, 1e-12, "ncf_stat(5, 10, 3) mean");
        check_near(f1.var, 3.1666666667, 1e-9, "ncf_stat(5, 10, 3) var");

        const auto f2 = st::ncf_stat(8.0, 20.0, 2.0);
        check_near(f2.mean, 1.3888888889, 1e-9, "ncf_stat(8, 20, 2) mean");
        check_near(f2.var, 0.7619598765, 1e-9, "ncf_stat(8, 20, 2) var");

        const auto f0 = st::ncf_stat(5.0, 10.0, 0.0);
        const auto fc = st::f_stat(5.0, 10.0);
        check_near(f0.mean, fc.mean, 1e-12, "ncf_stat delta=0 mean");
        check_near(f0.var, fc.var, 1e-12, "ncf_stat delta=0 var");

        const auto f_nu2_2 = st::ncf_stat(5.0, 2.0, 3.0);
        check(is_nan(f_nu2_2.mean) && is_nan(f_nu2_2.var), "ncf_stat nu2=2 -> NaN");

        const auto f_nu2_4 = st::ncf_stat(5.0, 4.0, 3.0);
        check_near(f_nu2_4.mean, 3.2, 1e-12, "ncf_stat nu2=4 mean");
        check(is_nan(f_nu2_4.var), "ncf_stat nu2=4 var NaN");

        const auto f_inf2 = st::ncf_stat(5.0, Limits<f64>::infinity(), 3.0);
        check_near(f_inf2.mean, 1.6, 1e-12, "ncf_stat nu2=inf mean");
        check_near(f_inf2.var, 0.88, 1e-12, "ncf_stat nu2=inf var");

        const auto f_neg = st::ncf_stat(5.0, 10.0, -1.0);
        check_near(f_neg.mean, 1.0, 1e-12, "ncf_stat neg delta mean");
        check_near(f_neg.var, 5.0 / 6.0, 1e-12, "ncf_stat neg delta var");

        const auto f_bad = st::ncf_stat(5.0, 10.0, Limits<f64>::quiet_nan());
        check(is_nan(f_bad.mean) && is_nan(f_bad.var), "ncf_stat nan delta -> NaN");
    }

    // 2. Correlation p-value, Fisher-z CI, and matrix helper
    {
        const f64 r_val = 5.0 / 6.0; // corr([1 2 4 3 5 7 6 8], [2 1 3 5 4 6 8 7])
        const auto ci95 = st::corr_pearson_ci(r_val, usize{8}, 0.05);
        check_near(ci95.lower, 0.3116980572, 1e-9, "corr_pearson_ci 95 lo");
        check_near(ci95.upper, 0.9689892089, 1e-9, "corr_pearson_ci 95 hi");

        const auto ci90 = st::corr_pearson_ci(r_val, usize{8}, 0.10);
        check_near(ci90.lower, 0.4328079594, 1e-9, "corr_pearson_ci 90 lo");
        check_near(ci90.upper, 0.9590994664, 1e-9, "corr_pearson_ci 90 hi");

        const auto ci_one = st::corr_pearson_ci(1.0, usize{2}, 0.05);
        check_near(ci_one.lower, 1.0, 1e-15, "corr_pearson_ci r=1 lo");
        check_near(ci_one.upper, 1.0, 1e-15, "corr_pearson_ci r=1 hi");

        const auto ci_neg = st::corr_pearson_ci(-1.0, usize{2}, 0.05);
        check_near(ci_neg.lower, -1.0, 1e-15, "corr_pearson_ci r=-1 lo");
        check_near(ci_neg.upper, -1.0, 1e-15, "corr_pearson_ci r=-1 hi");

        const auto ci_n3 = st::corr_pearson_ci(0.5, usize{3}, 0.05);
        check(is_nan(ci_n3.lower) && is_nan(ci_n3.upper), "corr_pearson_ci n<=3 -> NaN");

        const auto ci_nan = st::corr_pearson_ci(Limits<f64>::quiet_nan(), usize{10}, 0.05);
        check(is_nan(ci_nan.lower) && is_nan(ci_nan.upper), "corr_pearson_ci NaN -> NaN");

        // Tails on corr_pearson_pval
        const f64 p_both = st::corr_pearson_pval(st::CorrTail::Both, 0.5, usize{10});
        const f64 p_right = st::corr_pearson_pval(st::CorrTail::Right, 0.5, usize{10});
        const f64 p_left = st::corr_pearson_pval(st::CorrTail::Left, 0.5, usize{10});
        check_near(p_both, 2.0 * p_right, 1e-12, "corr_pearson_pval both == 2*right");
        check_near(p_right + p_left, 1.0, 1e-12, "corr_pearson_pval right + left == 1");
        check(is_nan(st::corr_pearson_pval(st::CorrTail::Both, 0.5, usize{2})),
              "corr_pearson_pval n<=2 -> NaN");

        // Matrix form with pairwise counts
        const f64 r_mat[4] = {1.0, 0.8344971792454872, 0.8344971792454872, 1.0};
        const f64 cnt_mat[4] = {5.0, 4.0, 4.0, 5.0};
        f64 p_mat[4]{}, rl_mat[4]{}, ru_mat[4]{};
        check(st::corr_pearson_stats_matrix(
                  MatRef<f64>(r_mat, usize{2}, usize{2}),
                  MatRef<f64>(cnt_mat, usize{2}, usize{2}), usize{0}, 0.05, st::CorrTail::Both,
                  true, MutMatRef<f64>(p_mat, usize{2}, usize{2}),
                  MutMatRef<f64>(rl_mat, usize{2}, usize{2}),
                  MutMatRef<f64>(ru_mat, usize{2}, usize{2}))
                  .is_ok(),
              "corr_pearson_stats_matrix ok");
        check_near(p_mat[0], 1.0, 1e-15, "corr_pearson_stats_matrix diag p=1");
        check_near(p_mat[1], 0.1655028207545126, 1e-12, "corr_pearson_stats_matrix p");
        check_near(rl_mat[1], -0.6394219353328874, 1e-12, "corr_pearson_stats_matrix rl");
        check_near(ru_mat[1], 0.9964261319726321, 1e-12, "corr_pearson_stats_matrix ru");
        check_near(rl_mat[0], 1.0, 1e-15, "corr_pearson_stats_matrix diag rl=1");
    }

    // 3. GLM links & glmval with CI / options / custom link
    {
        const st::GlmLink links[7] = {st::GlmLink::Identity,  st::GlmLink::Logit,
                                      st::GlmLink::Log,       st::GlmLink::Reciprocal,
                                      st::GlmLink::Probit,    st::GlmLink::ComplLogLog,
                                      st::GlmLink::LogLog};
        const f64 mu = 0.35;
        for (usize i = 0; i < 7; ++i) {
            const f64 eta = st::glm_link(mu, links[i]);
            const f64 rt = st::glm_inv_link(eta, links[i]);
            check_near(rt, mu, 1e-12, "glm_link roundtrip");
            const f64 d1 = st::glm_deta_dmu(mu, links[i]);
            const f64 d2 = st::glm_dmu_deta(eta, links[i]);
            check_near(d1 * d2, 1.0, 1e-11, "glm_deta_dmu * glm_dmu_deta == 1");
        }
        // Power link (p=2, p=0 -> log, p=-0.5)
        check_near(st::glm_inv_link(st::glm_link(0.6, st::GlmLink::Power, 2.0), st::GlmLink::Power, 2.0),
                   0.6, 1e-12, "power=2 roundtrip");
        check_near(st::glm_inv_link(st::glm_link(0.6, st::GlmLink::Power, 0.0), st::GlmLink::Power, 0.0),
                   0.6, 1e-12, "power=0 roundtrip");
        check_near(st::glm_deta_dmu(2.0, st::GlmLink::Power, -0.5) *
                       st::glm_dmu_deta(st::glm_link(2.0, st::GlmLink::Power, -0.5),
                                        st::GlmLink::Power, -0.5),
                   1.0, 1e-12, "power=-0.5 deriv inverse");

        // glmval exact logit predictions
        const f64 b_log[2] = {1.0, 2.0};
        const f64 x_log[3] = {1.0, 2.0, 3.0};
        f64 yhat_log[3]{};
        check(st::glmval(b_log, MatRef<f64>(x_log, usize{3}, usize{1}), st::GlmLink::Logit,
                         yhat_log)
                  .is_ok(),
              "glmval logit ok");
        check_near(yhat_log[0], 0.95257412682243336, 1e-12, "glmval logit row 0");
        check_near(yhat_log[2], 0.9990889488055994, 1e-12, "glmval logit row 2");

        // glmval scalar beta broadcast: beta=[2], X=[1 2 3] (1x3), has_constant=true -> [2 2 4 6]
        const f64 b_scal[1] = {2.0};
        const f64 x_row[3] = {1.0, 2.0, 3.0};
        f64 y_scal[4]{};
        st::GlmValOptions opt_scal;
        check(st::glmval(b_scal, MatRef<f64>(x_row, usize{1}, usize{3}), st::GlmLink::Identity,
                         opt_scal, {}, y_scal)
                  .is_ok(),
              "glmval scalar beta ok");
        check_near(y_scal[0], 2.0, 1e-12, "glmval scalar beta[0]");
        check_near(y_scal[1], 2.0, 1e-12, "glmval scalar beta[1]");
        check_near(y_scal[2], 4.0, 1e-12, "glmval scalar beta[2]");
        check_near(y_scal[3], 6.0, 1e-12, "glmval scalar beta[3]");

        // glmfit -> glm_covb_from_se + glmval bounds (pointwise vs simultaneous, has_constant on/off, offset, binomial_size)
        const f64 x_fit[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
        const f64 y_fit[5] = {5.1, 7.9, 11.05, 13.95, 17.0};
        auto gfit = st::glmfit(MatRef<f64>(x_fit, usize{5}, usize{1}), y_fit, st::GlmDist::Normal,
                               st::GlmLink::Identity);
        check(gfit.is_ok(), "glmfit ok for glmval bounds");
        f64 cov_rebuilt[4]{};
        check(st::glm_covb_from_se(gfit->se.as_ref(), gfit->coeffcorr_view(),
                                   MutMatRef<f64>(cov_rebuilt, usize{2}, usize{2}))
                  .is_ok(),
              "glm_covb_from_se ok");
        for (usize i = 0; i < 4; ++i) {
            check_near(cov_rebuilt[i], gfit->covb[i], 1e-12, "glm_covb_from_se matches covb");
        }

        const f64 xq[2] = {2.0, 4.0};
        f64 yh[2]{}, dlo[2]{}, dhi[2]{}, yhs[2]{}, dlos[2]{}, dhis[2]{};
        st::GlmValOptions opt_pt;
        opt_pt.dfe = gfit->dfe;
        opt_pt.estdisp = gfit->estdisp;
        check(st::glmval(gfit->beta.as_ref(), MatRef<f64>(xq, usize{2}, usize{1}),
                         st::GlmLink::Identity, opt_pt, gfit->covb_view(), yh, dlo, dhi)
                  .is_ok(),
              "glmval pointwise bounds ok");
        check_near(dlo[0], dhi[0], 1e-12, "glmval identity symmetric bounds");
        check(dlo[0] > 0.0, "glmval positive bound");

        st::GlmValOptions opt_sim = opt_pt;
        opt_sim.simultaneous = true;
        check(st::glmval(gfit->beta.as_ref(), MatRef<f64>(xq, usize{2}, usize{1}),
                         st::GlmLink::Identity, opt_sim, gfit->covb_view(), yhs, dlos, dhis)
                  .is_ok(),
              "glmval simultaneous bounds ok");
        check(dlos[0] > dlo[0], "glmval simultaneous strictly wider than pointwise");

        // estdisp = false (normal critical value) vs true (t critical value)
        st::GlmValOptions opt_norm = opt_pt;
        opt_norm.estdisp = false;
        f64 yh_n[2]{}, dlo_n[2]{}, dhi_n[2]{};
        check(st::glmval(gfit->beta.as_ref(), MatRef<f64>(xq, usize{2}, usize{1}),
                         st::GlmLink::Identity, opt_norm, gfit->covb_view(), yh_n, dlo_n, dhi_n)
                  .is_ok(),
              "glmval normal crit ok");
        check(dlo_n[0] < dlo[0], "normal crit narrower than t crit for finite dfe");

        // has_constant = false, offset, binomial_size, and glmval_custom
        const f64 b_nc[2] = {0.5, 1.0};
        const f64 x_nc[4] = {1.0, 2.0, 0.0, 1.0}; // 2x2 col-major: [1 0; 2 1]
        const f64 off_v[2] = {0.1, -0.1};
        const f64 bin_v[2] = {10.0, 20.0};
        st::GlmValOptions opt_nc;
        opt_nc.has_constant = false;
        opt_nc.offset = off_v;
        opt_nc.binomial_size = bin_v;
        f64 yc_builtin[2]{}, yc_custom[2]{};
        check(st::glmval(b_nc, MatRef<f64>(x_nc, usize{2}, usize{2}), st::GlmLink::Log, opt_nc, {},
                         yc_builtin)
                  .is_ok(),
              "glmval no-const + offset + size ok");
        check(st::glmval_custom(
                  b_nc, MatRef<f64>(x_nc, usize{2}, usize{2}),
                  [](f64 eta) noexcept { return keel::exp(eta); }, opt_nc, {}, yc_custom)
                  .is_ok(),
              "glmval_custom ok");
        check_near(yc_builtin[0], 10.0 * keel::exp(0.6), 1e-12, "glmval offset+size row 0");
        check_near(yc_builtin[1], 20.0 * keel::exp(1.9), 1e-12, "glmval offset+size row 1");
        check_near(yc_custom[0], yc_builtin[0], 1e-12, "glmval_custom matches builtin 0");
        check_near(yc_custom[1], yc_builtin[1], 1e-12, "glmval_custom matches builtin 1");
    }

    // 4. Fuzzy C-Means clustering (fcm)
    {
        // 6 points in 2D (col-major 6x2): cluster near (0, 0) and (10, 10)
        const f64 data[12] = {
            0.0, 0.2, -0.2, 10.0, 10.2, 9.8,
            0.0, -0.2, 0.2, 10.0, 9.8, 10.2,
        };
        u64 rng_state = 0x123456789abcdef0ULL;
        auto draw_u = [&rng_state]() noexcept -> f64 {
            rng_state += 0x9e3779b97f4a7c15ULL;
            u64 z = (rng_state ^ (rng_state >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            return as<f64>(z >> 11) * (1.0 / 9007199254740992.0);
        };
        st::RngStreams streams;
        streams.next_uniform = draw_u;

        auto fcm_res = st::fcm(MatRef<f64>(data, usize{6}, usize{2}), usize{2}, {}, streams);
        check(fcm_res.is_ok(), "fcm ok");
        check(fcm_res->cluster_n == usize{2} && fcm_res->data_n == usize{6} &&
                  fcm_res->dim == usize{2},
              "fcm dimensions");
        check(!fcm_res->obj_fcn.empty(), "fcm obj_fcn non-empty");
        for (usize i = 1; i < fcm_res->obj_fcn.size(); ++i) {
            check(fcm_res->obj_fcn[i] <= fcm_res->obj_fcn[i - 1] + 1e-12, "fcm obj non-increasing");
        }

        const auto u_v = fcm_res->u_view();
        for (usize n = 0; n < usize{6}; ++n) {
            const f64 s = u_v(0, n) + u_v(1, n);
            check_near(s, 1.0, 1e-12, "fcm membership col sum == 1");
            check(u_v(0, n) >= 0.0 && u_v(1, n) >= 0.0, "fcm membership non-negative");
        }
        const auto c_v = fcm_res->centers_view();
        const bool order01 = (keel::abs(c_v(0, 0)) < 0.5 && keel::abs(c_v(1, 0) - 10.0) < 0.5);
        const bool order10 = (keel::abs(c_v(1, 0)) < 0.5 && keel::abs(c_v(0, 0) - 10.0) < 0.5);
        check(order01 || order10, "fcm recovers cluster centers");

        // Default RNG fallback works too
        auto fcm_def = st::fcm(MatRef<f64>(data, usize{6}, usize{2}), usize{2});
        check(fcm_def.is_ok(), "fcm default rng ok");

        // Validation errors
        st::FcmOptions bad_opts;
        bad_opts.expo = 1.0;
        check(!st::fcm(MatRef<f64>(data, usize{6}, usize{2}), usize{2}, bad_opts).is_ok(),
              "fcm expo<=1 rejected");
        check(!st::fcm(MatRef<f64>(data, usize{6}, usize{2}), usize{0}).is_ok(),
              "fcm cluster_n==0 rejected");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && keel::StringRef(argv[1]) == "--dump-ref") {
        dump_reference();
        return 0;
    }
    test_continuous_distributions();
    test_discrete_and_descriptive();
    test_distance_and_linkage();
    test_lasso_and_anova();
    test_regress_pca_lda_cluster_tests();
    test_copulas_and_mvdist();
    test_hypothesis_and_fits();
    test_extra_distributions_and_fits();
    test_mvdist_robust_canon_multcompare();
    test_ranks_outliers_smoothing_qmc_kmeans();
    test_hardening_regressions();
    test_kde_ecdf_kendall_detrend_outliers();
    test_stage5b_kernels_and_drivers();
    test_group_accum_and_setops();
    test_wave5_2_extracts();
    if (g_failures == 0) {
        keel::println("ALL stem::stats TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d FAILURE(S)", g_failures);
    return 1;
}
