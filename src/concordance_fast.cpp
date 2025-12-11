#include <RcppArmadillo.h>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace Rcpp;

// [[Rcpp::plugins(openmp)]]
// [[Rcpp::depends(RcppArmadillo)]]

// Compute pairwise concordance summaries directly in C++
// q_array: ndpost x K x ntest
// S_prev : ndpost x K x ntest
// pairs: npairs x 2 (0-based indexing)

// [[Rcpp::export]]
DataFrame concordance_fast(
const arma::cube& q_array,
const arma::cube& S_prev,
const arma::umat& pairs,
int n_threads = 1
) {
int ndpost = q_array.n_rows;
int K = q_array.n_cols;
int npairs = pairs.n_rows;

// Output vectors
arma::vec subj1(npairs);
arma::vec subj2(npairs);
arma::vec mean_kappa(npairs);
arma::vec sd_kappa(npairs);
arma::vec ci_lower(npairs);
arma::vec ci_upper(npairs);

#pragma omp parallel for num_threads(n_threads)
for (int p = 0; p < npairs; p++) {
unsigned int i = pairs(p,0);
unsigned int j = pairs(p,1);


// Compute kappa for all posterior draws
arma::vec kappa(ndpost);
for (int d = 0; d < ndpost; d++) {
  double sum_k = 0.0;
  for (int k = 0; k < K; k++) {
    double qdiff = q_array(d,k,i) - q_array(d,k,j);
    double Sprod = S_prev(d,k,i) * S_prev(d,k,j);
    sum_k += qdiff * Sprod;
  }
  kappa(d) = 0.5 * (1.0 - sum_k);
}


// Percentiles vector
arma::vec pvec = {0.025, 0.975};

// Compute quantiles for kappa
arma::vec kappa_ci = arma::quantile(kappa, pvec);


// Summary statistics
subj1(p) = i + 1;  // convert to 1-based indexing for R
subj2(p) = j + 1;
mean_kappa(p) = arma::mean(kappa);
sd_kappa(p) = arma::stddev(kappa);
ci_lower(p) = kappa_ci(0);
ci_upper(p) = kappa_ci(1);


}

return DataFrame::create(
_["subj1"] = subj1,
_["subj2"] = subj2,
_["mean"]  = mean_kappa,
_["sd"]    = sd_kappa,
_["ci_lower"] = ci_lower,
_["ci_upper"] = ci_upper
);
}
