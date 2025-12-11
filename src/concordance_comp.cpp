#include <RcppArmadillo.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <cmath>

using namespace Rcpp;



// [[Rcpp::plugins(openmp)]]
// [[Rcpp::depends(RcppArmadillo)]]

// [[Rcpp::export]]
DataFrame concordance_comp(
const arma::cube& q_array,   // ndpost x K x ntest
const arma::cube& S_prev,    // ndpost x K x ntest
const arma::umat& pairs,     // npairs x 2
const arma::vec& times,      // length ntest
const arma::ivec& events,    // length ntest
bool comparable_only = true,
int n_threads = 1
) {
int ndpost = q_array.n_rows;
int K = q_array.n_cols;
int npairs = pairs.n_rows;

arma::vec subj1(npairs);
arma::vec subj2(npairs);
arma::vec mean_kappa(npairs);
arma::vec sd_kappa(npairs);
arma::vec ci_lower(npairs);
arma::vec ci_upper(npairs);
arma::ivec truth(npairs);
arma::ivec model(npairs);
arma::ivec concordance(npairs);

arma::vec pvec = {0.025, 0.975};

#ifdef _OPENMP
omp_set_num_threads(n_threads);
#endif

#pragma omp parallel for
for (int p = 0; p < npairs; p++) {

unsigned int i = pairs(p,0);
unsigned int j = pairs(p,1);

subj1(p) = i + 1;
subj2(p) = j + 1;

// Comparable check
bool comp = true;
if (comparable_only) {
  double ti = times(i), tj = times(j);
  int ei = events(i), ej = events(j);

  if (ti < tj && ei == 0) comp = false;
  else if (tj < ti && ej == 0) comp = false;
}

if (!comp) {
  mean_kappa(p) = NA_REAL;
  sd_kappa(p)   = NA_REAL;
  ci_lower(p)   = NA_REAL;
  ci_upper(p)   = NA_REAL;
  truth(p)      = NA_INTEGER;
  model(p)      = NA_INTEGER;
  concordance(p) = NA_INTEGER;
  continue;
}

arma::vec kap(ndpost);

for (int d = 0; d < ndpost; d++) {
  double sum_k = 0.0;
  for (int k = 0; k < K; k++) {
    double qdiff = q_array(d,k,i) - q_array(d,k,j);
    double Sprod = S_prev(d,k,i) * S_prev(d,k,j);
    sum_k += qdiff * Sprod;
  }
  kap(d) = 0.5 * (1.0 - sum_k);
}

double mk = arma::mean(kap);
mean_kappa(p) = mk;
sd_kappa(p)   = arma::stddev(kap);

arma::vec kappa_ci = arma::quantile(kap, pvec);

ci_lower(p) = kappa_ci(0);
ci_upper(p) = kappa_ci(1);

truth(p) = (times(i) < times(j)) ? 1 : 0;
model(p) = (mk > 0.5) ? 1 : 0;
concordance(p) = (truth(p) == model(p)) ? 1 : 0;

}

return DataFrame::create(
_["id_i"] = subj1,
_["id_j"] = subj2,
_["mean_kappa"] = mean_kappa,
_["sd_kappa"] = sd_kappa,
_["ci_lower"] = ci_lower,
_["ci_upper"] = ci_upper,
_["truth"] = truth,
_["model"] = model,
_["concordance"] = concordance
);
}
