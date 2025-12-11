#include <RcppArmadillo.h>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace Rcpp;

// [[Rcpp::plugins(openmp)]]
// [[Rcpp::depends(RcppArmadillo)]]

// Compute concordance chunk in parallel
// q_array: ndpost x K x ntest
// S_prev : ndpost x K x ntest

// [[Rcpp::export]]
List concordance_cpp(
    const arma::cube& q_array,
    const arma::cube& S_prev,
    const arma::umat& pairs,
    int n_threads = 1
) {
  int ndpost = q_array.n_rows;
  int K = q_array.n_cols;
  int npairs = pairs.n_rows;

  arma::mat kappa_all(ndpost, npairs);

  #pragma omp parallel for num_threads(n_threads)
  for (int p = 0; p < npairs; p++) {
    unsigned int i = pairs(p, 0);
    unsigned int j = pairs(p, 1);

    for (int d = 0; d < ndpost; d++) {
      double sum_k = 0.0;
      for (int k = 0; k < K; k++) {
        double qdiff = q_array(d,k,i) - q_array(d,k,j);
        double Sprod = S_prev(d,k,i) * S_prev(d,k,j);
        sum_k += qdiff * Sprod;
      }
      kappa_all(d,p) = 0.5 * (1.0 - sum_k);
    }
  }

  return List::create(
    _["kappa"] = kappa_all
  );
}
