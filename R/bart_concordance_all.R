#' Compute pairwise concordance for all test-subject pairs (vectorized)
#'
#' Compute pairwise concordance-like values for every unique pair of test
#' subjects using posterior survival and event-probability draws. This is a
#' fully vectorized R implementation that returns summary statistics (mean,
#' standard deviation and 95% credible interval) for each pair.
#'
#' @param post A surv.bart object containing at minimum:
#'   \itemize{
#'     \item K: integer, number of time intervals
#'     \item surv.test: numeric matrix of posterior survival probabilities with
#'       dimensions ndpost x (K * ntest)
#'     \item prob.test: numeric matrix of posterior event probabilities with
#'       dimensions ndpost x (K * ntest)
#'   }
#' @return A data.frame with one row per unique subject pair and columns:
#'   \item{subj1}{first subject index (1-based)}
#'   \item{subj2}{second subject index (1-based)}
#'   \item{mean}{posterior mean of the pairwise concordance-like statistic}
#'   \item{sd}{posterior standard deviation}
#'   \item{ci_lower}{2.5% posterior quantile}
#'   \item{ci_upper}{97.5% posterior quantile}
#'
#' @details The function reshapes post$surv.test and post$prob.test into
#'   arrays of dimension (ndpost, K, ntest), constructs S_prev (lagged survival), and computes
#'   \eqn{ \kappa(i,j) = 0.5\cdot\left(1 - \sum_k (q_{d,k,i} - q_{d,k,j})\,S_{\text{prev},d,k,i}\,S_{\text{prev},d,k,j}\right) }
#'   for every posterior draw d and subject pair p. Summaries are computed
#'   across posterior draws for each pair.
#'
#' @importFrom stats quantile sd
#' @importFrom utils combn
#' @export
bart_concordance_all <- function(post) {
  K <- post$K
  ndpost <- nrow(post$surv.test)
  ntest  <- ncol(post$surv.test) / K
  
  # Reshape into 3D arrays: ndpost x K x ntest
  S_array <- array(post$surv.test, dim = c(ndpost, K, ntest))
  prob_array <- array(post$prob.test, dim = c(ndpost, K, ntest))
  q_array <- 1 - prob_array
  
  # Prepend 1's for S(t_0) = 1
  S_prev <- abind::abind(array(1, dim = c(ndpost, 1, ntest)), S_array[, -K, , drop = FALSE], along = 2)
  
  # All subject pairs
  pairs <- t(combn(ntest, 2))
  npairs <- nrow(pairs)
  
  # Fully vectorized computation
  # Extract slices for all pairs: (ndpost, K, npairs)
  q_diff <- q_array[, , pairs[, 1], drop = FALSE] - q_array[, , pairs[, 2], drop = FALSE]
  S_prod <- S_prev[, , pairs[, 1], drop = FALSE] * S_prev[, , pairs[, 2], drop = FALSE]
  
  # Apply colSums across K dimension: (ndpost, npairs)
  kappa_all_pairs <- 0.5 * (1 - apply(q_diff * S_prod, c(1,3), sum))
  
  # Compute pairwise results
  pairwise_results <- data.frame(
    subj1 = pairs[, 1],
    subj2 = pairs[, 2],
    mean  = colMeans(kappa_all_pairs),
    sd    = apply(kappa_all_pairs, 2, sd),
    ci_lower = apply(kappa_all_pairs, 2, quantile, probs = 0.025),
    ci_upper = apply(kappa_all_pairs, 2, quantile, probs = 0.975)
  )
  
  return(pairwise_results)
}