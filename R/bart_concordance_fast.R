
#' Compute pairwise concordance for posterior from surv.bart for all pairs 
#' in a parallelized manner
#'
#' Reshape posterior survival and event-probability arrays and compute
#' pairwise concordance by delegating the heavy work to the compiled
#' concordance_cpp C++ routine.
#'
#' @param post A surv.bart object containing :
#'   \itemize{
#'     \item K: integer, number of time intervals
#'     \item surv.test: numeric matrix of posterior survival probabilities with
#'       dimensions ndpost x (K * ntest)
#'     \item prob.test: numeric matrix of posterior event probabilities with
#'       dimensions ndpost x (K * ntest)
#'   }
#' @param n_threads Integer number of threads passed to the C++ routine.
#'   Defaults to parallel::detectCores() - 2.
#'
#' @return The object returned by concordance_cpp; 
#' consult concordance_cpp for the exact structure.
#'
#' @details The function reshapes post$surv.test and post$prob.test into 3-D
#'   arrays with dimensions (ndpost, K, ntest), constructs a shifted survival
#'   array S_prev (survival at the previous interval), enumerates all unique
#'   subject pairs (converted to 0-based indices), and calls the C++ function
#'   concordance_cpp to compute concordance measures.
#'
#' @seealso concordance_cpp
#' @importFrom stats quantile sd
#' @importFrom utils combn
#' @export
bart_concordance_fast <- function(post, n_threads = parallel::detectCores() - 1) {
  K <- post$K
  ndpost <- nrow(post$surv.test)
  ntest  <- ncol(post$surv.test) / K
  
  # reshape arrays for C++
  S_array <- array(post$surv.test, dim = c(ndpost, K, ntest))
  prob_array <- array(post$prob.test, dim = c(ndpost, K, ntest))
  q_array <- 1 - prob_array
  
  # shifted S_prev
  S_prev <- abind::abind(
    array(1, dim = c(ndpost, 1, ntest)),
    S_array[, -K, , drop = FALSE],
    along = 2
  )
  
  # All pairs (0-based indexing for C++)
  pairs <- t(combn(ntest, 2)) - 1L
  pairs_mat <- matrix(pairs, ncol = 2)
  
  # Pass to C++
  out <- concordance_cpp(
    q_array = q_array,
    S_prev  = S_prev,
    pairs   = pairs_mat,
    n_threads = n_threads
  )
  
  kappa_all_pairs <- out$kappa  # ndpost × npairs
  
  # Pairwise summaries
  pairwise <- data.frame(
    subj1 = pairs[,1] + 1L,
    subj2 = pairs[,2] + 1L,
    mean  = colMeans(kappa_all_pairs),
    sd    = apply(kappa_all_pairs, 2, sd),
    ci_lower = apply(kappa_all_pairs, 2, quantile, probs = 0.025),
    ci_upper = apply(kappa_all_pairs, 2, quantile, probs = 0.975)
  )
  return(pairwise)
}