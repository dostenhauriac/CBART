#' Compute pairwise concordance for posterior from surv.bart only for comparable pairs
#'
#' Reshape posterior survival and event-probability arrays and compute
#' pairwise concordance by delegating the heavy work to the compiled
#' concordance_comp C++ routine.
#'
#' @param post A surv.bart object containing :
#'   \itemize{
#'     \item K: integer, number of time intervals
#'     \item surv.test: numeric matrix of posterior survival probabilities with
#'       dimensions ndpost x (K * ntest)
#'     \item prob.test: numeric matrix of posterior event probabilities with
#'       dimensions ndpost x (K * ntest)
#'   }
#' @param times Numeric vector of length ntest giving the censoring/event time 
#'   points for each subject on the test set.
#' @param events Integer vector of length ntest indicating observed
#'   event status (1 = event, 0 = censored) for each test subject.
#' @param comparable_only Logical scalar; if TRUE only comparable subject pairs
#'   are used when computing concordance (default TRUE).
#' @param n_threads Integer number of threads passed to the C++ routine.
#'   Defaults to parallel::detectCores() - 2.
#'
#' @return The object returned by concordance_comp. This function forwards the
#'   compiled routine's result (commonly a list containing concordance summaries
#'   and/or per-pair metrics); consult concordance_comp for the exact structure.
#'
#' @details The function reshapes post$surv.test and post$prob.test into 3-D
#'   arrays with dimensions (ndpost, K, ntest), constructs a shifted survival
#'   array S_prev (survival at the previous interval), enumerates all unique
#'   subject pairs (converted to 0-based indices), and calls the C++ function
#'   concordance_comp to compute concordance measures.
#'
#' @seealso concordance_comp
#' @importFrom stats quantile sd
#' @importFrom utils combn
#' @export
bart_concordance_comp <- function(post,
times,
events,
comparable_only = TRUE,
n_threads = parallel::detectCores() - 2) {

# post$K, post$surv.test, post$prob.test

K       <- post$K
ndpost  <- nrow(post$surv.test)
ntest   <- ncol(post$surv.test) / K

library(abind)


# Reshape arrays for C++
S_array <- array(post$surv.test, dim = c(ndpost, K, ntest))
prob_array <- array(post$prob.test, dim = c(ndpost, K, ntest))
q_array <- 1 - prob_array

# shifted S_prev
S_prev <- abind::abind(
  array(1, dim = c(ndpost, 1, ntest)),
  S_array[, -K, , drop = FALSE],
  along = 2
)


# all unique subject pairs (0-based for C++)

pairs <- t(combn(ntest, 2))
pairs_cpp <- matrix(pairs - 1, ncol = 2)

# call C++ function

out <- concordance_comp(
q_array = q_array,
S_prev  = S_prev,
pairs   = pairs_cpp,
times   = times,
events  = as.integer(events),
comparable_only = comparable_only,
n_threads = n_threads
)

return(out)
}