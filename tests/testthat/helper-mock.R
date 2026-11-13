## A stand-in for the TabPFN forward pass, so the R side can be tested without Python.
## Each member scores the test rows by a nearest-centroid logit learned from ITS OWN
## subsample; the members' logits are then combined as TabPFN does (average, divide by the
## softmax temperature 0.9, softmax, rescale by the training class shares). The real
## post-processing is checked against tabpfn itself in python/tests.
fake_calls <- new.env()

fake_tabpfn <- function(X_train, y_train, X_test, subsample_indices, cat_indices,
                        checkpoint, device, seed, cache = NULL, weights = NULL,
                        balanced = TRUE, n_estimators = NULL) {
  stopifnot(!identical(checkpoint, "auto"))
  if (!balanced) {   # one "member" on the whole table, no rebalancing
    subsample_indices <- list(seq_len(nrow(X_train)) - 1L)
  }
  fake_calls$last <- list(X_train = X_train, y_train = y_train, X_test = X_test,
                          subsample_indices = subsample_indices, cat_indices = cat_indices,
                          checkpoint = checkpoint, device = device, seed = seed, weights = weights,
                          balanced = balanced, n_estimators = n_estimators)
  s <- apply(X_train, 2, stats::sd, na.rm = TRUE)
  s[!is.finite(s) | s == 0] <- 1
  Z <- sweep(X_test, 2, s, "/")
  member <- vapply(subsample_indices, function(ii) {
    ii <- ii + 1L
    Xs <- sweep(X_train[ii, , drop = FALSE], 2, s, "/")
    ys <- y_train[ii]
    m1 <- colMeans(Xs[ys == 1, , drop = FALSE], na.rm = TRUE)
    m0 <- colMeans(Xs[ys == 0, , drop = FALSE], na.rm = TRUE)
    d1 <- rowSums(sweep(Z, 2, m1)^2, na.rm = TRUE)
    d0 <- rowSums(sweep(Z, 2, m0)^2, na.rm = TRUE)
    0.5 * (d0 - d1)
  }, numeric(nrow(X_test)))
  z <- rowMeans(matrix(member, nrow(X_test))) / 0.9
  p1 <- stats::plogis(z)
  share1 <- mean(y_train == 1)
  b1 <- p1 / share1
  b0 <- (1 - p1) / (1 - share1)
  b1 / (b1 + b0)
}
