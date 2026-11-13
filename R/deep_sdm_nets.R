## Networks of the two multi-species deep SDMs (M3 comparators), in R torch.
##
## Ported from the revision's python/m3_deep_sdm.py (REANALYSIS_LOG §CX, 2026-11-10) layer for layer, with the
## same parameter names, shapes and initialisation, so a state dict saved by the Python trainer loads into
## these modules unchanged (checked in the parity report, notes/2026-11-13_deep_sdm_r_port_report.md).
##
## * DeepSDM: SAGE's optimised DeepSDM ResNet (Gorishniy et al. 2021 block), re-implemented after
##   earens/sage-sdm-benchmark src/models/resnet.py (MIT).
## * MaskSDM: an FT-Transformer with periodic embeddings, after SAGE's src/models/fftransformer.py (MIT, itself
##   derived from rtdl and zbirobin/MaskSDM-MEE), plus a learned mask token for missing or hidden predictors.
##   The mask token and masking schedule are our own re-implementation of MaskSDM's idea (MaskSDM-MEE has no
##   licence; no code copied).
##
## Every module has embed(x, keep) -> [batch, width] and a linear `head` with one logit per species. Training
## and prediction gather the head at the needed (cell, species) pairs instead of evaluating every logit.

.deep_resblock <- function(d, dh, p1, p2) {
  torch::nn_module(
    "deep_resblock",
    initialize = function() {
      self$norm <- torch::nn_batch_norm1d(d)
      self$fc1 <- torch::nn_linear(d, dh)
      self$drop1 <- torch::nn_dropout(p1)
      self$fc2 <- torch::nn_linear(dh, d)
      self$drop2 <- torch::nn_dropout(p2)
    },
    forward = function(x) {
      x + self$drop2(self$fc2(self$drop1(torch::nnf_relu(self$fc1(self$norm(x))))))
    }
  )()
}

#' DeepSDM network (internal)
#' @param n_feat Number of predictors.
#' @param n_out Number of species (output logits).
#' @param width,n_blocks,mult,p1,p2 SAGE's optimised configuration: width 1024, 8 blocks, inner width
#'   x2, dropout 0.1 inside the block and 0 after it.
#' @noRd
.deepsdm_net <- function(n_feat, n_out, width = 1024L, n_blocks = 8L, mult = 2, p1 = 0.1, p2 = 0) {
  torch::nn_module(
    "deepsdm_net",
    initialize = function() {
      self$proj <- torch::nn_linear(n_feat, width)
      self$blocks <- do.call(torch::nn_sequential,
                             lapply(seq_len(n_blocks), \(i) .deep_resblock(width, as.integer(width * mult), p1, p2)))
      self$head_norm <- torch::nn_batch_norm1d(width)
      self$head <- torch::nn_linear(width, n_out)
    },
    embed = function(x, keep = NULL) {
      ## missing predictors (after standardising) count as the mean: NaN -> 0
      torch::nnf_relu(self$head_norm(self$blocks(self$proj(x$nan_to_num(nan = 0)))))
    },
    forward = function(x, keep = NULL) self$head(self$embed(x))
  )()
}

## Periodic embeddings: each predictor x_j becomes relu(W_j [cos(2 pi w_j x_j), sin(2 pi w_j x_j)] + b_j).
.deep_periodic <- function(n, k = 48L, sigma = 0.01, d = 192L) {
  torch::nn_module(
    "deep_periodic",
    initialize = function() {
      self$w <- torch::nn_parameter(torch::torch_empty(n, k))
      torch::nn_init_trunc_normal_(self$w, 0, sigma, a = -3 * sigma, b = 3 * sigma)
      self$lw <- torch::nn_parameter(torch::torch_empty(n, 2L * k, d))
      self$lb <- torch::nn_parameter(torch::torch_empty(n, d))
      r <- (2 * k)^-0.5
      torch::with_no_grad({
        self$lw$uniform_(-r, r)
        self$lb$uniform_(-r, r)
      })
    },
    forward = function(x) {                                     # x [B, n] -> [B, n, d]
      z <- 2 * pi * self$w * x$unsqueeze(-1)
      z <- torch::torch_cat(list(torch::torch_cos(z), torch::torch_sin(z)), dim = -1)   # [B, n, 2k]
      torch::nnf_relu(torch::torch_einsum("bnk,nkd->bnd", list(z, self$lw)) + self$lb)
    }
  )()
}

## Pre-norm transformer block. Attention is written out (softmax(QK'/sqrt(d_h)) V, dropout on the attention
## weights), which is what PyTorch's scaled_dot_product_attention computes; R torch has no fused kernel.
.deep_tblock <- function(d, h, p) {
  torch::nn_module(
    "deep_tblock",
    initialize = function() {
      self$h <- h
      self$p <- p
      self$n1 <- torch::nn_layer_norm(d)
      self$q <- torch::nn_linear(d, d)
      self$k <- torch::nn_linear(d, d)
      self$v <- torch::nn_linear(d, d)
      self$o <- torch::nn_linear(d, d)
      self$d1 <- torch::nn_dropout(p)
      self$n2 <- torch::nn_layer_norm(d)
      dh <- as.integer(d * 4 / 3)
      self$f1 <- torch::nn_linear(d, dh)
      self$f2 <- torch::nn_linear(dh, d)
      self$fd <- torch::nn_dropout(p)
      self$d2 <- torch::nn_dropout(p)
      torch::with_no_grad(for (m in list(self$q, self$k, self$v, self$o)) m$bias$zero_())
    },
    forward = function(x) {
      B <- x$size(1); N <- x$size(2); D <- x$size(3); dh <- D %/% self$h
      z <- self$n1(x)
      heads <- function(m) m(z)$view(c(B, N, self$h, dh))$transpose(2, 3)    # [B, h, N, dh]
      q <- heads(self$q); k <- heads(self$k); v <- heads(self$v)
      att <- torch::nnf_softmax(torch::torch_matmul(q, k$transpose(-2, -1)) / sqrt(dh), dim = -1)
      att <- torch::nnf_dropout(att, p = self$p, training = self$training)
      a <- torch::torch_matmul(att, v)$transpose(2, 3)$reshape(c(B, N, D))
      x <- x + self$d1(self$o(a))
      x + self$d2(self$f2(self$fd(torch::nnf_relu(self$f1(self$n2(x))))))
    }
  )()
}

#' MaskSDM network (internal)
#' @param n_feat Number of predictors (tokens).
#' @param n_out Number of species.
#' @param d,n_blocks,h,p MaskSDM's FT-Transformer: width 192, 7 blocks, 8 heads, dropout 0.1.
#' @noRd
.masksdm_net <- function(n_feat, n_out, d = 192L, n_blocks = 7L, h = 8L, p = 0.1) {
  torch::nn_module(
    "masksdm_net",
    initialize = function() {
      self$tok <- .deep_periodic(n_feat, d = d)
      self$mask_token <- torch::nn_parameter(torch::torch_empty(d))
      torch::with_no_grad(self$mask_token$uniform_(-d^-0.5, d^-0.5))
      self$blocks <- torch::nn_module_list(lapply(seq_len(n_blocks), \(i) .deep_tblock(d, h, p)))
      self$hn <- torch::nn_layer_norm(d)
      self$head <- torch::nn_linear(d, n_out)
    },
    embed = function(x, keep = NULL) {
      ## a predictor is used only if it is present (not NaN) and not hidden by `keep`; otherwise its token
      ## is replaced by the learned mask token
      avail <- torch::torch_logical_not(torch::torch_isnan(x))
      keep <- if (is.null(keep)) avail else torch::torch_logical_and(keep, avail)
      t <- self$tok(x$nan_to_num(nan = 0))
      t <- torch::torch_where(keep$unsqueeze(-1), t, self$mask_token$expand_as(t))
      for (i in seq_along(self$blocks)) t <- self$blocks[[i]](t)
      torch::nnf_relu(self$hn(t$mean(dim = 2)))
    },
    forward = function(x, keep = NULL) self$head(self$embed(x, keep))
  )()
}

#' Logits at given (row, species) pairs from an embedding: h[rows] . W[species] + b[species]
#' @param h Embedding tensor [n, width]; `rows` and `species` are 1-based long tensors.
#' @noRd
.deep_pair_logits <- function(net, h, rows, species) {
  (h[rows, ] * net$head$weight[species, ])$sum(dim = 2) + net$head$bias[species]
}

.deep_build_net <- function(model, n_feat, n_out, arch = list()) {
  switch(model,
    deepsdm = do.call(.deepsdm_net, c(list(n_feat = n_feat, n_out = n_out), arch)),
    masksdm = do.call(.masksdm_net, c(list(n_feat = n_feat, n_out = n_out), arch)),
    stop("model must be 'deepsdm' or 'masksdm', not ", model, call. = FALSE))
}
