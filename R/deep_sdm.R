#' Fit a multi-species deep SDM (DeepSDM or MaskSDM)
#'
#' The paper's two deep-learning comparators (M3), each one network trained jointly on every
#' species of every corpus, with one output logit per species. A port to R `torch` of the
#' revision's `python/m3_deep_sdm.py` (REANALYSIS_LOG §CX), with the same architecture, loss,
#' background handling, model selection, early stopping and seeds.
#'
#' **Models.**
#' * `"deepsdm"`: SAGE's optimised DeepSDM, a ResNet of width 1024 with 8 blocks (inner width
#'   x2, dropout 0.1 / 0), batch-norm pre-normalisation, no location input. AdamW (learning
#'   rate 1e-4, weight decay 1e-4), batch 512 cells. A missing predictor counts as its mean.
#' * `"masksdm"`: an FT-Transformer with periodic embeddings (48 frequencies, sigma 0.01),
#'   7 blocks, width 192, 8 heads, dropout 0.1, mean-pooled, plus a learned mask token that
#'   replaces any missing or deliberately hidden predictor. In training each batch draws
#'   p ~ U(0, 1) and keeps each predictor with probability p (MaskSDM's schedule). AdamW
#'   (1e-3, weight decay 0.01) with a 1,000-step linear warm-up, batch 256 cells.
#'
#' **Loss** (both): masked multi-label binary cross-entropy. A (species, cell) pair contributes
#' only if it is one of that species' training rows (its presences and its target-group
#' background, i.e. its accessible area; under block CV only its fold's training rows).
#' Presences are weighted n_neg / n_pos of their species, background 1; the batch loss is the
#' mean over the batch's labelled pairs. Batches are drawn uniformly over all labelled cells of
#' all corpora, so batch-norm statistics are not corpus-specific.
#'
#' **Standardisation:** one mean and (population) standard deviation per predictor over all
#' training cells, missing values ignored.
#'
#' **Model selection and early stopping:** after every epoch, the macro ROC-AUC over the test
#' pairs of the *non-validation* species with both classes (validation species never inform
#' training or selection). A learning-rate plateau schedule (halve after 5 epochs without
#' gain) runs on it, and training stops after `patience` epochs without a gain of more than
#' `min_delta` (SAGE's rule); the best epoch's weights are kept.
#'
#' **Collapse.** Three of six MaskSDM fits in the revision collapsed in their first epoch to an
#' input-independent embedding (selection ROC-AUC exactly 0.5). A fit is declared collapsed if
#' the embedding's largest standard deviation across a batch falls below 1e-5 (checked every
#' 500 steps of the first epoch) or the first epoch's selection ROC-AUC is below 0.55. It is
#' then restarted with the next attempt, which changes only the torch seed (`seed + 100000 *
#' attempt`); data, splits and recipe are unchanged, and the attempt is recorded.
#'
#' **Seeds and resuming.** Weights are initialised under `seed + 100000 * attempt`. The cell
#' order and MaskSDM's masking draws of epoch `e` come from R's generator seeded
#' `seed * 1000 + e` (the caller's random stream is left untouched), and torch's dropout stream
#' is reseeded at the start of every epoch, so a run resumed from `run_dir` continues
#' exactly as an uninterrupted one would. (The Python trainer kept one stream across epochs;
#' bit-identical draws across the two languages are not possible in any case.)
#'
#' Run it in a process without Python's PyTorch loaded: R `torch` and PyTorch cannot share one
#' process. On the full 15 corpora this is a GPU job (about 50 min per DeepSDM fit and 2 h per
#' MaskSDM fit on an RTX 4000 Ada in the revision).
#'
#' @param data A [deep_sdm_data()] object.
#' @param model `"deepsdm"` or `"masksdm"`.
#' @param seed Seed.
#' @param run_dir Directory for checkpoints, the history and the predictions. A fit with a
#'   finished run there (`done.rds`) is returned without training; an unfinished one is
#'   resumed. Default: a temporary directory.
#' @param device `"cpu"` or `"cuda"`.
#' @param max_epochs Maximum epochs.
#' @param patience,min_delta Early stopping: stop after `patience` epochs with no gain over
#'   `min_delta` in the selection ROC-AUC.
#' @param batch_size Cells per batch; default 512 (DeepSDM) or 256 (MaskSDM). The last partial
#'   batch of an epoch is dropped.
#' @param lr,weight_decay,warmup Optimiser settings; defaults as above.
#' @param arch Architecture overrides passed to the network constructor (for tests: e.g.
#'   `list(width = 32, n_blocks = 2)` or `list(d = 16, n_blocks = 1, h = 2)`).
#' @param max_steps_per_epoch Cap on steps per epoch (0 = none; smoke tests only).
#' @param max_attempts Collapse restarts allowed.
#' @param collapse_check Detect collapse (see above).
#' @param threads CPU threads for torch (`NULL` leaves torch's default).
#' @param verbose Print one line per epoch.
#' @return An object of class `deep_sdm_fit`: `preds` (probabilities for every row of
#'   `data$test_lab`, from the best epoch), `history` (one row per epoch), `best_epoch`,
#'   `best_sel_auroc`, `attempt`, `mu`, `sd`, `model`, `seed`, `arch`, `n_params`, `run_dir`.
#' @seealso [deep_sdm_data()], [score_deep_sdm()], [predict_deep_sdm()]
#' @export
#' @examples
#' \donttest{
#' if (requireNamespace("torch", quietly = TRUE) && torch::torch_is_installed()) {
#'   sim <- simulate_sdm_corpus(n_species = 4)
#'   d <- deep_sdm_data(list(toy = sim$species), validation = "toy/sp4")
#'   fit <- fit_deep_sdm(d, "deepsdm", max_epochs = 3, batch_size = 64,
#'                       arch = list(width = 32, n_blocks = 2))
#'   head(score_deep_sdm(d, fit))
#' }
#' }
fit_deep_sdm <- function(data, model = c("deepsdm", "masksdm"), seed = 32639L, run_dir = NULL,
                         device = "cpu", max_epochs = 250L, patience = 10L, min_delta = 0.01,
                         batch_size = NULL, lr = NULL, weight_decay = NULL, warmup = NULL, arch = list(),
                         max_steps_per_epoch = 0L, max_attempts = 5L, collapse_check = TRUE,
                         threads = NULL, verbose = TRUE) {
  if (!requireNamespace("torch", quietly = TRUE)) stop("fit_deep_sdm() needs the torch package.", call. = FALSE)
  if (!inherits(data, "deep_sdm_data")) stop("`data` must come from deep_sdm_data().", call. = FALSE)
  model <- match.arg(model)
  seed <- as.integer(seed)
  rec <- list(
    batch_size = batch_size %||% if (model == "deepsdm") 512L else 256L,
    lr = lr %||% if (model == "deepsdm") 1e-4 else 1e-3,
    weight_decay = weight_decay %||% if (model == "deepsdm") 1e-4 else 0.01,
    warmup = warmup %||% if (model == "deepsdm") 0L else 1000L)
  run_dir <- run_dir %||% tempfile(paste0(model, "_s", seed, "_"))
  dir.create(run_dir, recursive = TRUE, showWarnings = FALSE)
  done_f <- file.path(run_dir, "done.rds")
  if (file.exists(done_f)) {
    if (verbose) message("fit_deep_sdm: ", run_dir, " is finished; returning it")
    return(readRDS(done_f))
  }
  if (!is.null(threads)) torch::torch_set_num_threads(as.integer(threads))

  prep <- .deep_prepare(data, device)
  st0 <- .deep_read_state(run_dir)
  attempt <- st0$attempt %||% 0L
  repeat {
    res <- .deep_train(prep, data, model, seed, attempt, rec, arch, run_dir, device, max_epochs, patience,
                       min_delta, max_steps_per_epoch, collapse_check, verbose)
    if (!identical(res, "collapsed")) break
    unlink(file.path(run_dir, c("ckpt_last.pt", "ckpt_best.pt", "state.rds")))
    attempt <- attempt + 1L
    if (attempt > max_attempts) stop("fit_deep_sdm: collapsed in ", attempt, " attempts.", call. = FALSE)
    if (verbose) message(sprintf("fit_deep_sdm: collapsed; restarting with attempt %d (torch seed %d)",
                                 attempt, seed + 100000L * attempt))
  }
  fit <- structure(c(res, list(model = model, seed = seed, attempt = attempt, mu = prep$mu, sd = prep$sd,
                               arch = arch, recipe = rec, regime = data$regime, run_dir = run_dir)),
                   class = "deep_sdm_fit")
  .deep_save_rds(fit, done_f)
  fit
}

#' @export
print.deep_sdm_fit <- function(x, ...) {
  cat(sprintf("<deep_sdm_fit> %s, seed %d (attempt %d), regime %s: best epoch %d of %d, selection ROC-AUC %.4f\n",
              x$model, x$seed, x$attempt, x$regime, x$best_epoch, nrow(x$history), x$best_sel_auroc))
  cat(sprintf("  %s parameters; %d test pairs predicted; run dir %s\n",
              format(x$n_params, big.mark = ","), length(x$preds), x$run_dir))
  invisible(x)
}

## ------------------------------------------------------------------------------------------------ data prep
.deep_prepare <- function(data, device) {
  X <- data$x_train
  mu <- colMeans(X, na.rm = TRUE)
  sdv <- sqrt(colMeans(sweep(X, 2, mu)^2, na.rm = TRUE))      # population sd, as numpy's nanstd
  sdv[!is.finite(sdv) | sdv == 0] <- 1
  z <- function(M) sweep(sweep(M, 2, mu), 2, sdv, "/")
  L <- data$train_lab
  o <- order(L[, "cell"], method = "radix")                   # stable: labels grouped by cell
  L <- L[o, , drop = FALSE]
  counts <- tabulate(L[, "cell"], nbins = nrow(X))
  off <- c(0, cumsum(as.numeric(counts)))                     # 0-based start of cell c is off[c]
  sp <- data$species
  wpos <- ifelse(sp$n_pos > 0, sp$n_neg / pmax(sp$n_pos, 1), 1)
  T <- data$test_lab
  sel <- !sp$is_val[T[, "species"]]
  if (!any(sel)) stop("No test pairs of non-validation species: nothing to select epochs on.", call. = FALSE)
  long <- function(v) torch::torch_tensor(v, dtype = torch::torch_long(), device = device)
  list(
    mu = mu, sd = sdv,
    gX = torch::torch_tensor(z(X), dtype = torch::torch_float(), device = device),
    gXte = torch::torch_tensor(z(data$x_test), dtype = torch::torch_float(), device = device),
    g_off = long(off), g_sp = long(L[, "species"]),
    g_y = torch::torch_tensor(L[, "y"], dtype = torch::torch_float(), device = device),
    g_w = torch::torch_tensor(wpos, dtype = torch::torch_float(), device = device),
    cells = which(counts > 0L), n_sp = nrow(sp), n_feat = ncol(X),
    T_sel = T[sel, , drop = FALSE])
}

## ------------------------------------------------------------------------------------------------ training
.deep_train <- function(prep, data, model, seed, attempt, rec, arch, run_dir, device, max_epochs, patience,
                        min_delta, max_steps_per_epoch, collapse_check, verbose) {
  base_seed <- seed + 100000L * attempt
  torch::torch_manual_seed(base_seed)
  net <- .deep_build_net(model, prep$n_feat, prep$n_sp, arch)
  net$to(device = device)
  opt <- torch::optim_adamw(net$parameters, lr = rec$lr, weight_decay = rec$weight_decay)
  plateau <- list(best = -Inf, bad = 0L)
  ck_last <- file.path(run_dir, "ckpt_last.pt"); ck_best <- file.path(run_dir, "ckpt_best.pt")
  st <- list(epoch = -1L, best = -1, es_best = -1, best_ep = -1L, bad = 0L, step = 0L, hist = NULL,
             attempt = attempt, plateau = plateau)
  prev <- .deep_read_state(run_dir)
  if (!is.null(prev) && identical(prev$attempt, attempt) && file.exists(ck_last)) {
    ck <- torch::torch_load(ck_last, device = device)
    if (identical(as.integer(ck$epoch), as.integer(prev$epoch))) {
      net$load_state_dict(ck$net)
      opt$load_state_dict(ck$opt)
      st <- prev
      if (verbose) message(sprintf("fit_deep_sdm: resumed after epoch %d (best %.4f at epoch %d)",
                                   st$epoch, st$best, st$best_ep))
    } else {
      ## the checkpoint and the run state were written in different epochs (a stop between the two writes)
      message("fit_deep_sdm: checkpoint and run state disagree; starting this attempt afresh")
      unlink(c(ck_last, ck_best, file.path(run_dir, "state.rds")))
    }
  }
  n_params <- sum(vapply(net$parameters, \(p) p$numel(), numeric(1)))
  B <- as.integer(rec$batch_size)
  nb_full <- length(prep$cells) %/% B
  if (nb_full < 1L) stop(sprintf("Fewer labelled cells (%d) than one batch (%d).", length(prep$cells), B),
                         call. = FALSE)
  set_lr <- function(v) for (i in seq_along(opt$param_groups)) opt$param_groups[[i]]$lr <- v
  get_lr <- function() opt$param_groups[[1]]$lr
  long <- function(v) torch::torch_tensor(v, dtype = torch::torch_long(), device = device)

  ep <- st$epoch + 1L
  while (ep < max_epochs) {
    t0 <- Sys.time()
    net$train()
    nb <- if (max_steps_per_epoch > 0) min(nb_full, max_steps_per_epoch) else nb_full
    ## this epoch's cell order, masking rates and mask seeds, from R's generator under seed * 1000 + epoch
    draws <- .with_seed(seed * 1000L + ep, list(perm = sample.int(length(prep$cells)), pk = stats::runif(nb),
                                                mask_seed = sample.int(.Machine$integer.max, nb)),
                        default_kind = TRUE)
    torch::torch_manual_seed(base_seed * 1000L + 500L + ep)                 # dropout stream of this epoch
    order_cells <- long(prep$cells[draws$perm][seq_len(nb * B)])          # one transfer per epoch
    tot <- 0; npairs <- 0
    for (bi in seq_len(nb)) {
      bt <- .deep_batch(prep, order_cells[((bi - 1L) * B + 1L):(bi * B)], device)
      keep <- NULL
      if (model == "masksdm") {
        km <- .with_seed(draws$mask_seed[bi], stats::runif(B * prep$n_feat) < draws$pk[bi],
                         default_kind = TRUE)
        keep <- matrix(km, ncol = prep$n_feat)
      }
      chk <- collapse_check && ep == 0L && st$step > 0L && st$step %% 500L == 0L
      lv <- .deep_step(net, opt, bt, keep, rec, st$step, set_lr, check_collapse = chk)
      if (identical(lv, NA_real_)) {                 # collapse signal (a NaN loss is caught just below)
        if (verbose) message(sprintf("fit_deep_sdm: COLLAPSED at step %d (embedding constant across the batch)", st$step))
        return("collapsed")
      }
      st$step <- st$step + 1L
      if (!is.finite(lv)) stop(sprintf("fit_deep_sdm: non-finite loss at epoch %d step %d", ep, st$step), call. = FALSE)
      tot <- tot + lv; npairs <- npairs + bt$ntot
    }
    tsec <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    p <- .deep_predict_pairs(net, prep$gXte, prep$T_sel, device)
    sel <- .deep_macro_auc(prep$T_sel[, "species"], prep$T_sel[, "y"], p)
    m <- sel$auc
    if (collapse_check && ep == 0L && m < 0.55) {
      if (verbose) message(sprintf("fit_deep_sdm: COLLAPSED: epoch-0 selection ROC-AUC %.4f", m))
      return("collapsed")
    }
    st$plateau <- .deep_plateau_step(st$plateau, m, get_lr, set_lr)
    improved <- m > st$es_best + min_delta       # Lightning EarlyStopping: the reference moves only on a real gain
    if (improved) st$es_best <- m
    if (m > st$best) {
      st$best <- m; st$best_ep <- ep
      .deep_torch_save(net$state_dict(), ck_best)
    }
    st$bad <- if (improved) 0L else st$bad + 1L
    st$hist <- rbind(st$hist, data.frame(epoch = ep, train_loss = tot / max(nb, 1), sel_auroc = m, n_sel = sel$n,
                                         lr = get_lr(), steps = nb, pairs = npairs, train_secs = tsec,
                                         total_secs = as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    if (verbose) message(sprintf("epoch %d: loss %.4f  sel-AUROC %.4f (%d spp)  best %.4f@%d  bad %d  lr %.2e  %.0fs",
                                 ep, tot / max(nb, 1), m, sel$n, st$best, st$best_ep, st$bad, get_lr(), tsec))
    st$epoch <- ep
    .deep_torch_save(list(net = net$state_dict(), opt = opt$state_dict(), epoch = ep), ck_last)
    .deep_save_rds(st, file.path(run_dir, "state.rds"))
    .deep_write_csv(st$hist, file.path(run_dir, "history.csv"))
    if (st$bad >= patience) {
      if (verbose) message(sprintf("fit_deep_sdm: early stop at epoch %d (no gain > %g for %d epochs)", ep,
                                   min_delta, patience))
      break
    }
    ep <- ep + 1L
  }
  net$load_state_dict(torch::torch_load(ck_best, device = device))
  preds <- .deep_predict_pairs(net, prep$gXte, data$test_lab, device)
  list(preds = preds, history = st$hist, best_epoch = st$best_ep, best_sel_auroc = st$best,
       n_params = n_params)
}

## One batch of cells (1-based ids) -> its predictors and every labelled (row, species, y, weight) pair of those
## cells, gathered from the cell-sorted label arrays as the Python trainer does.
.deep_batch <- function(prep, c_r, device) {
  cc <- if (inherits(c_r, "torch_tensor")) c_r else torch::torch_tensor(c_r, dtype = torch::torch_long(), device = device)
  nc <- cc$size(1)
  s0 <- prep$g_off[cc]; cnt <- prep$g_off[cc + 1L] - s0
  ntot <- as.integer(cnt$sum()$item())
  rows <- torch::torch_repeat_interleave(torch::torch_arange(1, nc, dtype = torch::torch_long(), device = device), cnt)
  idx <- torch::torch_repeat_interleave(s0 - torch::torch_cumsum(cnt, dim = 1) + cnt, cnt) +
    torch::torch_arange(1, ntot, dtype = torch::torch_long(), device = device)   # 1-based label index
  spi <- prep$g_sp[idx]; y <- prep$g_y[idx]
  list(x = prep$gX[cc, ], rows = rows, spi = spi, y = y, ntot = ntot,
       w = torch::torch_where(y > 0, prep$g_w[spi], torch::torch_ones_like(y)))
}

## One optimiser step: warm-up learning rate, embedding, masked weighted BCE over the batch's labelled pairs,
## AdamW. `keep` is a logical matrix (cells x predictors) or NULL. Returns the loss, or NA when
## check_collapse is set and the embedding is constant across the batch (no step is taken then).
.deep_step <- function(net, opt, bt, keep, rec, step, set_lr, check_collapse = FALSE) {
  if (!is.null(keep)) keep <- torch::torch_tensor(keep, dtype = torch::torch_bool(), device = bt$x$device)
  if (rec$warmup > 0 && step < rec$warmup) set_lr(rec$lr * (step + 1) / rec$warmup)
  h <- net$embed(bt$x, keep)
  if (check_collapse && h$detach()$std(dim = 1)$max()$item() < 1e-5) return(NA_real_)
  lg <- .deep_pair_logits(net, h, bt$rows, bt$spi)
  loss <- (bt$w * torch::nnf_binary_cross_entropy_with_logits(lg, bt$y, reduction = "none"))$mean()
  opt$zero_grad(); loss$backward(); opt$step()
  loss$item()
}

## PyTorch's ReduceLROnPlateau(mode = "max", factor = 0.5, patience = 5), threshold 1e-4 relative, no
## cooldown, min_lr 0, eps 1e-8
.deep_plateau_step <- function(pl, m, get_lr, set_lr, factor = 0.5, patience = 5L, threshold = 1e-4) {
  if (m > pl$best * (1 + threshold)) { pl$best <- m; pl$bad <- 0L } else pl$bad <- pl$bad + 1L
  if (pl$bad > patience) {
    old <- get_lr(); new <- old * factor
    if (old - new > 1e-8) set_lr(new)
    pl$bad <- 0L
  }
  pl
}

## Probabilities for (species, site, y) pairs, site-chunked; the [pairs, width] gather is sub-chunked to bound
## memory (the revision's OOM guard).
.deep_predict_pairs <- function(net, gXte, T, device, site_chunk = 4096L, pair_chunk = 262144L) {
  out <- numeric(nrow(T))
  if (!nrow(T)) return(out)
  net$eval()
  on.exit(net$train())
  o <- order(T[, "site"], method = "radix")
  Ts <- T[o, , drop = FALSE]
  sites <- unique(Ts[, "site"])
  pos <- c(match(sites, Ts[, "site"]), nrow(Ts) + 1L)
  long <- function(v) torch::torch_tensor(v, dtype = torch::torch_long(), device = device)
  torch::with_no_grad({
    for (i in seq(1L, length(sites), by = site_chunk)) {
      j <- min(i + site_chunk - 1L, length(sites))
      s <- sites[i:j]
      h <- net$embed(gXte[long(s), ])
      a0 <- pos[i]; a1 <- pos[j + 1L] - 1L
      for (b0 in seq(a0, a1, by = pair_chunk)) {
        b1 <- min(b0 + pair_chunk - 1L, a1)
        rows <- long(match(Ts[b0:b1, "site"], s))
        lg <- .deep_pair_logits(net, h, rows, long(Ts[b0:b1, "species"]))
        out[o[b0:b1]] <- as.numeric(torch::torch_sigmoid(lg)$to(device = "cpu"))
      }
    }
  })
  out
}

## Macro ROC-AUC (ties averaged) over species with both classes
.deep_macro_auc <- function(sp, y, p) {
  r <- stats::ave(p, sp, FUN = rank)
  n <- tabulate(sp, nbins = max(sp)); npos <- tabulate(sp[y == 1], nbins = max(sp))
  rp <- tabulate(sp, nbins = max(sp)) * 0
  rs <- rowsum(r[y == 1], sp[y == 1]); rp[as.integer(rownames(rs))] <- rs[, 1]
  nneg <- n - npos
  ok <- npos > 0 & nneg > 0
  auc <- (rp[ok] - npos[ok] * (npos[ok] + 1) / 2) / (npos[ok] * nneg[ok])
  list(auc = if (any(ok)) mean(auc) else NA_real_, n = sum(ok), by_species = stats::setNames(auc, which(ok)))
}

## ------------------------------------------------------------------------------------------------ io
.deep_save_rds <- function(obj, path) {
  tmp <- paste0(path, ".tmp")
  saveRDS(obj, tmp)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp, call. = FALSE)
  if (!file.rename(tmp, path)) stop("rename failed: ", tmp, call. = FALSE)
  invisible(path)
}

.deep_torch_save <- function(obj, path) {
  tmp <- paste0(path, ".tmp")
  torch::torch_save(obj, tmp)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp, call. = FALSE)
  if (file.exists(path)) unlink(path)
  if (!file.rename(tmp, path)) stop("rename failed: ", tmp, call. = FALSE)
  invisible(path)
}

.deep_write_csv <- function(x, path) {
  tmp <- paste0(path, ".tmp")
  utils::write.csv(x, tmp, row.names = FALSE)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp, call. = FALSE)
  file.rename(tmp, path)
}

.deep_read_state <- function(run_dir) {
  f <- file.path(run_dir, "state.rds")
  if (file.exists(f)) readRDS(f) else NULL
}

#' Predict a fitted deep SDM at test pairs
#'
#' Rebuilds the network from the best checkpoint in the fit's run directory and predicts every
#' (species, site) pair of `data$test_lab`, standardising with the fit's training means and
#' standard deviations. `data` must have the same species, in the same order, as the data the
#' model was fitted on (only its test sites and pairs may differ).
#'
#' @param fit A [fit_deep_sdm()] result.
#' @param data A [deep_sdm_data()] object.
#' @param device `"cpu"` or `"cuda"`.
#' @param state_dict Optional state dict (a named list of tensors) to use instead of the run
#'   directory's best checkpoint.
#' @return Probabilities, one per row of `data$test_lab`.
#' @export
predict_deep_sdm <- function(fit, data, device = "cpu", state_dict = NULL) {
  net <- .deep_build_net(fit$model, length(fit$mu), nrow(data$species), fit$arch)
  sdict <- state_dict %||% torch::torch_load(file.path(fit$run_dir, "ckpt_best.pt"))
  net$load_state_dict(sdict)
  net$to(device = device)
  z <- sweep(sweep(data$x_test, 2, fit$mu), 2, fit$sd, "/")
  gXte <- torch::torch_tensor(z, dtype = torch::torch_float(), device = device)
  .deep_predict_pairs(net, gXte, data$test_lab, device)
}

#' Score a deep SDM's predictions species by species
#'
#' [score_sdm()] on each species' test pairs (survey sites, or its block-CV fold's sites).
#'
#' @param data A [deep_sdm_data()] object.
#' @param fit A [fit_deep_sdm()] result, or a vector of probabilities aligned with
#'   `data$test_lab`.
#' @param model Model label for the output; default the fit's model.
#' @return A data frame: `corpus`, `species`, `regime`, `model`, `metric`, `value`, `n_sites`,
#'   `is_val`; one row per species with test pairs and statistic.
#' @export
score_deep_sdm <- function(data, fit, model = NULL) {
  p <- if (inherits(fit, "deep_sdm_fit")) fit$preds else as.numeric(fit)
  model <- model %||% if (inherits(fit, "deep_sdm_fit")) fit$model else "deep"
  T <- data$test_lab
  if (length(p) != nrow(T)) stop("Predictions do not match data$test_lab.", call. = FALSE)
  regime <- if (identical(data$regime, "block")) "block" else "survey"
  by_sp <- split(seq_len(nrow(T)), T[, "species"])
  out <- lapply(names(by_sp), function(k) {
    i <- by_sp[[k]]; s <- data$species[as.integer(k), ]
    sc <- score_sdm(T[i, "y"], p[i])
    data.frame(corpus = s$corpus, species = s$species, regime = regime, model = model,
               metric = sc$.metric, value = sc$.estimate, n_sites = length(i), is_val = s$is_val)
  })
  do.call(rbind, out)
}
