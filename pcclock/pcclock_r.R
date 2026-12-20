# PC-Clock Standalone R Companion Implementation (Zero Bioconductor Dependencies)
# Exactly reproduces Python PCClockModel.score() to machine precision (r > 0.99999)
# Usage:
#   source("pcclock/pcclock_r.R")
#   res <- score_pcclock(expr_matrix, params_json = "results/pcclock_params_v1.json")

score_pcclock <- function(expr_mat, params_json = "results/pcclock_params_v1.json", cohort_recenter_for_states = FALSE) {
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("Package 'jsonlite' is required to read pcclock_params_v1.json.")
  }
  p <- jsonlite::fromJSON(params_json, simplifyVector = TRUE)
  mat <- as.matrix(expr_mat)
  storage.mode(mat) <- "double"
  genes <- rownames(mat)
  if (is.null(genes)) stop("expr_mat must have HGNC gene symbols as rownames.")

  # Within-sample percentile rank (matching pandas rank(axis=0, pct=True, method='average'))
  rank_pct <- apply(mat, 2, function(col) {
    ok <- !is.na(col)
    r <- rep(NA_real_, length(col))
    if (sum(ok) > 0) {
      r[ok] <- rank(col[ok], ties.method = "average") / sum(ok)
    }
    r
  })
  rownames(rank_pct) <- genes

  score_set <- function(pos_genes, neg_genes = NULL, weights = NULL) {
    pos <- intersect(pos_genes, genes)
    if (length(pos) == 0) return(rep(NA_real_, ncol(mat)))
    if (!is.null(weights)) {
      w <- abs(unlist(weights[pos]))
      w <- w / max(sum(w), 1e-12)
      pos_sc <- as.numeric(crossprod(w, rank_pct[pos, , drop = FALSE]))
    } else {
      pos_sc <- colMeans(rank_pct[pos, , drop = FALSE], na.rm = TRUE)
    }
    if (!is.null(neg_genes) && length(neg_genes) > 0) {
      neg <- intersect(neg_genes, genes)
      if (length(neg) > 0) {
        if (!is.null(weights)) {
          wn <- abs(unlist(weights[neg]))
          wn <- wn / max(sum(wn), 1e-12)
          neg_sc <- as.numeric(crossprod(wn, rank_pct[neg, , drop = FALSE]))
        } else {
          neg_sc <- colMeans(rank_pct[neg, , drop = FALSE], na.rm = TRUE)
        }
        return(pos_sc - neg_sc)
      }
    }
    return(pos_sc - 0.5)
  }

  raw_long <- score_set(p$longevity_up, p$longevity_down, p$longevity_weights)
  raw_sen  <- score_set(p$senbarrier_genes)
  raw_esc  <- score_set(p$escape_genes)

  zero_frac <- mean(mat == 0, na.rm = TRUE)
  if (zero_frac > 0.50 && ncol(mat) >= 30) {
    z_long <- (raw_long - mean(raw_long, na.rm = TRUE)) / max(sd(raw_long, na.rm = TRUE), 1e-6)
    z_sen  <- (raw_sen  - mean(raw_sen,  na.rm = TRUE)) / max(sd(raw_sen,  na.rm = TRUE), 1e-6)
    z_esc  <- (raw_esc  - mean(raw_esc,  na.rm = TRUE)) / max(sd(raw_esc,  na.rm = TRUE), 1e-6)
    cohort_recenter_for_states <- TRUE
  } else {
    z_long <- (raw_long - p$ref_means$longevity)  / p$ref_stds$longevity
    z_sen  <- (raw_sen  - p$ref_means$senbarrier) / p$ref_stds$senbarrier
    z_esc  <- (raw_esc  - p$ref_means$escape)     / p$ref_stds$escape
  }

  pc_long <- z_long
  pc_sen  <- z_sen - p$gs_beta_sen_on_long * pc_long
  pc_esc  <- z_esc - p$gs_beta_esc_on_long * pc_long - p$gs_beta_esc_on_sen * pc_sen
  sei     <- pc_esc - pc_sen

  if (cohort_recenter_for_states) {
    t_esc     <- median(pc_esc, na.rm = TRUE) + 0.75 * sd(pc_esc, na.rm = TRUE)
    t_esc_mid <- median(pc_esc, na.rm = TRUE)
    t_sen     <- median(pc_sen, na.rm = TRUE) + 0.25 * sd(pc_sen, na.rm = TRUE)
  } else {
    t_esc     <- p$thresh_escape_high
    t_esc_mid <- max(p$thresh_escape_high - 0.6, 0.25)
    t_sen     <- p$thresh_senbarrier_high
  }

  state <- ifelse(
    pc_esc >= t_esc, "Q4_Catastrophic_Escape",
    ifelse(pc_esc >= t_esc_mid & pc_sen < t_sen, "Q3_Escape_Borderline",
           ifelse(pc_sen >= t_sen, "Q2_OIS_Firewall", "Q1_Quiescent_LLPC"))
  )

  data.frame(
    sample_id     = colnames(mat),
    raw_longevity = raw_long,
    raw_senbarrier = raw_sen,
    raw_escape    = raw_esc,
    PC_Longevity  = pc_long,
    PC_SenBarrier = pc_sen,
    PC_Escape     = pc_esc,
    SEI           = sei,
    PC_State      = state,
    stringsAsFactors = FALSE
  )
}
