# Export Epigenetic_Clocks_Ref RDA files to clean CSVs in AG_data_pool (non-synced)
omics_root <- Sys.getenv("OMICS_DATA_ROOT", unset = "C:/omics_data_repos")
pool_dir <- file.path(Sys.getenv("AG_DATA_POOL", unset = "C:/AG_data_pool"), "2026-45_mm_molecular_clock", "epigenetic_clocks_ref")
dir.create(pool_dir, recursive = TRUE, showWarnings = FALSE)
ref_dir <- file.path(omics_root, "Epigenetic_Clocks_Ref", "非测序数据")

for (fn in c("EpiCMITcpgs.rda", "dataETOC2.Rd", "dataETOC3.rda", "Replitali.rda")) {
  fp <- file.path(ref_dir, fn)
  if (!file.exists(fp)) {
    cat("MISSING:", fp, "\n")
    next
  }
  env <- new.env()
  objs <- load(fp, envir = env)
  cat("===", fn, "-> objects:", paste(objs, collapse = ", "), "===\n")
  for (nm in objs) {
    obj <- get(nm, envir = env)
    cat("  ", nm, "class:", paste(class(obj), collapse = "/"), "dim/len:",
        if (!is.null(dim(obj))) paste(dim(obj), collapse = "x") else length(obj), "\n")
    if (is.data.frame(obj) || is.matrix(obj)) {
      df <- as.data.frame(obj)
      if (!is.null(rownames(obj))) df <- cbind(probe = rownames(obj), df)
      out_csv <- file.path(pool_dir, paste0(tools::file_path_sans_ext(fn), "_", nm, ".csv"))
      write.csv(df, out_csv, row.names = FALSE)
      cat("    saved:", out_csv, "\n")
    } else if (is.list(obj)) {
      cat("    list names:", paste(names(obj), collapse = ", "), "\n")
      for (sub in names(obj)) {
        el <- obj[[sub]]
        cat("      $", sub, "class:", paste(class(el), collapse = "/"),
            "len/dim:", if (!is.null(dim(el))) paste(dim(el), collapse = "x") else length(el), "\n")
        if (is.data.frame(el) || is.matrix(el)) {
          df <- as.data.frame(el)
          if (!is.null(rownames(el))) df <- cbind(probe = rownames(el), df)
          out_csv <- file.path(pool_dir, paste0(tools::file_path_sans_ext(fn), "_", nm, "_", sub, ".csv"))
          write.csv(df, out_csv, row.names = FALSE)
        } else if (is.atomic(el)) {
          df <- data.frame(name = if (!is.null(names(el))) names(el) else seq_along(el), value = el)
          out_csv <- file.path(pool_dir, paste0(tools::file_path_sans_ext(fn), "_", nm, "_", sub, ".csv"))
          write.csv(df, out_csv, row.names = FALSE)
        }
      }
    } else if (is.atomic(obj)) {
      df <- data.frame(name = if (!is.null(names(obj))) names(obj) else seq_along(obj), value = obj)
      out_csv <- file.path(pool_dir, paste0(tools::file_path_sans_ext(fn), "_", nm, ".csv"))
      write.csv(df, out_csv, row.names = FALSE)
    }
  }
}
