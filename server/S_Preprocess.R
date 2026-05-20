# S_Preprocess.R
# Server module for the "Preprocessing" tab.
#
# Responsibilities:
#   - Automatically compute Spatial Noise Scores (SNS) whenever a new project
#     is loaded (rv$peak_data changes); no manual button press required.
#   - Cache computed scores to disk (mzPAS_scores.RDS) and reload them on
#     subsequent visits to the same project.
#   - Manage the optional SNS threshold filter (apply / invalidate / badge).
#   - Write the filtered CSV and diagnostic plots to a subfolder of the project
#     directory when the user clicks "Run Filter & Save".
#
# Reactive values consumed (set by S_Upload.R):
#   rv$peak_data    — data.frame with columns X, Y, [ions...]
#   rv$project_dir  — absolute path to the active project directory
#   rv$project_name — stem name of the active project
#   rv$col_names    — ion column names (set here after score computation)

# ── utility functions ─────────────────────────────────────────────────────────

compute_mz_pas_scores <- function(counts_, xy, k = 8) {
  if (!requireNamespace("FNN", quietly = TRUE)) {
    stop("Package 'FNN' is required for SNS score.")
  }

  compute_PAS <- function(clusterlabel, location, k = 8) {
    nn <- FNN::get.knn(location, k = k)
    nn_indices <- nn$nn.index
    n <- length(clusterlabel)
    results <- sapply(seq_len(n), function(i) {
      sum(clusterlabel[nn_indices[i, ]] != clusterlabel[i]) > k / 2
    })
    mean(results)
  }

  PAS <- apply(counts_, 2, function(x) {
    medianX <- median(x, na.rm = TRUE)
    HL <- ifelse(x > medianX, "High", "Low")
    compute_PAS(HL, xy, k = k)
  })

  PAS
}

score_to_rank <- function(scores, cutoff, keep_lower = TRUE) {
  s <- scores[is.finite(scores)]
  if (!length(s) || !is.finite(cutoff)) return(NA_real_)
  if (keep_lower) mean(s <= cutoff) * 100 else mean(s >= cutoff) * 100
}

rank_to_score <- function(scores, rank_pct, keep_lower = TRUE) {
  s <- sort(scores[is.finite(scores)])
  if (!length(s) || !is.finite(rank_pct)) return(NA_real_)
  rank_pct <- max(0, min(100, rank_pct))
  p <- rank_pct / 100
  if (keep_lower) as.numeric(quantile(s, probs = p, type = 1, names = FALSE))
  else            as.numeric(quantile(s, probs = 1 - p, type = 1, names = FALSE))
}

closest_mz_names <- function(scores_named, cutoff, n = 10) {
  s <- scores_named[is.finite(scores_named)]
  if (!length(s) || !is.finite(cutoff)) return(character(0))
  idx <- order(abs(s - cutoff))[seq_len(min(n, length(s)))]
  names(s)[idx]
}

make_ion_long <- function(peak_data, mz_names) {
  if (!length(mz_names)) return(NULL)
  use_cols <- c("X", "Y", mz_names)
  use_cols <- use_cols[use_cols %in% colnames(peak_data)]
  if (length(use_cols) < 3) return(NULL)
  d        <- peak_data[, use_cols, drop = FALSE]
  real_mz  <- setdiff(colnames(d), c("X", "Y"))
  long <- reshape(d, varying = real_mz, v.names = "intensity", timevar = "mz",
                  times = real_mz, idvar = c("X", "Y"), direction = "long")
  rownames(long) <- NULL
  long$mz             <- factor(long$mz, levels = real_mz)
  long$intensity_log10 <- log10(pmax(long$intensity, 1e-12))
  long
}

ion_plot_gg <- function(peak_data, mz_names, title_txt) {
  long <- make_ion_long(peak_data, mz_names)
  if (is.null(long) || nrow(long) == 0) {
    return(ggplot() +
             annotate("text", x = 0.5, y = 0.5, label = "No ions to display") +
             xlim(0,1) + ylim(0,1) + theme_void() + ggtitle(title_txt))
  }
  plot_list <- long %>%
    group_split(mz) %>%
    purrr::map(function(df) {
      mz_label   <- unique(df$mz)
      mz_num     <- suppressWarnings(as.numeric(as.character(mz_label)))
      mz_fmt     <- ifelse(is.finite(mz_num), sprintf("%.3f", mz_num), as.character(mz_label))
      ggplot(df, aes(X, Y)) +
        geom_point(aes(color = intensity_log10), size = 0.5) +
        scale_color_distiller(palette = "Spectral", name = "log10(Int)") +
        coord_equal() + theme_void() +
        theme(legend.position = "none",
              plot.title = element_text(hjust = 0.5, size = 10)) +
        ggtitle(mz_fmt)
    })
  patchwork::wrap_plots(plot_list, ncol = 5)
}

save_plot_safe <- function(plot_obj, filename, width, height, dpi = 220) {
  try(ggplot2::ggsave(filename = filename, plot = plot_obj,
                      width = width, height = height, dpi = dpi), silent = TRUE)
}

# ── enable / disable controls based on score readiness ───────────────────────
# Use enable()/disable() rather than toggleState() because toggleState() silently
# fails when the DOM element does not yet exist (e.g. the tab has never been
# visited). enable()/disable() queue the JS call and apply it once the element
# appears, making them safe to call before the tab is first rendered.
observe({
  ids <- c("pp_pas_enable", "pp_pas_mode", "pp_pas_value", "pp_pas_apply_btn")
  if (isTRUE(rv$score_ready)) {
    for (id in ids) shinyjs::enable(id)
  } else {
    for (id in ids) shinyjs::disable(id)
  }
})

# ── Update numeric input label/step based on mode ────────────────────────────
observeEvent(input$pp_pas_mode, {
  if (input$pp_pas_mode == "score") {
    updateNumericInput(session, "pp_pas_value",
                       label = "Threshold value (SNS score)",
                       value = if (isTRUE(rv$score_ready))
                                 signif(rv$applied_pas_score %||% 0.6, 4)
                               else 0.6,
                       min = 0, max = 1, step = 0.01)
  } else {
    updateNumericInput(session, "pp_pas_value",
                       label = "Threshold value (Top N%)",
                       value = if (isTRUE(rv$score_ready))
                                 round(rv$applied_pas_rank %||% 60, 1)
                               else 60,
                       min = 0, max = 100, step = 0.1)
  }
}, ignoreInit = TRUE)

# ── Auto-compute SNS scores when a new project is loaded ─────────────────────
# Triggered automatically whenever rv$peak_data changes (i.e. after Data Upload
# or after loading the example dataset). Cached scores are reused if present.
# ignoreInit = FALSE so that if peak_data is already set when this observer is
# registered (because S_Upload.R is sourced first), the computation still runs.
observeEvent(rv$peak_data, {
  req(rv$peak_data, rv$project_dir)

  df <- rv$peak_data
  if (!all(c("X", "Y") %in% colnames(df))) {
    output$pp_score_msg <- renderText("Error: input data must contain columns X and Y.")
    return()
  }

  # Reset score state for the new dataset
  rv$score_ready <- FALSE
  rv$mz_pas      <- NULL

  xy      <- df[, c("X", "Y"), drop = FALSE]
  counts_ <- df[, -(1:2), drop = FALSE]
  pas_file <- file.path(rv$project_dir, "mzPAS_scores.RDS")

  withProgress(message = "Computing SNS scores...", value = 0, {
    incProgress(0.2, "Preparing...")

    if (!file.exists(pas_file)) {
      incProgress(0.5, "Computing Spatial Noise Scores...")
      mz_pas <- compute_mz_pas_scores(counts_, xy, k = 8)
      saveRDS(mz_pas, pas_file)
    } else {
      incProgress(0.5, "Loading cached Spatial Noise Scores...")
      mz_pas <- readRDS(pas_file)
    }

    mz_pas <- as.numeric(mz_pas)
    names(mz_pas) <- colnames(counts_)
    mz_pas[is.na(mz_pas)] <- 1

    incProgress(0.3, "Updating UI...")

    # Sync the threshold input to the current mode.
    # Default UI state is Top N% = 20; only override if the user has not yet
    # interacted (i.e. rv$pas_applied is still FALSE).
    if (!isTRUE(rv$pas_applied)) {
      if (input$pp_pas_mode == "score") {
        updateNumericInput(session, "pp_pas_value", value = 0.6)
      } else {
        updateNumericInput(session, "pp_pas_value", value = 20)
      }
    }

    rv$mz_pas      <- mz_pas
    rv$col_names   <- colnames(counts_)
    rv$score_ready <- TRUE
  })

  output$pp_score_msg <- renderText(
    paste0("Scores ready.\n",
           "Ions: ",           length(rv$mz_pas), "\n",
           "SNS score range: [", signif(min(rv$mz_pas), 3), ", ",
                                  signif(max(rv$mz_pas), 3), "]")
  )
}, ignoreNULL = TRUE, ignoreInit = FALSE)

# ── SNS range info box ────────────────────────────────────────────────────────
output$pp_sns_range_ui <- renderUI({
  if (!isTRUE(rv$score_ready)) return(NULL)
  tagList(
    tags$b("SNS range:"),
    tags$br(),
    tags$span(sprintf("[%.4g, %.4g]", min(rv$mz_pas), max(rv$mz_pas))),
    tags$br(), tags$br(),
    tags$b("Total ions:"), tags$span(length(rv$mz_pas))
  )
})

# ── Apply SNS threshold and immediately save the filtered CSV ─────────────────
# Combining apply + save into a single action removes the need for a separate
# "Run Filter & Save" step. The filtered CSV is written to a subfolder of the
# project directory named after the filter settings.
observeEvent(input$pp_pas_apply_btn, {
  req(rv$score_ready, rv$mz_pas, rv$peak_data,
      rv$project_dir, rv$col_names, rv$project_name)

  # Resolve score / rank from the current mode
  if (input$pp_pas_mode == "score") {
    s <- input$pp_pas_value
    r <- score_to_rank(rv$mz_pas, s, TRUE)
  } else {
    r <- input$pp_pas_value
    s <- rank_to_score(rv$mz_pas, r, TRUE)
  }
  rv$applied_pas_score <- s
  rv$applied_pas_rank  <- r
  rv$pas_applied       <- TRUE

  # Filter disabled — revert clustering input to raw/ and return early
  if (!isTRUE(input$pp_pas_enable)) {
    raw_dir  <- file.path(rv$project_dir, "raw")
    raw_csv  <- file.path(raw_dir, paste0(rv$project_name, ".csv"))
    if (dir.exists(raw_dir) && file.exists(raw_csv)) {
      rv$cl_input_file <- raw_csv
      rv$cl_input_dir  <- raw_dir
    }
    output$pp_score_msg <- renderText(paste0(
      "Filter disabled — using raw data.\n",
      "Ions: ", length(rv$mz_pas), "\n",
      "SNS score range: [", signif(min(rv$mz_pas), 3), ", ",
                             signif(max(rv$mz_pas), 3), "]"
    ))
    return()
  }

  keep_pas   <- rv$mz_pas <= s
  kept_mz    <- rv$col_names[keep_pas]
  removed_mz <- rv$col_names[!keep_pas]

  filtered_df <- rv$peak_data[, c("X", "Y", kept_mz), drop = FALSE]

  out_dir <- file.path(rv$project_dir,
                       paste0("filter_sns_top", round(r)))
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

  out_csv <- file.path(out_dir, paste0(rv$project_name, ".csv"))
  write.csv(filtered_df, out_csv, row.names = FALSE, quote = FALSE)

  # Redirect Clustering Run input to this filtered directory so the next
  # clustering step automatically uses the filtered data.
  rv$cl_input_file <- out_csv
  rv$cl_input_dir  <- out_dir
  # rv$cl_dataname stays the same (project name is unchanged)

  # Save diagnostic plots alongside the filtered CSV
  save_plot_safe(pas_dist_plot_r(), file.path(out_dir, "sns_distribution.png"),    8, 5)
  save_plot_safe(pas_ion_plot_r(),  file.path(out_dir, "sns_ions_threshold.png"), 12, 8)

  # Persist a filter record for reproducibility
  rec <- list(
    time              = as.character(Sys.time()),
    source_file       = rv$data_file,
    output_file       = out_csv,
    output_dir        = out_dir,
    sns_score_applied = s,
    sns_rank_applied  = r,
    ions_total        = length(rv$col_names),
    ions_kept         = length(kept_mz),
    ions_removed      = length(removed_mz),
    removed_ions      = removed_mz
  )
  saveRDS(rec, file.path(out_dir, "filter_record.RDS"))
  writeLines(capture.output(str(rec)), file.path(out_dir, "filter_record.txt"))

  output$pp_score_msg <- renderText(paste0(
    "Filter applied and saved.\n",
    "Ions kept:    ", length(kept_mz), " / ", length(rv$col_names), "\n",
    "Ions removed: ", length(removed_mz), "\n",
    "Output:       ", out_dir
  ))
})

# ── Invalidate applied flag when input changes ────────────────────────────────
observeEvent(input$pp_pas_value, {
  req(rv$score_ready)
  if (isTRUE(rv$pas_applied)) {
    ref <- if (input$pp_pas_mode == "score") rv$applied_pas_score else rv$applied_pas_rank
    if (!isTRUE(all.equal(input$pp_pas_value, ref)))
      rv$pas_applied <- FALSE
  }
}, ignoreInit = TRUE)

observeEvent(input$pp_pas_mode, {
  req(rv$score_ready)
  rv$pas_applied <- FALSE
}, ignoreInit = TRUE)

# ── Applied badge ─────────────────────────────────────────────────────────────
output$pp_pas_applied_badge <- renderUI({
  if (!isTRUE(rv$score_ready)) return(NULL)
  if (!isTRUE(input$pp_pas_enable))
    return(tags$span(class = "label label-default", "Filter disabled"))
  if (isTRUE(rv$pas_applied))
    tags$span(class = "label label-success",
              icon("check"), sprintf(" Applied: SNS \u2264 %.4g (top %.1f%%)",
                                    rv$applied_pas_score, rv$applied_pas_rank))
  else
    tags$span(class = "label label-warning", icon("clock-o"), " Not yet applied")
})

# ── Distribution plot ─────────────────────────────────────────────────────────
pas_dist_plot_r <- reactive({
  req(rv$mz_pas)
  df <- data.frame(
    score = rv$mz_pas,
    rank  = rank(rv$mz_pas, ties.method = "average") / length(rv$mz_pas) * 100
  )
  p <- ggplot(df, aes(rank, score)) +
    geom_point(size = 0.8, alpha = 0.6) +
    theme_bw(base_size = 12) +
    labs(x = "Top %", y = "SNS (Spatial Noise Score)",
         title = "SNS Score Distribution")
  if (isTRUE(input$pp_pas_enable) && isTRUE(rv$pas_applied))
    p <- p +
      geom_vline(xintercept = rv$applied_pas_rank,  color = "red", linetype = 2) +
      geom_hline(yintercept = rv$applied_pas_score, color = "red", linetype = 2)
  p
})

# ── Ion map near threshold ────────────────────────────────────────────────────
pas_ion_plot_r <- reactive({
  req(rv$peak_data, rv$mz_pas, rv$col_names)
  pas_named <- setNames(rv$mz_pas, rv$col_names)
  cutoff <- if (isTRUE(rv$pas_applied)) rv$applied_pas_score else {
    if (input$pp_pas_mode == "score") input$pp_pas_value
    else rank_to_score(rv$mz_pas, input$pp_pas_value, TRUE)
  }
  ion_plot_gg(rv$peak_data, closest_mz_names(pas_named, cutoff, 10),
              "Ions near SNS Threshold")
})

output$pp_pas_dist_plot <- renderPlot(pas_dist_plot_r())
output$pp_pas_ion_plot  <- renderPlot(pas_ion_plot_r())
