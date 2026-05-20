# S_Evaluation.R
# Handles run detection, metric computation, and all result visualizations.
#
# Visualization types:
#   1. Per-metric bar charts   — ranked by metric direction, selected run in red
#   2. PAS vs median_ETA² scatter — Top-75% threshold lines, candidate quadrant
#   3. Spatial clustering map  — redrawn from labels.csv in R (ggplot2)
#   4. Run similarity heatmap  — pairwise NMI matrix from all labels.csv
#
# Downloads:
#   - All runs metrics CSV (wide format)
#   - Full PDF report: all spatial maps + bar charts + scatter + NMI heatmap

# ── metric direction lookup ───────────────────────────────────────────────────
metric_direction <- c(
  ARI          = "higher_better",
  NMI          = "higher_better",
  ASW          = "higher_better",
  CHAOS        = "lower_better",
  PAS          = "lower_better",
  median_ETA2  = "higher_better",
  memory       = "lower_better",
  time         = "lower_better"
)

# ── helpers ───────────────────────────────────────────────────────────────────

ev_input_dir <- reactive({
  d <- rv$cl_input_dir %||% ""
  if (!nzchar(d) || !dir.exists(d)) return(NULL)
  normalizePath(d, mustWork = TRUE)
})

ev_runs_dir <- reactive({
  d <- ev_input_dir()
  if (is.null(d)) return(NULL)
  file.path(d, "Clustering_Results")
})

ev_log <- function(msg) {
  rv$eval_logs <- c(rv$eval_logs,
                    paste0("[", format(Sys.time(), "%H:%M:%S"), "] ", msg))
  output$ev_msg <- renderText(paste(rv$eval_logs, collapse = "\n"))
}

build_all_metrics <- function(run_names, in_dir) {
  rows <- list()
  for (rn in run_names) {
    f  <- file.path(in_dir, rn, "metrics.csv")
    if (!file.exists(f)) next
    df <- tryCatch(read.csv(f, stringsAsFactors = FALSE, check.names = FALSE),
                   error = function(e) NULL)
    if (is.null(df) || nrow(df) == 0) next

    if (all(c("metric", "value") %in% colnames(df))) {
      one <- df[, c("metric", "value"), drop = FALSE]
    } else if (nrow(df) == 1) {
      one <- data.frame(metric = colnames(df),
                        value  = as.numeric(df[1, ]),
                        stringsAsFactors = FALSE)
    } else next

    one$metric <- trimws(as.character(one$metric))
    one$value  <- suppressWarnings(as.numeric(one$value))
    one        <- one[is.finite(one$value) & nzchar(one$metric), , drop = FALSE]
    if (!nrow(one)) next
    one$run_name <- rn
    rows[[length(rows) + 1]] <- one
  }
  if (!length(rows)) return(list(long = NULL, wide = NULL))

  long_df <- dplyr::bind_rows(rows) %>%
    dplyr::group_by(run_name, metric) %>%
    dplyr::slice_tail(n = 1) %>%
    dplyr::ungroup()

  wide_df <- long_df %>%
    tidyr::pivot_wider(names_from = metric, values_from = value)

  list(long = long_df, wide = wide_df)
}

ev_run_py <- function(py, script, args = character(0), wd = NULL) {
  old_wd <- getwd()
  if (!is.null(wd) && dir.exists(wd)) {
    setwd(wd)
    on.exit(setwd(old_wd), add = TRUE)
  }
  out <- tryCatch(
    system2(py, args = c(script, args),
            stdout = TRUE, stderr = TRUE, wait = TRUE),
    error = function(e)
      structure(character(0), status = 999L, error_msg = conditionMessage(e))
  )
  status  <- attr(out, "status")  %||% 0L
  err_msg <- attr(out, "error_msg")
  if (!is.null(err_msg))
    return(list(ok = FALSE, code = status, msg = err_msg))
  list(ok  = (status == 0L),
       code = status,
       msg  = paste(out, collapse = "\n"))
}

ev_compute_metrics <- function(run_name, in_dir) {
  py      <- cl_python()
  cfg_dir <- cl_script_dir()
  rundir  <- file.path(in_dir, run_name)
  script  <- file.path(cfg_dir, "calculate_metrics.py")

  if (!nzchar(py))          { ev_log("Python interpreter not set.");              return(FALSE) }
  if (!dir.exists(cfg_dir)) { ev_log(paste0("Script folder not found: ", cfg_dir)); return(FALSE) }
  if (!file.exists(script)) { ev_log(paste0("calculate_metrics.py not found in: ", cfg_dir)); return(FALSE) }

  wait_secs <- 0
  while (!dir.exists(rundir) && wait_secs < 15) {
    Sys.sleep(0.5); wait_secs <- wait_secs + 0.5
  }
  if (!dir.exists(rundir)) {
    ev_log(paste0("Run directory not found after 15 s: ", rundir))
    return(FALSE)
  }

  ev_log(paste0("Computing metrics: ", run_name, " \u2026"))
  res <- ev_run_py(py, script, args = c("--rundir", rundir), wd = cfg_dir)
  if (isTRUE(res$ok)) {
    ev_log(paste0("Metrics ready: ", run_name))
    return(TRUE)
  } else {
    ev_log(paste0("Metrics FAILED: ", run_name, " (code=", res$code, ")"))
    if (nzchar(res$msg)) ev_log(res$msg)
    return(FALSE)
  }
}

# ── helper: rebuild metrics/labels from the current visible run list ──────────
ev_rebuild_aggregates <- function(runs_dir) {
  visible <- setdiff(rv$available_runs %||% character(0),
                     rv$hidden_runs    %||% character(0))
  agg <- build_all_metrics(visible, runs_dir)
  rv$all_metrics_long <- agg$long
  rv$all_metrics_wide <- agg$wide
  rv$all_labels       <- ev_load_all_labels(visible, runs_dir)
}

# ── auto-sync: watch exec_status for newly succeeded runs ────────────────────
observeEvent(rv$exec_status, {
  st <- rv$exec_status
  if (is.null(st)) return()

  new_succeeded <- st$succeeded_runs %||% character(0)
  if (!length(new_succeeded)) return()

  runs_dir <- ev_runs_dir()
  if (is.null(runs_dir)) return()

  already_known <- rv$available_runs %||% character(0)
  # Exclude runs the user has explicitly hidden so they don't reappear
  truly_new <- setdiff(new_succeeded,
                       union(already_known, rv$hidden_runs %||% character(0)))
  if (!length(truly_new)) return()

  ev_log(paste0("New succeeded run(s) detected: ", paste(truly_new, collapse = ", ")))
  rv$available_runs <- sort(unique(c(already_known, truly_new)))

  any_computed <- FALSE
  for (rn in truly_new) {
    ok <- ev_compute_metrics(rn, runs_dir)
    if (ok) any_computed <- TRUE
  }

  if (any_computed) ev_rebuild_aggregates(runs_dir)

  rv$refresh_trigger <- rv$refresh_trigger + 1L
}, ignoreNULL = TRUE)

# ── helper: load all labels.csv into a named list of integer vectors ──────────
ev_load_all_labels <- function(run_names, runs_dir) {
  out <- list()
  for (rn in run_names) {
    f <- file.path(runs_dir, rn, "labels.csv")
    if (!file.exists(f)) next
    df <- tryCatch(read.csv(f, stringsAsFactors = FALSE, check.names = FALSE),
                   error = function(e) NULL)
    if (is.null(df) || !("label" %in% tolower(colnames(df)))) next
    colnames(df) <- tolower(colnames(df))
    out[[rn]] <- as.integer(df$label)
  }
  out
}

# ── dynamic run list UI ───────────────────────────────────────────────────────
output$ev_runs_ui <- renderUI({
  req(rv$refresh_trigger)

  visible_runs <- setdiff(rv$available_runs %||% character(0),
                          rv$hidden_runs    %||% character(0))

  if (!length(visible_runs))
    return(tags$em(class = "text-muted",
                   "No completed runs yet. Runs will appear here automatically as they finish."))

  runs_dir <- ev_runs_dir()

  tagList(lapply(visible_runs, function(rn) {
    show_id <- paste0("ev_show__",   rn)
    hide_id <- paste0("ev_hide__",   rn)

    has_metrics <- !is.null(runs_dir) &&
                   file.exists(file.path(runs_dir, rn, "metrics.csv"))

    is_selected <- isTRUE(rv$eval_current_run == rn)
    row_style   <- if (is_selected)
      "background:#fef3cd; border-radius:4px; padding:4px 6px; margin-bottom:4px;"
    else
      "padding:4px 6px; margin-bottom:4px;"

    div(style = row_style,
      fluidRow(
        column(7,
          tags$b(rn), tags$br(),
          tags$span(
            style = if (has_metrics) "color:#00a65a; font-size:11px;"
                    else             "color:#e08e0b; font-size:11px;",
            if (has_metrics) tagList(icon("check-circle"), " Metrics ready")
            else             tagList(icon("spinner"),      " Computing metrics\u2026")
          )
        ),
        column(3,
          actionButton(show_id, "Show", class = "btn-xs btn-primary",
                       style = "width:100%;")
        ),
        column(2,
          actionButton(hide_id, label = NULL, icon = icon("times"),
                       class = "btn-xs btn-danger",
                       title = "Hide this run from all panels (files kept on disk)",
                       style = "width:100%;")
        )
      )
    )
  }))
})

# ── observe per-run "Show" and "Hide" buttons ─────────────────────────────────
observe({
  req(length(rv$available_runs) > 0)
  runs_dir <- ev_runs_dir()
  req(!is.null(runs_dir))

  visible_runs <- setdiff(rv$available_runs %||% character(0),
                          rv$hidden_runs    %||% character(0))

  for (rn in visible_runs) {
    local({
      run     <- rn
      show_id <- paste0("ev_show__", run)
      hide_id <- paste0("ev_hide__", run)

      # Show button
      show_n   <- input[[show_id]] %||% 0L
      show_key <- paste0("show::", run)
      last_s   <- rv$eval_btn_clicks[[show_key]] %||% 0L
      if (show_n > last_s) {
        rv$eval_btn_clicks[[show_key]] <- show_n
        rv$eval_current_run <- run
        ev_log(paste0("Showing: ", run))
        rv$refresh_trigger <- rv$refresh_trigger + 1L
      }

      # Hide button — adds run to hidden_runs, clears selection if needed
      hide_n   <- input[[hide_id]] %||% 0L
      hide_key <- paste0("hide::", run)
      last_h   <- rv$eval_btn_clicks[[hide_key]] %||% 0L
      if (hide_n > last_h) {
        rv$eval_btn_clicks[[hide_key]] <- hide_n
        rv$hidden_runs <- unique(c(rv$hidden_runs %||% character(0), run))
        if (isTRUE(rv$eval_current_run == run)) rv$eval_current_run <- NULL
        ev_log(paste0("Hidden (not deleted): ", run))
        # Rebuild aggregates without this run
        rd <- ev_runs_dir()
        if (!is.null(rd)) ev_rebuild_aggregates(rd)
        rv$refresh_trigger <- rv$refresh_trigger + 1L
      }
    })
  }
})

# ── Add result from external directory ────────────────────────────────────────

# ev_pending_add and ev_add_dir_status are declared in S_Upload.R reactiveValues().

# ── shinyFiles directory picker ───────────────────────────────────────────────
# shinyDirChoose requires a plain named character vector for `roots`, NOT a
# reactive. We compute it once at server startup; WORKSPACE is defined in
# S_Upload.R as normalizePath("./workspace").
local({
  ws <- normalizePath(WORKSPACE, mustWork = FALSE)
  if (!dir.exists(ws)) dir.create(ws, recursive = TRUE, showWarnings = FALSE)
  ev_dir_roots <<- c(Projects = ws)   # assign to server env
})

shinyDirChoose(input, "ev_dir_picker",
               roots   = ev_dir_roots,
               session = session)

# Resolve the selected directory to an absolute path string.
# parseDirPath returns character(0) while the user is still navigating,
# and a length-1 string once a directory is confirmed.
ev_selected_dir <- reactive({
  sel <- input$ev_dir_picker
  if (is.null(sel) || identical(sel, list())) return(NULL)
  result <- tryCatch(
    parseDirPath(roots = ev_dir_roots, sel),
    error = function(e) character(0)
  )
  if (length(result) == 0L || is.na(result[1]) || !nzchar(result[1])) return(NULL)
  result[1]
})

# Display the selected path (or a placeholder) next to the Browse button
output$ev_dir_picker_display <- renderText({
  p <- ev_selected_dir()
  if (is.null(p)) "(no directory selected)"
  else p
})

output$ev_add_dir_msg_ui <- renderUI({
  msg <- rv$ev_add_dir_status %||% ""
  if (!nzchar(msg)) return(NULL)
  is_err <- grepl("^ERROR", msg)
  div(
    class = if (is_err) "text-danger" else "text-success",
    style = "font-size:12px; margin-top:4px;",
    msg
  )
})

observeEvent(input$ev_add_dir_btn, {
  rv$ev_add_dir_status <- NULL
  path <- trimws(ev_selected_dir() %||% "")
  if (is.null(path)) path <- ""

  # ── Validation ────────────────────────────────────────────────────────────
  if (!nzchar(path)) {
    rv$ev_add_dir_status <- "ERROR: Please select a directory using the Browse button."
    return()
  }
  path <- tryCatch(normalizePath(path, mustWork = FALSE), error = function(e) path)
  if (!dir.exists(path)) {
    rv$ev_add_dir_status <- paste0("ERROR: Directory not found: ", path)
    return()
  }

  run_name <- basename(path)
  runs_dir <- dirname(path)   # parent is treated as the Clustering_Results folder

  # Check labels.csv
  labels_csv <- file.path(path, "labels.csv")
  if (!file.exists(labels_csv)) {
    rv$ev_add_dir_status <- paste0(
      "ERROR: labels.csv not found in ", path,
      ". This file is required to display the spatial map.")
    return()
  }
  # Quick column check
  df_chk <- tryCatch(
    read.csv(labels_csv, nrows = 3, stringsAsFactors = FALSE, check.names = FALSE),
    error = function(e) NULL
  )
  if (is.null(df_chk) || !all(c("x","y","label") %in% tolower(colnames(df_chk)))) {
    rv$ev_add_dir_status <- "ERROR: labels.csv must contain columns x, y, label."
    return()
  }

  # Check for duplicate
  if (run_name %in% setdiff(rv$available_runs %||% character(0),
                             rv$hidden_runs    %||% character(0))) {
    rv$ev_add_dir_status <- paste0("Run '", run_name, "' is already in the list.")
    return()
  }
  # If it was previously hidden, un-hide it
  if (run_name %in% (rv$hidden_runs %||% character(0))) {
    rv$hidden_runs <- setdiff(rv$hidden_runs, run_name)
    ev_rebuild_aggregates(runs_dir)
    rv$refresh_trigger   <- rv$refresh_trigger + 1L
    rv$ev_add_dir_status <- paste0("Run '", run_name, "' restored from hidden list.")
    return()
  }

  # Check metrics.csv
  metrics_csv <- file.path(path, "metrics.csv")
  has_metrics <- file.exists(metrics_csv)

  if (has_metrics) {
    # All good — add directly
    rv$available_runs <- sort(unique(c(rv$available_runs %||% character(0), run_name)))
    ev_rebuild_aggregates(runs_dir)
    rv$refresh_trigger   <- rv$refresh_trigger + 1L
    rv$ev_add_dir_status <- paste0("\u2713 Added: ", run_name)
    ev_log(paste0("Manually added run: ", run_name, " (from ", path, ")"))
  } else {
    # No metrics.csv — check whether the .h5ad file exists for computation
    h5ad_path <- file.path(runs_dir, paste0(run_name, ".h5ad"))
    has_h5ad  <- file.exists(h5ad_path)

    # Store pending state and show modal
    rv$ev_pending_add <- list(run_name = run_name,
                               runs_dir = runs_dir,
                               path     = path,
                               has_h5ad = has_h5ad)

    modal_body <- if (has_h5ad) {
      tagList(
        p(tags$code("metrics.csv"), " was not found in the run directory."),
        p("The matching ", tags$code(paste0(run_name, ".h5ad")),
          " file was found. Click ", tags$b("Compute & Add"),
          " to calculate metrics now (requires Python), or ",
          tags$b("Add Without Metrics"), " to add the run for spatial map display only.")
      )
    } else {
      tagList(
        p(tags$code("metrics.csv"), " was not found in the run directory."),
        p(tags$span(class = "text-warning",
            icon("exclamation-triangle"),
            " The matching ", tags$code(paste0(run_name, ".h5ad")),
            " file was ", tags$b("not found"), " in ", tags$code(runs_dir),
            ". Metrics cannot be computed without it.")),
        p("You can still add the run for spatial map display only.")
      )
    }

    showModal(modalDialog(
      title  = paste0("Add run: ", run_name),
      modal_body,
      footer = tagList(
        if (has_h5ad)
          actionButton("ev_modal_compute_add", "Compute & Add",
                       class = "btn-success"),
        actionButton("ev_modal_add_no_metrics", "Add Without Metrics",
                     class = "btn-warning"),
        modalButton("Cancel")
      )
    ))
  }
})

# Modal: Compute metrics then add
observeEvent(input$ev_modal_compute_add, {
  removeModal()
  pending <- rv$ev_pending_add
  if (is.null(pending)) return()

  run_name <- pending$run_name
  runs_dir <- pending$runs_dir

  ev_log(paste0("Computing metrics for manually added run: ", run_name))
  ok <- ev_compute_metrics(run_name, runs_dir)

  rv$available_runs <- sort(unique(c(rv$available_runs %||% character(0), run_name)))
  ev_rebuild_aggregates(runs_dir)
  rv$refresh_trigger   <- rv$refresh_trigger + 1L
  rv$ev_pending_add    <- NULL
  rv$ev_add_dir_status <- if (ok)
    paste0("\u2713 Added with metrics: ", run_name)
  else
    paste0("\u26a0 Added (metrics computation failed): ", run_name)
  ev_log(paste0("Manually added run: ", run_name,
                if (ok) " (metrics OK)" else " (metrics FAILED)"))
})

# Modal: Add without metrics
observeEvent(input$ev_modal_add_no_metrics, {
  removeModal()
  pending <- rv$ev_pending_add
  if (is.null(pending)) return()

  run_name <- pending$run_name
  runs_dir <- pending$runs_dir

  rv$available_runs <- sort(unique(c(rv$available_runs %||% character(0), run_name)))
  ev_rebuild_aggregates(runs_dir)
  rv$refresh_trigger   <- rv$refresh_trigger + 1L
  rv$ev_pending_add    <- NULL
  rv$ev_add_dir_status <- paste0("\u2713 Added (no metrics): ", run_name)
  ev_log(paste0("Manually added run (no metrics): ", run_name))
})

output$ev_current_run_title <- renderText({
  if (is.null(rv$eval_current_run)) "No run selected"
  else paste0("Current run: ", rv$eval_current_run)
})

# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 1 — Per-metric bar charts
# ═══════════════════════════════════════════════════════════════════════════════
output$ev_metrics_compare_plot <- renderPlot({
  req(rv$all_metrics_long)
  df <- rv$all_metrics_long
  df$direction <- metric_direction[df$metric]
  df$direction[is.na(df$direction)] <- "higher_better"

  known_order   <- intersect(names(metric_direction), unique(df$metric))
  unknown_order <- sort(setdiff(unique(df$metric), names(metric_direction)))
  df$metric     <- factor(df$metric, levels = c(known_order, unknown_order))

  sel <- rv$eval_current_run %||% ""
  df$is_selected <- ifelse(df$run_name == sel, "selected", "other")

  metric_levels <- levels(df$metric)
  metric_levels <- metric_levels[metric_levels %in% unique(as.character(df$metric))]

  p_list <- lapply(metric_levels, function(met) {
    dsub  <- df[df$metric == met, , drop = FALSE]
    if (!nrow(dsub)) return(NULL)
    dir_i <- unique(dsub$direction); dir_i <- dir_i[!is.na(dir_i)]
    dir_i <- if (length(dir_i)) dir_i[1] else "higher_better"

    dsub <- if (dir_i == "higher_better") dplyr::arrange(dsub, dplyr::desc(value))
            else                          dplyr::arrange(dsub, value)
    dsub$run_name_ord <- factor(dsub$run_name, levels = rev(dsub$run_name))

    dir_label <- if (dir_i == "higher_better") "\u2191 higher better"
                 else                          "\u2193 lower better"

    ggplot(dsub, aes(x = run_name_ord, y = value, fill = is_selected)) +
      geom_col(width = 0.72) +
      coord_flip() +
      scale_fill_manual(values = c(selected = "#d7301f", other = "#6baed6")) +
      labs(title = met, subtitle = dir_label, x = NULL, y = "Value") +
      theme_bw(base_size = 11) +
      theme(legend.position  = "none",
            plot.title       = element_text(face = "bold", size = 11),
            plot.subtitle    = element_text(size = 9, colour = "grey50"),
            axis.text.y      = element_text(size = 8))
  })
  p_list <- Filter(Negate(is.null), p_list)
  validate(need(length(p_list) > 0, "No metrics available to plot."))
  patchwork::wrap_plots(p_list, ncol = 2)
})

# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 2 — PAS vs median_ETA² scatter
# Dynamic cutoff controls (absolute values, 0–1 range)
# ═══════════════════════════════════════════════════════════════════════════════

# Render the two cutoff sliders with data-driven defaults.
# Sliders use absolute metric values (0–1) so users see the actual threshold.
# CSS gradient on the slider track visually encodes filtered (red) vs kept (green).
output$ev_scatter_controls_ui <- renderUI({
  wide <- rv$all_metrics_wide
  if (is.null(wide) ||
      !("PAS" %in% colnames(wide)) ||
      !("median_ETA2" %in% colnames(wide))) {
    return(tags$p(class = "text-muted",
                  tags$small("Cutoff sliders will appear once metrics are available.")))
  }

  pas_vals  <- wide$PAS[is.finite(wide$PAS)]
  eta_vals  <- wide$median_ETA2[is.finite(wide$median_ETA2)]
  if (!length(pas_vals) || !length(eta_vals)) return(NULL)

  # Default: 75th-pct PAS (keep runs below), 25th-pct ETA2 (keep runs above)
  def_pas <- round(quantile(pas_vals, 0.75, na.rm = TRUE), 4)
  def_eta <- round(quantile(eta_vals, 0.25, na.rm = TRUE), 4)

  pas_min <- round(min(pas_vals), 4); pas_max <- round(max(pas_vals), 4)
  eta_min <- round(min(eta_vals), 4); eta_max <- round(max(eta_vals), 4)
  pas_step <- round((pas_max - pas_min) / 40, 4)
  eta_step <- round((eta_max - eta_min) / 40, 4)
  if (pas_step == 0) pas_step <- 0.001
  if (eta_step == 0) eta_step <- 0.001

  # Colour fractions for CSS gradient (fraction of slider range that is "filtered")
  pas_frac <- if (pas_max > pas_min)
    round((def_pas - pas_min) / (pas_max - pas_min) * 100) else 50
  eta_frac <- if (eta_max > eta_min)
    round((def_eta - eta_min) / (eta_max - eta_min) * 100) else 50

  # PAS: left of cutoff = kept (green), right = filtered (red)
  pas_gradient <- sprintf(
    "background: linear-gradient(to right, #41ab5d 0%%, #41ab5d %d%%, #d6604d %d%%, #d6604d 100%%);",
    pas_frac, pas_frac)
  # ETA2: left of cutoff = filtered (red), right = kept (green)
  eta_gradient <- sprintf(
    "background: linear-gradient(to right, #d6604d 0%%, #d6604d %d%%, #41ab5d %d%%, #41ab5d 100%%);",
    eta_frac, eta_frac)

  tagList(
    # Inject CSS to colour the slider tracks
    tags$style(HTML(sprintf("
      #ev_pas_thr .irs-line, #ev_pas_thr .irs-bar { %s }
      #ev_eta_thr .irs-line, #ev_eta_thr .irs-bar { %s }
      #ev_pas_thr .irs-bar, #ev_eta_thr .irs-bar {
        border-top: none; border-bottom: none; height: 8px; top: 25px; }
      #ev_pas_thr .irs-line, #ev_eta_thr .irs-line {
        height: 8px; top: 25px; border-radius: 4px; }
      #ev_pas_thr .irs-handle, #ev_eta_thr .irs-handle {
        border-color: #555; }
    ", pas_gradient, eta_gradient))),
    fluidRow(
      column(6,
        tags$div(
          tags$small(tags$b("PAS cutoff")),
          sliderInput("ev_pas_thr", label = NULL,
                      min = 0, max = 1,
                      value = isolate(input$ev_pas_thr) %||% def_pas,
                      step = 0.01)
        )
      ),
      column(6,
        tags$div(
          tags$small(tags$b("Median ETA² cutoff")),
          sliderInput("ev_eta_thr", label = NULL,
                      min = 0, max = 1,
                      value = isolate(input$ev_eta_thr) %||% def_eta,
                      step = 0.01)
        )
      )
    )
  )
})

# Update slider track gradient whenever the handle is moved
# (CSS gradient is static at render time; we re-render controls when data changes,
#  but for live handle-drag feedback we use a JS observer via shinyjs)
observe({
  req(rv$all_metrics_wide)
  wide <- rv$all_metrics_wide
  pas_vals <- wide$PAS[is.finite(wide$PAS)]
  eta_vals <- wide$median_ETA2[is.finite(wide$median_ETA2)]
  if (!length(pas_vals) || !length(eta_vals)) return()

  pas_min <- min(pas_vals); pas_max <- max(pas_vals)
  eta_min <- min(eta_vals); eta_max <- max(eta_vals)

  thr_pas <- input$ev_pas_thr %||% quantile(pas_vals, 0.75, na.rm = TRUE)
  thr_eta <- input$ev_eta_thr %||% quantile(eta_vals, 0.25, na.rm = TRUE)

  pas_frac <- if (pas_max > pas_min)
    round((thr_pas - pas_min) / (pas_max - pas_min) * 100) else 50
  eta_frac <- if (eta_max > eta_min)
    round((thr_eta - eta_min) / (eta_max - eta_min) * 100) else 50

  pas_gradient <- sprintf(
    "background: linear-gradient(to right, #41ab5d 0%%, #41ab5d %d%%, #d6604d %d%%, #d6604d 100%%);",
    pas_frac, pas_frac)
  eta_gradient <- sprintf(
    "background: linear-gradient(to right, #d6604d 0%%, #d6604d %d%%, #41ab5d %d%%, #41ab5d 100%%);",
    eta_frac, eta_frac)

  shinyjs::runjs(sprintf(
    "var s = document.createElement('style');
     s.innerHTML = '#ev_pas_thr .irs-line, #ev_pas_thr .irs-bar { %s }
                    #ev_eta_thr .irs-line, #ev_eta_thr .irs-bar { %s }';
     var old = document.getElementById('dyn-slider-css');
     if (old) old.remove();
     s.id = 'dyn-slider-css';
     document.head.appendChild(s);",
    gsub("'", "\\'", pas_gradient),
    gsub("'", "\\'", eta_gradient)
  ))
})


# Cutoff logic:
#   PAS  — lower is better; cutoff = ev_pas_thr (default = 75th-pct of data).
#          Runs with PAS > cutoff are filtered out (shown in red).
#   ETA² — higher is better; cutoff = ev_eta_thr (default = 25th-pct of data).
#          Runs with ETA² < cutoff are filtered out (shown in red).
# Candidate = passes BOTH cutoffs (top-left quadrant).
# ═══════════════════════════════════════════════════════════════════════════════

# Helper: build the scatter plot given a data.frame and threshold values.
# Extracted so both the interactive output and the PDF report can reuse it.
ev_build_scatter_plot <- function(df, thr_pas, thr_eta, sel = "") {
  df$is_kept     <- df$PAS <= thr_pas & df$median_ETA2 >= thr_eta
  df$is_selected <- df$run_name == sel
  df$colour_group <- dplyr::case_when(
    df$is_selected ~ "selected",
    df$is_kept     ~ "kept",
    TRUE           ~ "filtered"
  )
  colour_vals <- c(selected = "#d7301f", kept = "#41ab5d", filtered = "grey65")
  shape_vals  <- c(selected = 18L,       kept = 16L,       filtered = 16L)
  size_vals   <- c(selected = 5,         kept = 3.5,       filtered = 3)

  n_kept <- sum(df$is_kept, na.rm = TRUE)
  subtitle <- if (nrow(df) < 2)
    "Add more runs to make threshold lines meaningful"
  else
    paste0(n_kept, " kept run(s) in shaded quadrant")

  p <- ggplot(df, aes(x = PAS, y = median_ETA2,
                      colour = colour_group, shape = colour_group,
                      size   = colour_group)) +
    geom_vline(xintercept = thr_pas, linetype = "dashed",
               colour = "#636363", linewidth = 0.5) +
    geom_hline(yintercept = thr_eta, linetype = "dashed",
               colour = "#636363", linewidth = 0.5) +
    annotate("rect", xmin = -Inf, xmax = thr_pas,
             ymin = thr_eta, ymax = Inf,
             fill = "#41ab5d", alpha = 0.06) +
    geom_point() +
    scale_colour_manual(values = colour_vals, name = NULL,
      labels = c(selected = "Selected", kept = "Kept", filtered = "Filtered")) +
    scale_shape_manual(values = shape_vals, name = NULL,
      labels = c(selected = "Selected", kept = "Kept", filtered = "Filtered")) +
    scale_size_manual(values = size_vals, name = NULL,
      labels = c(selected = "Selected", kept = "Kept", filtered = "Filtered")) +
    labs(title    = "PAS vs Median ETA\u00b2",
         subtitle = subtitle,
         x = "PAS  \u2193 lower better",
         y = "Median ETA\u00b2  \u2191 higher better") +
    theme_bw(base_size = 12) +
    theme(legend.position = "bottom",
          plot.title      = element_text(face = "bold"),
          plot.subtitle   = element_text(size = 10, colour = "grey50"))

  if (requireNamespace("ggrepel", quietly = TRUE)) {
    p <- p + ggrepel::geom_text_repel(aes(label = run_name),
               size = 3, colour = "grey30", max.overlaps = 20,
               box.padding = 0.35, show.legend = FALSE)
  } else {
    p <- p + geom_text(aes(label = run_name),
               vjust = -0.8, size = 3, colour = "grey30", show.legend = FALSE)
  }
  p
}

output$ev_scatter_plot <- renderPlot({
  req(rv$all_metrics_wide)
  wide <- rv$all_metrics_wide

  validate(need("PAS" %in% colnames(wide) && "median_ETA2" %in% colnames(wide),
                "PAS and median_ETA2 are both required for this scatter plot.\nThey will appear once metrics have been computed."))

  df <- wide[, c("run_name", "PAS", "median_ETA2"), drop = FALSE]
  df <- df[complete.cases(df), ]
  validate(need(nrow(df) >= 1, "No complete PAS + median_ETA2 data yet."))

  # Thresholds come directly from the absolute-value sliders.
  # Sliders are initialised in renderUI (ev_scatter_controls_ui) using the
  # 75th-percentile PAS and 25th-percentile ETA2 of the current data as defaults.
  thr_pas <- input$ev_pas_thr %||% quantile(df$PAS,         0.75, na.rm = TRUE)
  thr_eta <- input$ev_eta_thr %||% quantile(df$median_ETA2, 0.25, na.rm = TRUE)

  ev_build_scatter_plot(df, thr_pas, thr_eta, sel = rv$eval_current_run %||% "")
})

# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 3 — Spatial clustering map (R ggplot2, from labels.csv)
# ═══════════════════════════════════════════════════════════════════════════════

# ── 36-colour palette designed for spatial cluster maps ──────────────────────
# Covers up to 36 clusters with high perceptual contrast.
# Sourced from a combination of ColorBrewer qualitative sets, Polychrome-36,
# and hand-picked high-chroma colours to ensure distinctiveness.
EV_CLUSTER_PAL36 <- c(
  "#E41A1C","#377EB8","#4DAF4A","#984EA3","#FF7F00","#A65628",
  "#F781BF","#1B9E77","#D95F02","#7570B3","#E7298A","#66A61E",
  "#E6AB02","#A6761D","#666666","#8DD3C7","#BEBADA","#FB8072",
  "#80B1D3","#FDB462","#B3DE69","#FCCDE5","#BC80BD","#CCEBC5",
  "#FFED6F","#2166AC","#D6604D","#4393C3","#92C5DE","#F4A582",
  "#FDDBC7","#D1E5F0","#B2182B","#053061","#40004B","#00441B"
)

# ── ΔE-aware colour assignment (adapted from plot_simple_withedge_coloradj) ──
# Uses CIE Lab colour space to maximise perceptual distance between
# spatially adjacent clusters.

ev_hex_to_lab <- function(hex_color) {
  rgb_color <- grDevices::col2rgb(hex_color) / 255
  as.numeric(grDevices::convertColor(t(rgb_color), from = "sRGB", to = "Lab"))
}

ev_calculate_deltaE <- function(lab1, lab2) sqrt(sum((lab1 - lab2)^2))

# Build spatial adjacency from pixel grid (exact boundary neighbours)
ev_build_pixel_adjacency <- function(df_labels) {
  coords <- df_labels[, c("x", "y", "label"), drop = FALSE]
  neighbors <- rbind(
    transform(coords, nx = x + 1L, ny = y),
    transform(coords, nx = x - 1L, ny = y),
    transform(coords, nx = x,      ny = y + 1L),
    transform(coords, nx = x,      ny = y - 1L)
  )
  merged <- merge(neighbors, coords,
                  by.x = c("nx", "ny"), by.y = c("x", "y"),
                  suffixes = c("", "_n"))
  bd <- merged[merged$label != merged$label_n, , drop = FALSE]
  if (nrow(bd) == 0)
    return(data.frame(label1 = character(), label2 = character()))
  unique(data.frame(label1 = bd$label, label2 = bd$label_n,
                    stringsAsFactors = FALSE))
}

ev_assign_cluster_colours <- function(df_labels, deltaE_thresh = 5) {
  cluster_labels <- as.character(sort(unique(df_labels$label)))
  n_cl           <- length(cluster_labels)

  # Choose palette: use EV_CLUSTER_PAL36 up to 36 clusters, then extend with HCL
  pal <- if (n_cl <= length(EV_CLUSTER_PAL36)) {
    EV_CLUSTER_PAL36[seq_len(n_cl)]
  } else {
    c(EV_CLUSTER_PAL36,
      grDevices::hcl(
        h = seq(0, 360 * (1 - 1 / (n_cl - length(EV_CLUSTER_PAL36))),
                length.out = n_cl - length(EV_CLUSTER_PAL36)),
        c = 65, l = 55
      ))
  }

  if (n_cl == 1L) return(setNames(pal[1], cluster_labels[1]))

  # Build adjacency from pixel grid boundaries
  edge_df <- ev_build_pixel_adjacency(df_labels)

  adj_matrix <- matrix(FALSE, nrow = n_cl, ncol = n_cl,
                       dimnames = list(cluster_labels, cluster_labels))
  if (nrow(edge_df) > 0) {
    for (i in seq_len(nrow(edge_df))) {
      l1 <- edge_df$label1[i]; l2 <- edge_df$label2[i]
      if (l1 %in% cluster_labels && l2 %in% cluster_labels) {
        adj_matrix[l1, l2] <- TRUE
        adj_matrix[l2, l1] <- TRUE
      }
    }
  }

  # Greedy colouring: process highest-degree clusters first;
  # among available colours pick the one with maximum ΔE to all neighbours.
  assigned_colors  <- setNames(rep(NA_character_, n_cl), cluster_labels)
  available_colors <- pal
  degrees          <- rowSums(adj_matrix)
  cl_order         <- cluster_labels[order(degrees, decreasing = TRUE)]

  assigned_colors[cl_order[1]] <- available_colors[1]
  available_colors <- available_colors[-1]

  for (cl in cl_order[-1]) {
    neighbors       <- cluster_labels[adj_matrix[cl, ]]
    neighbor_colors <- assigned_colors[neighbors]
    neighbor_colors <- neighbor_colors[!is.na(neighbor_colors)]

    if (length(neighbor_colors) == 0 || length(available_colors) == 0) {
      # No neighbours yet or palette exhausted — just take the next colour
      if (length(available_colors) > 0) {
        assigned_colors[cl] <- available_colors[1]
        available_colors    <- available_colors[-1]
      } else {
        # Recycle: pick colour with max min-ΔE to neighbours
        all_labs <- lapply(pal, ev_hex_to_lab)
        nb_labs  <- lapply(neighbor_colors, ev_hex_to_lab)
        scores   <- sapply(all_labs, function(clab)
          min(sapply(nb_labs, function(nlab) ev_calculate_deltaE(clab, nlab))))
        assigned_colors[cl] <- pal[which.max(scores)]
      }
    } else {
      nb_labs      <- lapply(neighbor_colors, ev_hex_to_lab)
      best_color   <- NULL
      best_min_dE  <- -Inf
      for (cand in available_colors) {
        cand_lab  <- ev_hex_to_lab(cand)
        min_dE    <- min(sapply(nb_labs, function(nlab)
          ev_calculate_deltaE(cand_lab, nlab)))
        if (min_dE > best_min_dE) {
          best_min_dE <- min_dE
          best_color  <- cand
        }
      }
      if (!is.null(best_color) && best_min_dE >= deltaE_thresh) {
        assigned_colors[cl] <- best_color
        available_colors    <- setdiff(available_colors, best_color)
      } else {
        assigned_colors[cl] <- available_colors[1]
        available_colors    <- available_colors[-1]
      }
    }
  }
  assigned_colors
}

# ── Boundary segment detection (pixel-exact cluster edges) ───────────────────
ev_find_boundary_segments <- function(df_labels) {
  make_segs <- function(df_sub) {
    if (nrow(df_sub) == 0)
      return(data.frame(x = numeric(), y = numeric(),
                        xend = numeric(), yend = numeric()))
    do.call(rbind, lapply(seq_len(nrow(df_sub)), function(i) {
      r <- df_sub[i, ]
      if (r$dir == "x")
        data.frame(x    = (r$x + r$nx) / 2, y    = r$y - 0.5,
                   xend = (r$x + r$nx) / 2, yend = r$y + 0.5)
      else
        data.frame(x    = r$x - 0.5, y    = (r$y + r$ny) / 2,
                   xend = r$x + 0.5, yend = (r$y + r$ny) / 2)
    }))
  }

  coords <- df_labels[, c("x", "y", "label"), drop = FALSE]
  neighbors <- rbind(
    transform(coords, nx = x + 1L, ny = y,  dir = "x"),
    transform(coords, nx = x - 1L, ny = y,  dir = "x"),
    transform(coords, nx = x,      ny = y + 1L, dir = "y"),
    transform(coords, nx = x,      ny = y - 1L, dir = "y")
  )
  merged <- merge(neighbors, coords,
                  by.x = c("nx", "ny"), by.y = c("x", "y"),
                  suffixes = c("", "_n"), all.x = TRUE)

  bd_outer <- merged[is.na(merged$label_n),  , drop = FALSE]
  bd_inner <- merged[!is.na(merged$label_n) & merged$label != merged$label_n, , drop = FALSE]
  unique(rbind(make_segs(bd_outer), make_segs(bd_inner)))
}

# ── Build spatial ggplot with boundary lines ──────────────────────────────────
ev_make_spatial_plot <- function(df, run_name = "", segment_linewidth = 0.05) {
  df$label <- as.character(df$label)

  colour_map   <- ev_assign_cluster_colours(df)
  edge_segs    <- ev_find_boundary_segments(df)
  df$label_fac <- factor(df$label, levels = names(colour_map))

  p <- ggplot() +
    geom_tile(data = df,
              aes(x = x, y = y, fill = label_fac),
              width = 1, height = 1) +
    scale_fill_manual(values = colour_map, name = "Cluster") +
    scale_y_reverse() +
    coord_equal()

  # Add boundary segments if any were found
  if (nrow(edge_segs) > 0) {
    # y coordinates need the same reversal as the tile layer
    # (ggplot handles this automatically via scale_y_reverse on the shared coord)
    p <- p + geom_segment(
      data        = edge_segs,
      aes(x = x, y = y, xend = xend, yend = yend),
      inherit.aes = FALSE,
      colour      = "black",
      linewidth   = segment_linewidth
    )
  }

  p +
    labs(title    = if (nzchar(run_name)) run_name else NULL,
         subtitle = paste0(length(unique(df$label)), " clusters  |  ", nrow(df), " pixels"),
         x = NULL, y = NULL) +
    theme_bw(base_size = 11) +
    theme(panel.grid      = element_blank(),
          axis.ticks      = element_blank(),
          axis.text       = element_blank(),
          plot.title      = element_text(face = "bold"),
          plot.subtitle   = element_text(size = 9, colour = "grey50"),
          legend.key.size = unit(0.45, "lines"))
}

output$ev_spatial_plot <- renderPlot({
  req(rv$eval_current_run)
  runs_dir <- ev_runs_dir(); req(!is.null(runs_dir))
  rn       <- rv$eval_current_run

  labels_csv <- file.path(runs_dir, rn, "labels.csv")
  validate(need(file.exists(labels_csv),
                "labels.csv not found. It will appear once metrics have been computed."))

  df <- tryCatch(read.csv(labels_csv, stringsAsFactors = FALSE, check.names = FALSE),
                 error = function(e) NULL)
  validate(need(!is.null(df) && nrow(df) > 0, "labels.csv is empty or unreadable."))
  colnames(df) <- tolower(trimws(colnames(df)))
  validate(need(all(c("x","y","label") %in% colnames(df)),
                "labels.csv must have columns: x, y, label"))

  df$label <- as.character(df$label)
  df$x     <- as.numeric(df$x)
  df$y     <- as.numeric(df$y)
  df       <- df[complete.cases(df[, c("x","y","label")]), ]

  ev_make_spatial_plot(df, rn)
}, res = 96)

# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 4 — Run similarity heatmap (pairwise NMI)
# ═══════════════════════════════════════════════════════════════════════════════
ev_compute_nmi_matrix <- function(labels_list) {
  nms <- names(labels_list)
  n   <- length(nms)
  mat <- matrix(NA_real_, nrow = n, ncol = n, dimnames = list(nms, nms))

  nmi_fn <- if (requireNamespace("aricode", quietly = TRUE)) {
    function(a, b) aricode::NMI(a, b)
  } else {
    function(a, b) {
      tab  <- table(a, b); n_ <- sum(tab)
      p_ab <- tab / n_
      p_a  <- rowSums(p_ab); p_b <- colSums(p_ab)
      h_a  <- -sum(p_a[p_a > 0] * log(p_a[p_a > 0]))
      h_b  <- -sum(p_b[p_b > 0] * log(p_b[p_b > 0]))
      mi   <- sum(p_ab[p_ab > 0] * log(p_ab[p_ab > 0] / outer(p_a, p_b)[p_ab > 0]))
      if ((h_a + h_b) == 0) 0 else 2 * mi / (h_a + h_b)
    }
  }

  for (i in seq_len(n)) {
    mat[i, i] <- 1.0
    if (i < n) for (j in (i+1L):n) {
      v <- tryCatch(nmi_fn(labels_list[[i]], labels_list[[j]]), error = function(e) NA_real_)
      mat[i, j] <- v; mat[j, i] <- v
    }
  }
  mat
}

# n_runs threshold above which cell text is suppressed (tiles become too small)
EV_NMI_TEXT_THRESHOLD <- 12L

ev_make_nmi_plot <- function(labels_list) {
  mat <- ev_compute_nmi_matrix(labels_list)
  
  # ---- Cluster and reorder rows and columns based on similarity ----
  dist_mat <- as.dist(1 - mat)
  hc <- hclust(dist_mat, method = "average")
  order <- hc$order
  mat <- mat[order, order]          
  nms <- rownames(mat)              
  # --------------------------------------------
  
  n   <- length(nms)
  
  # Keep only the lower triangle (excluding diagonal) so that:
  #   (a) diagonal NMI=1 values don't compress the colour scale, and
  #   (b) the plot is less cluttered (each pair shown once).
  mat_tri <- mat
  mat_tri[upper.tri(mat_tri, diag = TRUE)] <- NA
  
  long <- data.frame(
    run1  = rep(nms, times = n),
    run2  = rep(nms, each  = n),
    value = as.vector(mat_tri),
    stringsAsFactors = FALSE
  )
  # Drop cells that were masked (upper triangle + diagonal)
  long <- long[!is.na(long$value), , drop = FALSE]
  
  long$run1 <- factor(long$run1, levels = nms)
  long$run2 <- factor(long$run2, levels = rev(nms))
  
  # Colour midpoint and limits derived from actual off-diagonal values only,
  # so subtle differences are not washed out by the forced [0,1] range.
  off_vals <- mat[lower.tri(mat)]
  val_min  <- min(off_vals, na.rm = TRUE)
  val_max  <- max(off_vals, na.rm = TRUE)
  mid_val  <- median(off_vals, na.rm = TRUE)
  if (is.na(mid_val)) mid_val <- 0.5
  
  # Axis label size: shrink when many runs
  ax_size <- if (n > 20) 6 else if (n > 12) 7 else 9
  
  p <- ggplot(long, aes(x = run1, y = run2, fill = value)) +
    geom_tile(colour = "white", linewidth = 0.4) +
    scale_fill_gradient2(
      low      = "#2166ac",
      mid      = "white",
      high     = "#d6604d",
      midpoint = mid_val,
      limits   = c(val_min, val_max),
      name     = "NMI"
    ) +
    labs(title    = "Run Similarity (Pairwise NMI)",
         subtitle = "Lower triangle only \u2014 diagonal (NMI\u00a0=\u00a01) excluded to maximise colour contrast",
         x = NULL, y = NULL) +
    theme_bw(base_size = 11) +
    theme(axis.text.x   = element_text(angle = 35, hjust = 1, size = ax_size),
          axis.text.y   = element_text(size = ax_size),
          plot.title    = element_text(face = "bold"),
          plot.subtitle = element_text(size = 9, colour = "grey50"),
          legend.position = "right")
  
  # Only overlay numeric labels when tiles are large enough to read
  if (n <= EV_NMI_TEXT_THRESHOLD) {
    txt_size <- if (n > 8) 2.5 else 3
    p <- p + geom_text(aes(label = sprintf("%.2f", value)),
                       size = txt_size, colour = "grey20")
  }
  p
}
output$ev_nmi_heatmap <- renderPlot({
  labels_list <- rv$all_labels %||% list()
  validate(need(length(labels_list) >= 2,
                "At least 2 completed runs with labels.csv are needed for the similarity heatmap."))
  ev_make_nmi_plot(labels_list)
})

# ═══════════════════════════════════════════════════════════════════════════════
# DOWNLOADS
# ═══════════════════════════════════════════════════════════════════════════════

# ── All runs metrics CSV ──────────────────────────────────────────────────────
output$ev_dl_all_metrics_btn <- downloadHandler(
  filename = function()
    paste0("all_runs_metrics_", format(Sys.Date(), "%Y%m%d"), ".csv"),
  content = function(file) {
    req(rv$all_metrics_wide)
    write.csv(rv$all_metrics_wide, file, row.names = FALSE, quote = TRUE)
  }
)

# ── Combined labels CSV (X, Y, <run1>, <run2>, ...) ──────────────────────────
# Each row is a spatial spot. Column 1 = X, column 2 = Y.
# Subsequent columns are the integer cluster label from each run's labels.csv.
# Spots are matched on (x, y) coordinates; runs with missing spots get NA.
output$ev_dl_labels_btn <- downloadHandler(
  filename = function()
    paste0("combined_labels_", format(Sys.Date(), "%Y%m%d"), ".csv"),
  content = function(file) {
    runs_dir <- ev_runs_dir()
    validate(need(!is.null(runs_dir), "No runs directory found."))

    visible <- setdiff(rv$available_runs %||% character(0),
                       rv$hidden_runs    %||% character(0))
    validate(need(length(visible) > 0, "No completed runs available."))

    # Read labels.csv for every visible run that has one
    label_dfs <- list()
    for (rn in visible) {
      f <- file.path(runs_dir, rn, "labels.csv")
      if (!file.exists(f)) next
      df <- tryCatch(read.csv(f, stringsAsFactors = FALSE, check.names = FALSE),
                     error = function(e) NULL)
      if (is.null(df) || nrow(df) == 0) next
      colnames(df) <- tolower(trimws(colnames(df)))
      if (!all(c("x", "y", "label") %in% colnames(df))) next
      df$x <- as.numeric(df$x)
      df$y <- as.numeric(df$y)
      df   <- df[complete.cases(df[, c("x", "y", "label")]), ]
      if (!nrow(df)) next
      # Keep only x, y, label; rename label to run name
      label_dfs[[rn]] <- df[, c("x", "y", "label")]
      colnames(label_dfs[[rn]])[3] <- rn
    }

    validate(need(length(label_dfs) > 0,
                  "No runs with valid labels.csv found."))

    # Build master coordinate grid from the union of all (x, y) pairs
    all_coords <- unique(do.call(rbind, lapply(label_dfs, function(d) d[, c("x","y")])))
    all_coords <- all_coords[order(all_coords$y, all_coords$x), ]
    rownames(all_coords) <- NULL

    # Left-join each run's labels onto the master grid
    result <- all_coords
    for (rn in names(label_dfs)) {
      d <- label_dfs[[rn]]
      # Create a lookup key
      d$key        <- paste(d$x, d$y, sep = "_")
      result$key   <- paste(result$x, result$y, sep = "_")
      result[[rn]] <- d[[rn]][match(result$key, d$key)]
    }
    result$key <- NULL   # drop helper column

    # Capitalise coordinate column names for output
    colnames(result)[1:2] <- c("X", "Y")

    write.csv(result, file, row.names = FALSE, quote = FALSE)
  }
)

# ── Full PDF report ───────────────────────────────────────────────────────────
# Layout (A4 landscape, 11.69 × 8.27 in):
#   Page 1: Spatial maps for all runs — patchwork grid, ncol auto-fitted
#   Page 2: Per-metric bar charts (patchwork, ncol = 2)
#   Page 3: PAS vs ETA² scatter  |  NMI heatmap  (side by side, patchwork)
output$ev_dl_report_btn <- downloadHandler(
  filename = function()
    paste0("clustering_report_", format(Sys.Date(), "%Y%m%d"), ".pdf"),
  content = function(file) {
    runs_dir <- ev_runs_dir()
    validate(need(!is.null(runs_dir), "No runs directory found."))
    validate(need(length(rv$available_runs) > 0, "No completed runs to report."))

    grDevices::pdf(file, width = 11.69, height = 8.27)
    on.exit(grDevices::dev.off(), add = TRUE)

    # ── Page 1: Spatial maps for all runs ──────────────────────────────────
    sp_plots <- list()
    for (rn in rv$available_runs) {
      f <- file.path(runs_dir, rn, "labels.csv")
      if (!file.exists(f)) next
      df <- tryCatch(read.csv(f, stringsAsFactors = FALSE, check.names = FALSE),
                     error = function(e) NULL)
      if (is.null(df) || nrow(df) == 0) next
      colnames(df) <- tolower(trimws(colnames(df)))
      if (!all(c("x","y","label") %in% colnames(df))) next
      df$label <- as.character(df$label)
      df$x     <- as.numeric(df$x)
      df$y     <- as.numeric(df$y)
      df       <- df[complete.cases(df[, c("x","y","label")]), ]
      sp_plots[[rn]] <- ev_make_spatial_plot(df, rn)
    }

    if (length(sp_plots) > 0) {
      # Fixed layout: max 4 columns × 2 rows = 8 maps per A4-landscape page.
      # Each spatial tile is kept at a consistent size regardless of run count.
      MAPS_PER_ROW  <- 4L
      MAPS_PER_PAGE <- 8L   # 4 cols × 2 rows

      sp_names <- names(sp_plots)
      n_sp     <- length(sp_names)
      n_pages  <- ceiling(n_sp / MAPS_PER_PAGE)

      for (pg in seq_len(n_pages)) {
        idx   <- seq((pg - 1L) * MAPS_PER_PAGE + 1L,
                     min(pg * MAPS_PER_PAGE, n_sp))
        chunk <- sp_plots[sp_names[idx]]
        n_chunk <- length(chunk)
        ncol_pg <- min(MAPS_PER_ROW, n_chunk)

        page_title <- if (n_pages == 1L)
          "Spatial Clustering Maps \u2014 All Runs"
        else
          sprintf("Spatial Clustering Maps \u2014 All Runs  (page %d / %d)", pg, n_pages)

        p_sp <- patchwork::wrap_plots(chunk, ncol = ncol_pg) +
          patchwork::plot_annotation(
            title = page_title,
            theme = theme(plot.title = element_text(face = "bold", size = 14))
          )
        print(p_sp)
      }
    }

    # ── Page 2: Per-metric bar charts ──────────────────────────────────────
    if (!is.null(rv$all_metrics_long)) {
      df_m <- rv$all_metrics_long
      df_m$direction <- metric_direction[df_m$metric]
      df_m$direction[is.na(df_m$direction)] <- "higher_better"
      known_order   <- intersect(names(metric_direction), unique(df_m$metric))
      unknown_order <- sort(setdiff(unique(df_m$metric), names(metric_direction)))
      df_m$metric   <- factor(df_m$metric, levels = c(known_order, unknown_order))
      #----- Do not highlight any run in the PDF -----
      #sel <- rv$eval_current_run %||% ""
      #df_m$is_selected <- ifelse(df_m$run_name == sel, "selected", "other")
      df_m$is_selected <- "other" 
      #-----------------------------------------------
      metric_levels <- levels(df_m$metric)
      metric_levels <- metric_levels[metric_levels %in% unique(as.character(df_m$metric))]

      bar_plots <- lapply(metric_levels, function(met) {
        dsub <- df_m[df_m$metric == met, ]
        if (!nrow(dsub)) return(NULL)
        dir_i <- unique(dsub$direction); dir_i <- dir_i[!is.na(dir_i)]
        dir_i <- if (length(dir_i)) dir_i[1] else "higher_better"
        dsub  <- if (dir_i == "higher_better") dplyr::arrange(dsub, dplyr::desc(value))
                 else dplyr::arrange(dsub, value)
        dsub$run_name_ord <- factor(dsub$run_name, levels = rev(dsub$run_name))
        dir_label <- if (dir_i == "higher_better") "\u2191 higher better" else "\u2193 lower better"
        ggplot(dsub, aes(x = run_name_ord, y = value, fill = is_selected)) +
          geom_col(width = 0.72) + coord_flip() +
          scale_fill_manual(values = c(selected = "#d7301f", other = "#6baed6")) +
          labs(title = met, subtitle = dir_label, x = NULL, y = "Value") +
          theme_bw(base_size = 10) +
          theme(legend.position = "none",
                plot.title    = element_text(face = "bold", size = 10),
                plot.subtitle = element_text(size = 8, colour = "grey50"),
                axis.text.y   = element_text(size = 7))
      })
      bar_plots <- Filter(Negate(is.null), bar_plots)
      if (length(bar_plots)) {
        p_bar <- patchwork::wrap_plots(bar_plots, ncol = 2) +
          patchwork::plot_annotation(
            title = "Per-Metric Rankings \u2014 All Runs",
            theme = theme(plot.title = element_text(face = "bold", size = 14))
          )
        print(p_bar)
      }
    }

    # ── Page 3: Scatter + NMI heatmap side by side ─────────────────────────
    p_scatter <- NULL
    p_nmi     <- NULL

    # Scatter — reuse ev_build_scatter_plot() with current slider cutoffs
    if (!is.null(rv$all_metrics_wide)) {
      wide <- rv$all_metrics_wide
      if ("PAS" %in% colnames(wide) && "median_ETA2" %in% colnames(wide)) {
        df_sc <- wide[, c("run_name","PAS","median_ETA2"), drop = FALSE]
        df_sc <- df_sc[complete.cases(df_sc), ]
        if (nrow(df_sc) >= 1) {
          thr_pas <- isolate(input$ev_pas_thr) %||%
                       quantile(df_sc$PAS,         0.75, na.rm = TRUE)
          thr_eta <- isolate(input$ev_eta_thr) %||%
                       quantile(df_sc$median_ETA2, 0.25, na.rm = TRUE)
          #----- Do not highlight any run in the PDF -----
          p_scatter <- ev_build_scatter_plot(
            df_sc, thr_pas, thr_eta,
            sel = "" #rv$eval_current_run %||% ""
          )
        }
      }
    }

    # NMI heatmap
    labels_list <- rv$all_labels %||% list()
    if (length(labels_list) >= 2)
      p_nmi <- ev_make_nmi_plot(labels_list)

    # Combine scatter + NMI side by side (or print whichever is available)
    if (!is.null(p_scatter) && !is.null(p_nmi)) {
      p_combined <- (p_scatter | p_nmi) +
        patchwork::plot_annotation(
          title = "Trade-off Analysis & Run Similarity",
          theme = theme(plot.title = element_text(face = "bold", size = 14))
        )
      print(p_combined)
    } else if (!is.null(p_scatter)) {
      print(p_scatter + patchwork::plot_annotation(
        title = "PAS vs Median ETA\u00b2",
        theme = theme(plot.title = element_text(face = "bold", size = 14))))
    } else if (!is.null(p_nmi)) {
      print(p_nmi + patchwork::plot_annotation(
        title = "Run Similarity (NMI)",
        theme = theme(plot.title = element_text(face = "bold", size = 14))))
    }
  }
)
