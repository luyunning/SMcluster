# S_Upload.R
# Handles file upload, project initialisation, and ion preview.
# Exposes:  rv$peak_data, rv$project_dir, rv$project_name  (used by all downstream tabs)

# ── helpers ──────────────────────────────────────────────────────────────────
sanitize_name <- function(x) {
  x <- trimws(x)
  x <- gsub("[^[:alnum:]_\\-]", "_", x, perl = TRUE)
  x <- gsub("_+", "_", x)
  x
}

WORKSPACE <- normalizePath("./workspace", mustWork = FALSE)

# ── shared reactive state ─────────────────────────────────────────────────────
rv <- reactiveValues(
  peak_data    = NULL,   # data.frame: X, Y, [ions...]
  project_name = NULL,   # character(1)
  project_dir  = NULL,   # character(1) full path
  score_ready  = FALSE,  # set TRUE by S_Preprocess after scores computed
  # preprocessing state (owned here so S_Preprocess can read)
  noise_adj    = NULL,
  mz_pas       = NULL,
  col_names    = NULL,
  data_file    = NULL,
  noise_applied = FALSE,
  pas_applied   = FALSE,
  applied_noise_score = NA_real_,
  applied_noise_rank  = NA_real_,
  applied_pas_score   = NA_real_,
  applied_pas_rank    = NA_real_,
  # clustering state
  methods_df      = NULL,
  run_ids         = integer(0),
  run_id_counter  = 0L,
  run_logs        = character(0),
  run_preset      = list(),  # named list: run_id -> method_name (for Add All Methods)
  run_mode        = list(),  # named list: run_id -> "simple" | "advanced"
  exec_status     = NULL,   # list: n_total, n_ok, n_fail, current_run, state ("idle"/"running"/"done")
  bg_process      = NULL,   # callr::r_bg() handle for the active background worker
  bg_log_file     = NULL,   # path to the shared log file written by the worker
  bg_status_file  = NULL,   # path to the shared status RDS written by the worker
  bg_log_pos      = 0L,     # byte offset: how far we have already read from the log file
  cl_input_file   = NULL,   # path to CSV (derived from active project)
  cl_input_dir    = NULL,   # directory of that CSV
  cl_dataname     = NULL,   # stem of that CSV
  # evaluation state
  available_runs    = character(0),
  hidden_runs       = character(0),   # runs hidden by the user (not deleted from disk)
  eval_current_run  = NULL,
  eval_btn_clicks   = list(),
  eval_logs         = character(0),
  all_metrics_long  = NULL,
  all_metrics_wide  = NULL,
  all_labels        = list(),         # named list: run_name -> integer label vector
  refresh_trigger   = 0L,
  ev_add_dir_status = NULL,           # status message for the "Add from directory" widget
  ev_pending_add    = NULL            # pending add state while modal is open
)

# ── auto-fill project name from filename ──────────────────────────────────────
observeEvent(input$upload_file, {
  req(input$upload_file)
  stem <- tools::file_path_sans_ext(input$upload_file$name)
  updateTextInput(session, "upload_project_name", value = sanitize_name(stem))
})

# ── shared helper: read a CSV into the standard peak_data format ──────────────
read_peak_csv <- function(path) {
  df <- read.csv(path, check.names = FALSE)
  colnames(df)[1:2] <- c("X", "Y")
  df[is.na(df)] <- 0
  df
}

# ── shared helper: create raw/ subdirectory and copy the project CSV into it ──
# Returns the path to the raw/ directory.
# This ensures Clustering Run always reads from a versioned subdirectory
# (raw/ or filter_sns_topN/) rather than the project root, keeping the
# input-selection logic uniform regardless of whether preprocessing was done.
init_raw_dir <- function(proj_dir, pname, data_path) {
  raw_dir <- file.path(proj_dir, "raw")
  dir.create(raw_dir, recursive = TRUE, showWarnings = FALSE)
  dest <- file.path(raw_dir, paste0(pname, ".csv"))
  if (!file.exists(dest))
    file.copy(data_path, dest, overwrite = FALSE)
  raw_dir
}

# ── initialise project from uploaded file ────────────────────────────────────
observeEvent(input$upload_init_btn, {
  req(input$upload_file)

  pname <- sanitize_name(input$upload_project_name)
  if (!nzchar(pname))
    pname <- sanitize_name(tools::file_path_sans_ext(input$upload_file$name))

  validate(need(nzchar(pname), "Project name cannot be empty."))
  validate(need(
    tolower(tools::file_ext(input$upload_file$name)) == "csv",
    "Please upload a .csv file."
  ))

  if (!dir.exists(WORKSPACE)) dir.create(WORKSPACE, recursive = TRUE)
  proj_dir <- file.path(WORKSPACE, pname)

  if (dir.exists(proj_dir)) {
    # project already exists — just reload
    output$upload_init_msg <- renderText(
      paste0("Project '", pname, "' already exists — reloading.\nDirectory: ", proj_dir)
    )
  } else {
    dir.create(proj_dir, recursive = TRUE)
    dest <- file.path(proj_dir, paste0(pname, ".csv"))
    ok   <- file.copy(input$upload_file$datapath, dest, overwrite = FALSE)
    validate(need(ok, "File copy failed. Check disk permissions."))
    output$upload_init_msg <- renderText(
      paste0("Project initialised.\nDirectory: ", proj_dir)
    )
  }

  data_path <- file.path(proj_dir, paste0(pname, ".csv"))
  df <- tryCatch(read_peak_csv(data_path), error = function(e) NULL)
  validate(need(!is.null(df) && ncol(df) >= 3,
                "Could not read CSV or file has fewer than 3 columns."))

  # Create raw/ subdirectory so Clustering Run has a versioned input path
  raw_dir <- init_raw_dir(proj_dir, pname, data_path)

  rv$peak_data    <- df
  rv$project_name <- pname
  rv$project_dir  <- proj_dir
  rv$data_file    <- data_path
  rv$score_ready  <- FALSE
  rv$col_names    <- colnames(df)[-(1:2)]

  # Point clustering input at raw/ by default; Preprocessing Apply will update
  # rv$cl_input_dir to the relevant filter_sns_topN/ directory when applied.
  rv$cl_input_file <- file.path(raw_dir, paste0(pname, ".csv"))
  rv$cl_input_dir  <- raw_dir
  rv$cl_dataname   <- pname

  # Reset downstream state
  rv$noise_adj <- rv$mz_pas <- NULL
  rv$noise_applied <- rv$pas_applied <- FALSE
})

# ── load example data ─────────────────────────────────────────────────────────
observeEvent(input$upload_use_example, {
  rds_path <- file.path("example_data", "peakData.rds")
  validate(need(file.exists(rds_path), "Example data file not found (example_data/peakData.rds)."))

  df <- readRDS(rds_path)
  colnames(df)[1:2] <- c("X", "Y")
  df[is.na(df)] <- 0

  pname    <- "example_project"
  proj_dir <- file.path(WORKSPACE, pname)
  if (!dir.exists(proj_dir)) dir.create(proj_dir, recursive = TRUE)
  data_path <- file.path(proj_dir, paste0(pname, ".csv"))
  write.csv(df, data_path, row.names = FALSE, quote = FALSE)

  raw_dir <- init_raw_dir(proj_dir, pname, data_path)

  rv$peak_data    <- df
  rv$project_name <- pname
  rv$project_dir  <- proj_dir
  rv$data_file    <- data_path
  rv$score_ready  <- FALSE
  rv$col_names    <- colnames(df)[-(1:2)]
  rv$noise_adj <- rv$mz_pas <- NULL
  rv$noise_applied <- rv$pas_applied <- FALSE

  rv$cl_input_file <- file.path(raw_dir, paste0(pname, ".csv"))
  rv$cl_input_dir  <- raw_dir
  rv$cl_dataname   <- pname

  updateTextInput(session, "upload_project_name", value = pname)
  output$upload_init_msg <- renderText(
    paste0("Example data loaded.\nDirectory: ", proj_dir)
  )
})

# ── combined summary UI (table + badge) ──────────────────────────────────────
output$upload_summary_ui <- renderUI({
  if (is.null(rv$peak_data)) {
    tagList(
      tags$p(class = "text-muted", style = "margin-top:8px;",
             icon("upload"), " Load a file or use example data to see summary statistics."),
      tags$span(class = "label label-default", "No data loaded")
    )
  } else {
    df <- rv$peak_data
    tbl <- data.frame(
      Statistic = c("Pixels", "Rows (X)", "Cols (Y)", "Ion features"),
      Value     = c(
        nrow(df),
        length(unique(df$X)),
        length(unique(df$Y)),
        ncol(df) - 2L
      )
    )
    tagList(
      tags$table(
        class = "table table-condensed table-bordered",
        style = "font-size:13px; margin-bottom:10px;",
        tags$thead(tags$tr(tags$th("Statistic"), tags$th("Value"))),
        tags$tbody(
          lapply(seq_len(nrow(tbl)), function(i)
            tags$tr(tags$td(tbl$Statistic[i]), tags$td(tbl$Value[i]))
          )
        )
      ),
      tags$span(class = "label label-success",
                icon("check"), " Data ready: ", rv$project_name)
    )
  }
})

# ── ion selector ─────────────────────────────────────────────────────────────
observe({
  req(rv$peak_data)
  ions <- colnames(rv$peak_data)[-(1:2)]
  updateSelectizeInput(session, "upload_ion_select",
                       choices  = ions,
                       selected = ions[1],
                       server   = TRUE)
})

# ── ion spatial plot ──────────────────────────────────────────────────────────
output$upload_ion_plot <- renderPlot({
  req(input$upload_ion_select, rv$peak_data)
  df  <- rv$peak_data
  ion <- input$upload_ion_select
  validate(need(ion %in% colnames(df), "Selected ion not found in data."))

  d <- df[, c("X", "Y", ion)]
  colnames(d)[3] <- "intensity"
  d$intensity[d$intensity <= 0] <- NA

  loc_range <- range(c(df$X, df$Y), na.rm = TRUE)

  ggplot(d, aes(X, Y, colour = log10(intensity))) +
    geom_point(size = 1.2) +
    scale_color_distiller(palette = "Spectral", name = "log10(Int)",
                          na.value = "grey85") +
    coord_equal() +
    xlim(loc_range) + ylim(loc_range) +
    ggtitle(paste0("Ion: ", ion)) +
    theme_bw(base_size = 13) +
    theme(plot.title = element_text(hjust = 0.5))
})

