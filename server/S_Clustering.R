## S_Clustering.R
## Server module for the "Clustering Run" tab.
##
## Responsibilities:
##   - Resolve the Python interpreter and script directory from the global
##     constants PYTHON_PATH and SCRIPT_DIR (defined in app.R).
##   - Auto-load the method registry from methods.csv whenever SCRIPT_DIR is
##     available; no manual "Load Methods" action is required.
##   - Derive the input CSV path from the active project (rv$project_dir /
##     rv$project_name); no separate file upload is needed.
##   - Manage the dynamic run queue: add individual runs, add all methods at
##     once, or clear the queue.
##   - Apply common parameter settings and per-run parameter overrides at
##     execution time (priority: method defaults < common settings < per-run).
##   - Execute the full pipeline asynchronously via callr::r_bg():
##     init.py → per-method scripts → R merge (labels.csv → merged_vectors.csv).
##     A reactiveTimer(500) polls shared log/status files for real-time UI updates.
##
## Reactive values consumed (set by other modules):
##   rv$project_dir    — absolute path to the active project directory
##   rv$project_name   — stem name of the active project
##   rv$methods_df     — data.frame of loaded methods (method_name, script_name, default_args)
##   rv$run_ids        — integer vector of active run IDs
##   rv$run_id_counter — counter used to generate unique run IDs
##   rv$run_logs       — character vector of timestamped log lines
##   rv$run_preset     — named list mapping run ID → pre-selected method name

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

# Parse a CLI arg string into an ordered data.frame with columns:
#   key   (e.g. "n_clusters"),  value (e.g. "10"),  is_flag (logical)
# Used by the simple-mode KV form to generate one input per parameter.
parse_args_to_kv <- function(arg_text) {
  txt <- trimws(arg_text %||% "")
  if (!nzchar(txt)) return(data.frame(key = character(), value = character(),
                                       is_flag = logical(), stringsAsFactors = FALSE))
  tokens <- strsplit(txt, "\\s+")[[1]]
  rows   <- list()
  i      <- 1L
  while (i <= length(tokens)) {
    tok <- tokens[i]
    if (startsWith(tok, "--")) {
      key_raw <- sub("^--", "", tok)
      if (i + 1L <= length(tokens) && !startsWith(tokens[i + 1L], "--")) {
        rows[[length(rows) + 1L]] <- data.frame(
          key = key_raw, value = tokens[i + 1L], is_flag = FALSE,
          stringsAsFactors = FALSE)
        i <- i + 2L
      } else {
        rows[[length(rows) + 1L]] <- data.frame(
          key = key_raw, value = "", is_flag = TRUE,
          stringsAsFactors = FALSE)
        i <- i + 1L
      }
    } else {
      i <- i + 1L
    }
  }
  if (!length(rows))
    return(data.frame(key = character(), value = character(),
                      is_flag = logical(), stringsAsFactors = FALSE))
  do.call(rbind, rows)
}

# Serialise a KV data.frame back to a CLI string.
kv_to_args_string <- function(kv_df) {
  if (is.null(kv_df) || nrow(kv_df) == 0) return("")
  parts <- mapply(function(k, v, flag) {
    if (flag) paste0("--", k) else paste0("--", k, " ", v)
  }, kv_df$key, kv_df$value, kv_df$is_flag,
  SIMPLIFY = TRUE, USE.NAMES = FALSE)
  paste(parts, collapse = " ")
}

# Split a whitespace-separated argument string into a named list:
#   list("--key" = "value", "--flag" = NA, ...)
# Handles both "--key value" and bare "--flag" tokens.
parse_args_named <- function(arg_text) {
  txt <- trimws(arg_text %||% "")
  if (!nzchar(txt)) return(list())
  tokens <- strsplit(txt, "\\s+")[[1]]
  result <- list()
  i <- 1L
  while (i <= length(tokens)) {
    tok <- tokens[i]
    if (startsWith(tok, "--")) {
      key <- tok
      if (i + 1L <= length(tokens) && !startsWith(tokens[i + 1L], "--")) {
        result[[key]] <- tokens[i + 1L]
        i <- i + 2L
      } else {
        result[[key]] <- NA_character_   # bare flag
        i <- i + 1L
      }
    } else {
      i <- i + 1L   # skip unexpected positional tokens
    }
  }
  result
}

# Serialise a named arg list back to a CLI string.
args_to_string <- function(arg_list) {
  if (!length(arg_list)) return("")
  parts <- mapply(function(k, v) {
    if (is.na(v)) k else paste(k, v)
  }, names(arg_list), arg_list, SIMPLIFY = TRUE, USE.NAMES = FALSE)
  paste(parts, collapse = " ")
}

# Apply common overrides onto a per-run arg string.
# Keys present in common_args replace the same key in run_args;
# keys absent from run_args are appended.
apply_common_overrides <- function(run_arg_text, common_arg_text) {
  common <- parse_args_named(common_arg_text)
  if (!length(common)) return(run_arg_text)
  run    <- parse_args_named(run_arg_text)
  for (k in names(common)) run[[k]] <- common[[k]]
  args_to_string(run)
}

# Split a final arg string into a character vector for system2().
parse_cmd_args <- function(arg_text) {
  txt <- trimws(arg_text %||% "")
  if (!nzchar(txt)) return(character(0))
  strsplit(txt, "\\s+")[[1]]
}

# Note: Python script execution is handled inside cl_worker() which runs in a
# separate process via callr::r_bg(). No run_python_script() helper is needed
# in the main session.

# ---------------------------------------------------------------------------
# Resolve runtime paths from global constants (defined in app.R)
# ---------------------------------------------------------------------------

cl_python <- reactive({ PYTHON_PATH })

cl_script_dir <- reactive({ SCRIPT_DIR })

# ---------------------------------------------------------------------------
# Auto-load methods.csv whenever SCRIPT_DIR becomes available
# ---------------------------------------------------------------------------

# Internal helper: read and validate methods.csv; returns a data.frame or NULL.
load_methods_from_dir <- function(cfg_dir) {
  methods_file <- file.path(cfg_dir, "methods.csv")
  if (!dir.exists(cfg_dir) || !file.exists(methods_file)) return(NULL)

  df <- tryCatch(
    read.csv(methods_file, header = TRUE, stringsAsFactors = FALSE,
             check.names = FALSE),
    error = function(e) NULL
  )
  if (is.null(df) || ncol(df) < 2) return(NULL)

  colnames(df)[1:2] <- c("method_name", "script_name")
  if (ncol(df) >= 3) colnames(df)[3] <- "default_args" else df$default_args <- ""

  df$method_name  <- trimws(df$method_name)
  df$script_name  <- trimws(df$script_name)
  df$default_args <- trimws(as.character(df$default_args %||% ""))
  df$default_args[is.na(df$default_args)] <- ""

  df <- df[nzchar(df$method_name) & nzchar(df$script_name),
           c("method_name", "script_name", "default_args"), drop = FALSE]
  if (nrow(df) == 0) return(NULL)
  df
}

# Observe SCRIPT_DIR and auto-load methods.csv on startup / change.
observe({
  cfg_dir <- cl_script_dir()
  df <- load_methods_from_dir(cfg_dir)
  if (!is.null(df) && !identical(rv$methods_df, df)) {
    rv$methods_df     <- df
    rv$run_ids        <- integer(0)
    rv$run_id_counter <- 0L
  }
})

# Status badge: how many methods are loaded.
output$cl_methods_summary <- renderUI({
  if (is.null(rv$methods_df)) {
    tags$p(class = "text-muted",
           icon("exclamation-triangle"),
           " No methods loaded. Check that ", tags$code("methods.csv"),
           " exists in the script folder.")
  } else {
    tags$p(class = "text-success",
           icon("check"), " ",
           tags$b(nrow(rv$methods_df)), " methods available from ",
           tags$code("methods.csv"), ".")
  }
})

# ---------------------------------------------------------------------------
# Input CSV path
# ---------------------------------------------------------------------------
# rv$cl_input_file / rv$cl_input_dir / rv$cl_dataname are set by S_Upload.R
# on project initialisation (pointing to raw/) and updated by S_Preprocess.R
# after each Apply (pointing to the relevant filter_sns_topN/ directory).
# No additional resolution logic is needed here.

# ---------------------------------------------------------------------------
# Execution summary panel
# ---------------------------------------------------------------------------

output$cl_exec_summary_ui <- renderUI({
  st <- rv$exec_status

  # Always show the current input directory so the user knows which CSV
  # will be (or was) used — raw/ or a filter_sns_topN/ subdirectory.
  input_label <- if (!is.null(rv$cl_input_dir)) {
    tags$p(tags$b("Input: "),
           tags$code(basename(rv$cl_input_dir)),
           tags$br(),
           tags$small(class = "text-muted", rv$cl_input_dir))
  } else {
    tags$p(class = "text-muted", icon("exclamation-triangle"),
           " No project loaded.")
  }

  # Idle state — nothing has been run yet
  if (is.null(st)) {
    return(tagList(
      input_label,
      tags$p(class = "text-muted", icon("circle-o"), " No execution started yet.")
    ))
  }

  state_badge <- switch(st$state,
    running = tags$span(class = "label label-warning",
                        icon("spinner"), " Running\u2026"),
    done    = tags$span(class = "label label-success",
                        icon("check"),  " Finished"),
    stopped = tags$span(class = "label label-danger",
                        icon("stop"),   " Stopped"),
    tags$span(class = "label label-default", "Idle")
  )

  ok_badge   <- tags$span(class = "label label-success",
                           icon("check-circle"), " ", st$n_ok,   " succeeded")
  fail_badge <- tags$span(class = if (st$n_fail > 0) "label label-danger"
                                  else "label label-default",
                           icon("times-circle"), " ", st$n_fail, " failed")

  tagList(
    input_label,
    tags$hr(style = "margin:6px 0;"),
    tags$p(state_badge),
    tags$table(
      style = "width:100%; font-size:13px;",
      tags$tr(
        tags$td(tags$b("Total runs:")),
        tags$td(st$n_total)
      ),
      tags$tr(
        tags$td(tags$b("Succeeded:")),
        tags$td(ok_badge)
      ),
      tags$tr(
        tags$td(tags$b("Failed:")),
        tags$td(fail_badge)
      ),
      if (!is.null(st$current_run) && st$state == "running")
        tags$tr(
          tags$td(tags$b("Current:")),
          tags$td(tags$code(st$current_run))
        )
    )
  )
})

# ---------------------------------------------------------------------------
# Common parameter settings — live preview
# ---------------------------------------------------------------------------

output$cl_common_args_preview <- renderUI({
  txt <- trimws(input$cl_common_args %||% "")
  if (!nzchar(txt)) return(NULL)
  parsed <- parse_args_named(txt)
  if (!length(parsed)) return(NULL)
  items <- mapply(function(k, v) {
    tags$li(tags$code(k), if (!is.na(v)) paste0(" = ", v) else " (flag)")
  }, names(parsed), parsed, SIMPLIFY = FALSE)
  tagList(
    tags$p(class = "text-muted", tags$small(
      icon("info-circle"), " Will override: ",
      tags$ul(style = "margin:4px 0 0 0; padding-left:18px;", items)
    ))
  )
})

# ---------------------------------------------------------------------------
# Run queue management
# ---------------------------------------------------------------------------

# Add a single new run entry.
observeEvent(input$cl_add_run_btn, {
  validate(need(!is.null(rv$methods_df), "Methods not loaded yet."))
  rv$run_id_counter <- rv$run_id_counter + 1L
  rv$run_ids        <- c(rv$run_ids, rv$run_id_counter)
})

# Add one run per available method (Add All Methods).
observeEvent(input$cl_add_all_runs_btn, {
  validate(need(!is.null(rv$methods_df), "Methods not loaded yet."))
  n <- nrow(rv$methods_df)
  new_ids <- seq(rv$run_id_counter + 1L, rv$run_id_counter + n)
  rv$run_id_counter <- rv$run_id_counter + n
  rv$run_ids        <- c(rv$run_ids, new_ids)
  # Store the intended method for each newly added run so the UI can pre-select it.
  for (i in seq_len(n)) {
    local({
      rid    <- new_ids[i]
      method <- rv$methods_df$method_name[i]
      # Use session$sendCustomMessage is not available here; we store in rv
      # and let renderUI pick it up via rv$run_preset.
      rv$run_preset[[as.character(rid)]] <- method
    })
  }
})

# Clear all run entries.
# NOTE: run_id_counter is intentionally NOT reset — IDs must remain globally
# unique across all batches so that Shiny input widget names never collide
# with previously rendered (but now removed) widgets.
observeEvent(input$cl_clear_runs_btn, {
  rv$run_ids    <- integer(0)
  rv$run_preset <- list()
  rv$run_mode   <- list()
  output$cl_run_msg <- renderText("Run queue cleared.")
})

# Delete a single run entry when its × button is clicked.
# We watch rv$run_ids so the observer re-registers whenever the queue changes.
observe({
  req(rv$run_ids)
  lapply(rv$run_ids, function(id) {
    local({
      del_id  <- paste0("cl_del__",    id)
      mode_id <- paste0("cl_mode_toggle__", id)
      rid     <- id

      observeEvent(input[[del_id]], {
        rv$run_ids    <- rv$run_ids[rv$run_ids != rid]
        rv$run_preset <- rv$run_preset[names(rv$run_preset) != as.character(rid)]
        rv$run_mode   <- rv$run_mode[names(rv$run_mode)   != as.character(rid)]
      }, ignoreInit = TRUE, once = TRUE)

      # Mode toggle: flip between "simple" and "advanced"
      observeEvent(input[[mode_id]], {
        cur <- rv$run_mode[[as.character(rid)]] %||% "simple"
        rv$run_mode[[as.character(rid)]] <- if (cur == "simple") "advanced" else "simple"
      }, ignoreInit = TRUE)
    })
  })
})

# ---------------------------------------------------------------------------
# Render run queue UI
# ---------------------------------------------------------------------------

# Helper: compute the effective Parameters placeholder for one run.
# Applies current common settings on top of the method's default args, so the
# placeholder always reflects what will actually be used if the field is left blank.
cl_args_placeholder <- function(method_name, common_arg_text) {
  row_idx  <- which(rv$methods_df$method_name == method_name)[1]
  base     <- if (is.finite(row_idx) && nzchar(rv$methods_df$default_args[row_idx]))
                rv$methods_df$default_args[row_idx]
              else
                "--n_clusters 10"
  if (nzchar(trimws(common_arg_text %||% "")))
    apply_common_overrides(base, common_arg_text)
  else
    base
}

# ---------------------------------------------------------------------------
# Render run queue UI (each run rendered independently)
# ---------------------------------------------------------------------------

# Main container: only an empty placeholder; actual panels are created
# dynamically by the observe below.
output$cl_runs_ui <- renderUI({
  validate(
    need(!is.null(rv$methods_df), "Methods not yet loaded — check that methods.csv exists in the script folder."),
    need(length(rv$run_ids) > 0,  "No runs in queue. Click ‘Add Run’ or ‘Add All Methods’.")
  )
  
  # Generate a list of uiOutput placeholders, one per run.
  # Each placeholder will be filled by a dedicated renderUI.
  lapply(rv$run_ids, function(id) {
    uiOutput(paste0("run_panel_", id))
  })
})

# Dynamic observer: for each run ID, create a renderUI that depends on the
# algorithm selector, mode toggle, and common arguments. This ensures that
# switching algorithm or toggling mode instantly rebuilds the parameter
# section for that run only, without affecting others.
observe({
  req(rv$run_ids, rv$methods_df)
  
  # First, clear any orphaned outputs (e.g., after removing a run)
  # This is not strictly required but keeps the output list clean.
  current_ids <- as.character(rv$run_ids)
  all_outputs <- names(output)
  for (out in all_outputs) {
    if (grepl("^run_panel_", out)) {
      id <- sub("^run_panel_", "", out)
      if (!(id %in% current_ids)) {
        output[[out]] <- NULL
      }
    }
  }
  
  # Now create a renderUI for each active run ID.
  for (id in rv$run_ids) {
    local({
      rid <- id
      output[[paste0("run_panel_", rid)]] <- renderUI({
        # Reactive dependencies: algorithm selector, mode, common args, and the run's own data
        method_name <- input[[paste0("cl_method_", rid)]] %||%
          rv$run_preset[[as.character(rid)]] %||%
          rv$methods_df$method_name[1]
        run_name    <- input[[paste0("cl_runname_", rid)]] %||% ""
        cur_mode    <- rv$run_mode[[as.character(rid)]] %||% "simple"
        common_args <- input$cl_common_args %||% ""
        
        # Validate method name
        if (!(method_name %in% rv$methods_df$method_name)) {
          method_name <- rv$methods_df$method_name[1]
        }
        
        dataname_now <- trimws(rv$cl_dataname %||% "")
        runname_hint <- if (nzchar(dataname_now)) {
          paste0(method_name, "_", dataname_now)
        } else {
          paste0(method_name, "_run")
        }
        
        # Effective default args: method defaults merged with current common settings
        args_hint <- cl_args_placeholder(method_name, common_args)
        
        # Mode toggle button (the same ID as used in the delete observer)
        mode_btn <- actionButton(
          paste0("cl_mode_toggle__", rid),
          label = if (cur_mode == "simple") tagList(icon("code"), " Advanced")
          else                      tagList(icon("sliders"), " Simple"),
          class = "btn-xs btn-default",
          title = if (cur_mode == "simple") "Switch to raw CLI text input"
          else                      "Switch to guided parameter form"
        )
        
        # Parameter section (mode-dependent)
        param_section <- if (cur_mode == "simple") {
          kv_df <- parse_args_to_kv(args_hint)
          
          if (nrow(kv_df) == 0) {
            # No known parameters — single fallback text input
            tagList(
              tags$small(class = "text-muted",
                         "No default parameters found. Switch to Advanced to enter CLI args."),
              tags$div(class = "kv-extra-row",
                       textInput(paste0("cl_args_", rid), label = "",
                                 value       = isolate(input[[paste0("cl_args_", rid)]]) %||% "",
                                 placeholder = args_hint))
            )
          } else {
            # All parameters on one line using inline-flex divs
            kv_items <- lapply(seq_len(nrow(kv_df)), function(ki) {
              param_key   <- kv_df$key[ki]
              param_val   <- kv_df$value[ki]
              is_flag     <- kv_df$is_flag[ki]
              kv_input_id <- paste0("cl_kv__", rid, "__", param_key)
              
              # Value priority: user‑entered value (if any) else the hinted value
              user_val <- isolate(input[[kv_input_id]])
              
              input_widget <- if (is_flag) {
                tags$div(class = "kv-input checkbox",
                         checkboxInput(kv_input_id, label = NULL,
                                       value = user_val %||% TRUE))
              } else {
                default_num <- suppressWarnings(as.numeric(param_val))
                tags$div(class = "kv-input",
                         if (!is.na(default_num)) {
                           display_val <- if (!is.null(user_val)) user_val else default_num
                           numericInput(kv_input_id, label = NULL,
                                        value = display_val,
                                        step  = if (default_num == as.integer(default_num)) 1 else 0.01)
                         } else {
                           display_val <- if (!is.null(user_val) && nzchar(user_val)) user_val else param_val
                           textInput(kv_input_id, label = NULL,
                                     value       = display_val,
                                     placeholder = param_val)
                         }
                )
              }
              
              tags$div(class = "kv-param-row",
                       tags$span(class = "kv-label", paste0("--", param_key)),
                       input_widget
              )
            })
            
            tagList(
              tags$div(
                style = "background:#f9f9f9; border:1px solid #e3e3e3;
                         border-radius:4px; padding:6px 8px; margin-top:2px;",
                # All KV items inline on one line (wraps if too many)
                tags$div(style = "display:flex; flex-wrap:wrap; align-items:center;",
                         kv_items
                ),
                # Extra args for parameters not in the defaults
                tags$div(class = "kv-extra-row",
                         tags$small(class = "text-muted", "+ extra:"),
                         textInput(paste0("cl_kv_extra__", rid), label = NULL,
                                   value       = isolate(input[[paste0("cl_kv_extra__", rid)]]) %||% "",
                                   placeholder = "--key value …")
                )
              )
            )
          }
        } else {
          # Advanced mode: raw CLI text input
          textInput(paste0("cl_args_", rid), label = NULL,
                    value       = isolate(input[[paste0("cl_args_", rid)]]) %||% "",
                    placeholder = args_hint)
        }
        
        # WellPanel with the same layout as before
        wellPanel(
          style = "padding:8px 10px; margin-bottom:6px;",
          fluidRow(
            # Run index
            column(1, tags$div(style = "padding-top:28px;", tags$b(paste0("#", rid)))),
            # Algorithm (narrowed to 2 cols)
            column(2,
                   selectInput(paste0("cl_method_", rid), "Algorithm",
                               choices  = setNames(rv$methods_df$method_name, rv$methods_df$method_name),
                               selected = method_name)
            ),
            # Run name (narrowed to 2 cols, label without "optional")
            column(2,
                   textInput(paste0("cl_runname_", rid), "Run name",
                             value       = isolate(input[[paste0("cl_runname_", rid)]]) %||% "",
                             placeholder = runname_hint)
            ),
            # Parameters (widened to 6 cols)
            column(6,
                   tags$div(class = "params-header",
                            tags$span(class = "params-label", "Parameters"),
                            mode_btn
                   ),
                   param_section
            ),
            # Delete button
            column(1,
                   tags$div(style = "margin-top:25px;",
                            actionButton(paste0("cl_del__", rid), label = NULL,
                                         icon  = icon("times"),
                                         class = "btn-danger btn-sm",
                                         title = "Remove this run")
                   )
            )
          )
        )
      })
    })
  }
})

# The following two observes (placeholder updates) are no longer needed,
# because algorithm changes trigger a full rebuild of the run panel,
# which automatically sets the placeholder in the newly created inputs.
# They are removed to avoid redundant work.

# ---------------------------------------------------------------------------
# The remaining code (execution summary, common args preview, etc.) stays
# unchanged. The deletion and mode‑toggle observers (defined earlier) continue
# to work as they rely on the same input IDs.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Background worker function
# ---------------------------------------------------------------------------
# This function runs entirely in a separate R process (via callr::r_bg).
# It must be self-contained: no Shiny reactives, no rv, no session.
# Communication with the main session is through two files:
#   log_file    — plain-text log, one line per event, appended continuously
#   status_file — RDS containing a named list with current execution state
cl_worker <- function(runs, base_args, py, cfg_dir, input_dir, log_file, status_file,
                      timeout_per_run  = 3600L,
                      prior_succeeded  = character(0),
                      prior_failed     = character(0)) {

  sep <- strrep("-", 60)

  # Helper: append a timestamped line to the shared log file
  wlog <- function(msg) {
    line <- paste0("[", format(Sys.time(), "%H:%M:%S"), "] ", msg, "\n")
    cat(line, file = log_file, append = TRUE)
  }

  # Helper: write current status to the shared RDS file.
  # succeeded_runs / failed_runs accumulate across ALL batches: we always
  # union the current batch's results with the prior runs passed in at startup.
  wstatus <- function(state, n_ok, n_fail, n_total,
                      current_run     = NULL,
                      succeeded_runs  = character(0),
                      failed_runs     = character(0)) {
    saveRDS(list(state          = state,
                 n_ok           = n_ok,
                 n_fail         = n_fail,
                 n_total        = n_total,
                 current_run    = current_run,
                 succeeded_runs = unique(c(prior_succeeded, succeeded_runs)),
                 failed_runs    = unique(c(prior_failed,    failed_runs))),
            status_file)
  }

  # Helper: run one Python script with cfg_dir as the working directory.
  # Uses processx::run() instead of system2() so that:
  #   (a) a hard timeout kills the subprocess if it hangs (no more infinite blocks),
  #   (b) stdout and stderr are captured separately and streamed to the log file,
  #   (c) the working directory is set to cfg_dir for relative imports.
  # Returns list(ok, code, msg).
  run_py <- function(script, args, timeout = timeout_per_run) {
    if (!file.exists(script))
      return(list(ok = FALSE, code = NA_integer_,
                  msg = paste("Script not found:", script)))

    result <- tryCatch(
      processx::run(
        command         = py,
        args            = c(script, args),
        wd              = cfg_dir,
        timeout         = timeout,   # seconds; kills process on expiry
        stdout          = "|",       # capture stdout
        stderr          = "|",       # capture stderr separately
        error_on_status = FALSE      # don't throw on non-zero exit
      ),
      error = function(e) {
        # processx throws a TIMEOUT error condition when the limit is exceeded
        msg <- conditionMessage(e)
        list(status  = -1L,
             stdout  = "",
             stderr  = msg,
             timeout = grepl("timed? ?out|timeout", msg, ignore.case = TRUE))
      }
    )

    timed_out <- isTRUE(result$timeout)
    status    <- result$status %||% 999L
    combined  <- trimws(paste(
      result$stdout %||% "",
      result$stderr %||% "",
      sep = "\n"
    ))

    if (timed_out) {
      return(list(ok   = FALSE,
                  code = -1L,
                  msg  = paste0("TIMEOUT after ", timeout, "s — process killed.\n", combined)))
    }

    list(ok   = (status == 0L),
         code = status,
         msg  = combined)
  }

  n_total        <- length(runs)
  n_ok           <- 0L
  n_fail         <- 0L
  succeeded_runs <- character(0)
  failed_runs    <- character(0)

  wstatus("running", n_ok, n_fail, n_total)

  # Stage 1: init.py
  wlog(sep)
  wlog("Stage 1/3 — init.py")
  init_res <- run_py(file.path(cfg_dir, "init.py"), base_args)
  if (isTRUE(init_res$ok)) {
    wlog("  init.py: OK")
  } else {
    wlog(paste0("  init.py: FAILED (exit code ", init_res$code, ") — continuing"))
    if (nzchar(init_res$msg)) wlog(paste0("  ", init_res$msg))
  }

  # Stage 2: per-method scripts
  wlog(sep)
  wlog(paste0("Stage 2/3 — clustering runs (", n_total, " queued)"))

  for (i in seq_along(runs)) {
    r <- runs[[i]]
    wstatus("running", n_ok, n_fail, n_total,
            current_run    = paste0("#", r$id, " ", r$method_name),
            succeeded_runs = succeeded_runs,
            failed_runs    = failed_runs)

    wlog(paste0("  [", i, "/", n_total, "] Run #", r$id,
                " | algorithm: ", r$method_name,
                " | runname: ",   r$run_name))
    if (nzchar(r$common_applied))
      wlog(paste0("    args (common applied): ", r$effective_args))
    else
      wlog(paste0("    args: ", r$effective_args))

    run_args <- c(base_args, "--runname", r$run_name,
                  strsplit(trimws(r$effective_args), "\\s+")[[1]])
    res <- run_py(r$script_path, run_args)

    if (isTRUE(res$ok)) {
      n_ok <- n_ok + 1L
      wlog(paste0("    \u2713 OK  (succeeded: ", n_ok, ", failed: ", n_fail, ")"))

      # Python scripts write run output to input_dir/Clustering_Results/<run_name>.
      rundir_expected <- file.path(input_dir, "Clustering_Results", r$run_name)
      wait_secs <- 0
      while (!dir.exists(rundir_expected) && wait_secs < 10) {
        Sys.sleep(0.5)
        wait_secs <- wait_secs + 0.5
      }
      if (dir.exists(rundir_expected)) {
        succeeded_runs <- c(succeeded_runs, r$run_name)
      } else {
        wlog(paste0("    WARNING: run directory not found after 10s: ", rundir_expected))
        n_ok   <- n_ok - 1L
        n_fail <- n_fail + 1L
        failed_runs <- c(failed_runs, r$run_name)
      }
    } else {
      n_fail      <- n_fail + 1L
      failed_runs <- c(failed_runs, r$run_name)
      wlog(paste0("    \u2717 FAILED (exit code ", res$code,
                  ")  (succeeded: ", n_ok, ", failed: ", n_fail, ")"))
      if (nzchar(res$msg)) wlog(paste0("    ", res$msg))
    }
    # Write updated run lists after every step so Evaluation can react in real time
    wstatus("running", n_ok, n_fail, n_total,
            succeeded_runs = succeeded_runs,
            failed_runs    = failed_runs)
  }

  # Stage 3: merge labels.csv files → merged_vectors.csv  (pure R, no Python)
  # Each succeeded run's calculate_metrics.py writes <rundir>/labels.csv with
  # columns x, y, label.  Here we read every run's labels.csv, keep only the
  # label column (renamed to the run name), and join them by pixel order into a
  # single wide-format CSV saved as <input_dir>/merged_vectors.csv.
  # This replaces the former post.py / trial_N.npy approach entirely.
  wlog(sep)
  wlog("Stage 3/3 — merging labels.csv files (R)")
  tryCatch({
    # Run directories live in input_dir/Clustering_Results/<run_name>/
    cl_results_dir <- file.path(input_dir, "Clustering_Results")
    subdirs        <- list.dirs(cl_results_dir, full.names = TRUE, recursive = FALSE)
    label_files    <- Filter(function(d) {
      file.exists(file.path(d, "labels.csv"))
    }, subdirs)

    if (length(label_files) == 0L) {
      wlog("  No labels.csv files found — skipping merge.")
    } else {
      dfs <- lapply(label_files, function(d) {
        df <- read.csv(file.path(d, "labels.csv"),
                       stringsAsFactors = FALSE, check.names = FALSE)
        colnames(df) <- tolower(trimws(colnames(df)))
        df
      })

      base_xy <- dfs[[1]][, c("x", "y"), drop = FALSE]

      label_cols <- lapply(seq_along(dfs), function(i) {
        run_col      <- dfs[[i]][["label"]]
        run_name_col <- basename(label_files[[i]])
        setNames(data.frame(run_col, stringsAsFactors = FALSE), run_name_col)
      })

      merged  <- cbind(base_xy, do.call(cbind, label_cols))
      out_csv <- file.path(cl_results_dir, "merged_vectors.csv")
      write.csv(merged, out_csv, row.names = FALSE, quote = FALSE)
      wlog(paste0("  Merged ", length(label_files), " run(s) → ", out_csv))
    }
  }, error = function(e) {
    wlog(paste0("  Merge FAILED: ", conditionMessage(e)))
  })

  wlog(sep)
  wlog(paste0("All runs finished — ", n_ok, " succeeded, ", n_fail, " failed."))
  wstatus("done", n_ok, n_fail, n_total,
          succeeded_runs = succeeded_runs,
          failed_runs    = failed_runs)
}

# ---------------------------------------------------------------------------
# Execute pipeline — launches background worker via callr::r_bg()
# ---------------------------------------------------------------------------

observeEvent(input$cl_exec_btn, {
  validate(
    need(!is.null(rv$cl_input_file), "No input CSV found. Please load a project in the Data Upload tab."),
    need(!is.null(rv$methods_df),    "Methods not loaded. Check that methods.csv exists in the script folder."),
    need(length(rv$run_ids) > 0,     "Add at least one run before executing.")
  )

  # Kill any previously running background process
  if (!is.null(rv$bg_process) && rv$bg_process$is_alive())
    rv$bg_process$kill()

  input_dir       <- rv$cl_input_dir
  cfg_dir         <- cl_script_dir()
  py              <- cl_python()
  dataname        <- rv$cl_dataname
  common_args     <- trimws(input$cl_common_args %||% "")
  timeout_per_run <- max(60L, as.integer(input$cl_timeout %||% 3600L))
  n_total         <- length(rv$run_ids)

  validate(
    need(dir.exists(input_dir), paste0("Input directory not found: ", input_dir)),
    need(dir.exists(cfg_dir),   paste0("Script folder not found: ",   cfg_dir)),
    need(nzchar(py),            "Python interpreter path is empty.")
  )

  base_args <- c("--input_dir", input_dir,
                 "--config_dir", cfg_dir,
                 "--dataname",   dataname)

  # Build a serialisable list of run descriptors (no reactives, no input$*)
  runs <- lapply(seq_along(rv$run_ids), function(i) {
    id             <- rv$run_ids[i]
    method_name    <- input[[paste0("cl_method_",  id)]]
    run_name_input <- trimws(input[[paste0("cl_runname_", id)]] %||% "")

    row_idx <- which(rv$methods_df$method_name == method_name)[1]
    if (!is.finite(row_idx)) return(NULL)

    default_args <- rv$methods_df$default_args[row_idx]
    cur_mode     <- rv$run_mode[[as.character(id)]] %||% "simple"

    # Collect the user-supplied argument text depending on mode
    arg_text_raw <- if (cur_mode == "advanced") {
      # Advanced mode: read the raw text input directly
      trimws(input[[paste0("cl_args_", id)]] %||% "")
    } else {
      # Simple mode: reconstruct CLI string from KV inputs
      kv_df <- parse_args_to_kv(
        cl_args_placeholder(method_name, common_args)
      )
      kv_parts <- character(0)
      if (nrow(kv_df) > 0) {
        kv_parts <- mapply(function(k, v, flag) {
          kv_id  <- paste0("cl_kv__", id, "__", k)
          cur_v  <- input[[kv_id]]
          if (flag) {
            # Checkbox: include flag only if checked
            if (isTRUE(cur_v)) paste0("--", k) else ""
          } else {
            val <- if (!is.null(cur_v) && nzchar(as.character(cur_v)))
              as.character(cur_v)
            else
              v
            paste0("--", k, " ", val)
          }
        }, kv_df$key, kv_df$value, kv_df$is_flag,
        SIMPLIFY = TRUE, USE.NAMES = FALSE)
        kv_parts <- kv_parts[nzchar(kv_parts)]
      }
      # Append any extra args the user typed in the extra field
      extra <- trimws(input[[paste0("cl_kv_extra__", id)]] %||% "")
      paste(c(kv_parts, if (nzchar(extra)) extra else NULL), collapse = " ")
    }

    # Apply priority: method defaults < common settings < per-run overrides
    effective_args <- if (nzchar(common_args))
                        apply_common_overrides(default_args, common_args)
                      else default_args
    if (nzchar(arg_text_raw))
      effective_args <- apply_common_overrides(effective_args, arg_text_raw)

    list(
      id             = id,
      method_name    = method_name,
      run_name       = if (nzchar(run_name_input)) run_name_input
                       else paste0(method_name, "_", dataname),
      script_path    = file.path(cfg_dir, rv$methods_df$script_name[row_idx]),
      effective_args = effective_args,
      common_applied = common_args
    )
  })
  # Remove NULLs (methods not found)
  runs <- Filter(Negate(is.null), runs)

  # Shared communication files in a per-session temp directory
  tmp_dir     <- file.path(tempdir(), paste0("smcp_exec_", as.integer(Sys.time())))
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  log_file    <- file.path(tmp_dir, "run.log")
  status_file <- file.path(tmp_dir, "status.RDS")
  file.create(log_file)

  # Initialise reactive state for this batch.
  # Append a separator to the existing log rather than wiping it, so the user
  # can see the history of all batches in the same session.
  sep_line <- paste0(strrep("─", 50), " batch ", format(Sys.time(), "%H:%M:%S"), " ")
  rv$run_logs       <- c(rv$run_logs %||% character(0), sep_line)
  rv$bg_log_file    <- log_file
  rv$bg_status_file <- status_file
  rv$bg_log_pos     <- 0L
  # Preserve succeeded_runs/failed_runs from previous batches so Evaluation
  # does not lose already-computed runs when a new batch starts.
  prev_succeeded <- rv$exec_status$succeeded_runs %||% character(0)
  prev_failed    <- rv$exec_status$failed_runs    %||% character(0)
  rv$exec_status <- list(
    state          = "running",
    n_total        = n_total,
    n_ok           = 0L,
    n_fail         = 0L,
    current_run    = NULL,
    succeeded_runs = prev_succeeded,
    failed_runs    = prev_failed
  )

  # Launch the worker in a background R process.
  # callr::r_bg() returns immediately; the worker runs concurrently.
  rv$bg_process <- callr::r_bg(
    func = cl_worker,
    args = list(runs            = runs,
                base_args       = base_args,
                py              = py,
                cfg_dir         = cfg_dir,
                input_dir       = input_dir,
                log_file        = log_file,
                status_file     = status_file,
                timeout_per_run = timeout_per_run,
                prior_succeeded = prev_succeeded,
                prior_failed    = prev_failed),
    supervise = TRUE   # kill worker if the main R process exits
  )
})

# ---------------------------------------------------------------------------
# Stop button — kill the background worker
# ---------------------------------------------------------------------------

observeEvent(input$cl_stop_btn, {
  if (!is.null(rv$bg_process) && rv$bg_process$is_alive()) {
    rv$bg_process$kill()
    # Append a stop notice to the log
    if (!is.null(rv$bg_log_file) && file.exists(rv$bg_log_file))
      cat(paste0("[", format(Sys.time(), "%H:%M:%S"),
                 "] *** Execution stopped by user ***\n"),
          file = rv$bg_log_file, append = TRUE)
    rv$exec_status$state <- "stopped"
  }
})

# ---------------------------------------------------------------------------
# Polling observer — reads log and status files every 500 ms
# ---------------------------------------------------------------------------

cl_poll_timer <- reactiveTimer(500)

observe({
  cl_poll_timer()  # take a dependency on the 500 ms tick

  log_file    <- rv$bg_log_file
  status_file <- rv$bg_status_file

  # Only poll when there is an active or recently finished execution
  if (is.null(log_file) || !file.exists(log_file)) return()

  # ── Read new log lines since the last poll ──────────────────────────────
  # We track the byte offset so we only read newly appended content,
  # avoiding re-reading the entire file on every tick.
  con      <- file(log_file, open = "rb")
  seek(con, rv$bg_log_pos)
  raw_new  <- readBin(con, what = "raw", n = 1e6)
  rv$bg_log_pos <- seek(con)   # save new position before closing
  close(con)

  if (length(raw_new) > 0) {
    new_text <- rawToChar(raw_new)
    new_lines <- strsplit(new_text, "\n")[[1]]
    new_lines <- new_lines[nzchar(new_lines)]
    if (length(new_lines) > 0) {
      rv$run_logs <- c(rv$run_logs, new_lines)
      output$cl_run_msg <- renderText(paste(rv$run_logs, collapse = "\n"))
    }
  }

  # ── Read status file ────────────────────────────────────────────────────
  if (file.exists(status_file)) {
    st <- tryCatch(readRDS(status_file), error = function(e) NULL)
    if (!is.null(st)) rv$exec_status <- st
  }

  # ── Check if the worker process has exited ──────────────────────────────
  proc <- rv$bg_process
  if (!is.null(proc) && !proc$is_alive()) {
    # Do one final read to capture any lines written just before exit
    con     <- file(log_file, open = "rb")
    seek(con, rv$bg_log_pos)
    raw_rem <- readBin(con, what = "raw", n = 1e6)
    rv$bg_log_pos <- seek(con)
    close(con)
    if (length(raw_rem) > 0) {
      rem_lines <- strsplit(rawToChar(raw_rem), "\n")[[1]]
      rem_lines <- rem_lines[nzchar(rem_lines)]
      if (length(rem_lines) > 0) {
        rv$run_logs <- c(rv$run_logs, rem_lines)
        output$cl_run_msg <- renderText(paste(rv$run_logs, collapse = "\n"))
      }
    }
    # Mark as done if the status file did not already say so
    if (!is.null(rv$exec_status) &&
        rv$exec_status$state %in% c("running")) {
      rv$exec_status$state <- "done"
    }
    rv$bg_process <- NULL   # clear handle so polling stops
  }
})
