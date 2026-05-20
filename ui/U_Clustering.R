tabItem(tabName = "clustering",

  fluidRow(
    column(12,
           h2("Clustering"),
           p("Configure one or more clustering runs and execute them sequentially.
  Input data is taken from the active project loaded in the ",
             tags$b("Data Upload"), " tab."),
           div(class = "info-step",
               icon("arrow-circle-right"), tags$b(" Prerequisite:"),
               " Complete ", tags$b("Data Upload"), " first, and optionally ",
               tags$b("Preprocessing"), ". Available clustering methods are loaded
  automatically from the script folder."
           )
    )
  ),

  fluidRow(
    # --- Step 1: Run controls (single-column button stack) ---
    box(title = "Run Controls", width = 3,
        status = "success", solidHeader = TRUE,
        p("Add runs to the queue, configure them below, and execute them sequentially."),
      actionButton("cl_add_run_btn", "Add Run",
                   icon = icon("plus"), class = "btn-default btn-block"),
      br(),
      actionButton("cl_add_all_runs_btn", "Add All Methods",
                   icon = icon("list-ul"), class = "btn-info btn-block"),
      br(),
      actionButton("cl_exec_btn", "Execute All Runs",
                   icon = icon("play"), class = "btn-success btn-block"),
      br(),
      actionButton("cl_stop_btn", "Stop Execution",
                   icon = icon("stop"), class = "btn-warning btn-block"),
      br(),
      actionButton("cl_clear_runs_btn", "Clear All Runs",
                   icon = icon("trash"), class = "btn-danger btn-block"),
      br(),
      uiOutput("cl_methods_summary")
    ),

    # --- Step 2: Common parameter settings ---
    box(title = "Shared Parameter Settings", width = 5,
        status = "warning", solidHeader = TRUE,
      p("Set shared parameter values that apply to all queued runs."),
      div(class = "tip-box",
        icon("info-circle"),
        " Parameter priority (low \u2192 high): ",
        tags$b("method defaults"),
        " \u2192 ", tags$b("common settings (here)"),
        " \u2192 ", tags$b("per-run Parameters field"), ".",
        tags$br(),
        " Use standard CLI format: ",
        tags$code("--n_clusters 20 --k_neighbors 15"), ".",
        tags$br(),
        " Matching argument keys are replaced; unrecognised keys are appended."
      ),
      textInput("cl_common_args", NULL,
                value       = "",
                placeholder = "e.g. --n_clusters 20  (leave blank to skip)"),
      uiOutput("cl_common_args_preview"),
      tags$hr(style = "margin: 8px 0;"),
      numericInput("cl_timeout", "Per-run timeout (seconds)",
                   value = 3600, min = 60, max = 86400, step = 60),
      tags$small(class = "text-muted",
        icon("clock-o"),
        " If a script hangs beyond this limit it will be killed and marked as failed."
      )
    ),

    # --- Execution summary ---
    box(title = "Execution Summary", width = 4,
        status = "info", solidHeader = TRUE,
      p("Live status of the current or most recent execution."),
      uiOutput("cl_exec_summary_ui")
    )
  ),

  fluidRow(
    box(title = "Run Queue", width = 12, status = "primary",
      p("Each row is one run. Select an algorithm, give the run a name
        (auto-filled from method + project name if left blank), and adjust
        parameters. The ", tags$b("Parameters"), " field shows the effective
        defaults (method defaults merged with common settings) as placeholder
        text — type to override, or leave blank to use them."),
      div(class = "tip-box",
        icon("info-circle"),
        " Parameters are passed directly as command-line arguments to the
        Python script. Example: ", tags$code("--n_clusters 10 --k_neighbors 15"),
        ". Per-run values take the highest priority, overriding both common
        settings and method defaults."
      ),
      uiOutput("cl_runs_ui")
    )
  ),

  fluidRow(
    box(title = "Execution Log", width = 12, status = "info",
      p("Detailed timestamped log of the current execution."),
      verbatimTextOutput("cl_run_msg")
    )
  )

) # tabItem
