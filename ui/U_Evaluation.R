tabItem(tabName = "evaluation",

  fluidRow(
    column(12,
      h2("Evaluation"),
      p("Compare clustering performance across completed runs. Metrics are computed
  automatically as each run finishes. Use the panels below to explore
  per-metric rankings, the PAS vs median ETA\u00b2 trade-off, spatial cluster maps,
  and cross-run similarity."),
      div(class = "info-step",
        icon("arrow-circle-right"), tags$b(" Prerequisite:"),
        " Complete at least one clustering run. Completed runs and their metrics
        will appear in the panel below automatically as each run finishes."
      )
    )
  ),

  # ── Row 1: Run list + Spatial map — flex so both boxes are equal height ─────
  tags$div(
    style = "display:flex; align-items:stretch; gap:0; margin-bottom:20px;",

    # Run list — fixed width so Browse path display cannot stretch the panel
    tags$div(style = "flex:0 0 340px; width:340px; min-width:0; padding:0 10px;",
      box(title = "Completed Runs", width = NULL,
          status = "primary", solidHeader = TRUE,
        p("Runs appear here automatically as they succeed. Click ",
          tags$b("\u201cShow Result\u201d"), " to display the spatial map and metrics
          for that run. Use the ", tags$b("\u2715"), " button to hide a run from all
          panels (files on disk are not deleted)."),
        br(),
        # Scrollable run list — prevents the box from growing unboundedly
        # when many runs are present
        div(
          style = "max-height:420px; overflow-y:auto; overflow-x:hidden; padding-right:4px;",
          uiOutput("ev_runs_ui")
        ),
        br(),

        # ── Add result from external directory ──────────────────────────────
        tags$hr(style = "margin:8px 0;"),
        tags$p(tags$b("Add result from directory"),
               tags$br(),
               tags$small(class = "text-muted",
                 "Select a run directory that contains ",
                 tags$code("labels.csv"),
                 ". If ", tags$code("metrics.csv"),
                 " is absent you will be asked whether to compute it ",
                 "(requires the matching ", tags$code(".h5ad"),
                 " file in the same parent folder)."
               )),
        # Row: folder picker button + selected path display + Add button
        tags$div(
          style = "display:flex; align-items:center; gap:6px; flex-wrap:wrap;
                   margin-bottom:4px;",
          shinyDirButton(
            id    = "ev_dir_picker",
            label = "Browse\u2026",
            title = "Select a run directory",
            icon  = icon("folder-open"),
            class = "btn-default btn-sm"
          ),
          tags$div(
            style = "flex:1; min-width:0; overflow:hidden;",
            verbatimTextOutput("ev_dir_picker_display")
          ),
          actionButton("ev_add_dir_btn", "Add",
                       icon  = icon("plus"),
                       class = "btn-info btn-sm")
        ),
        uiOutput("ev_add_dir_msg_ui"),
        br(),
        verbatimTextOutput("ev_msg")
      )
    ),

    # Spatial clustering map (width ~8/12) — capped height to avoid oversized plot
    tags$div(style = "flex:8; padding:0 10px;",
      box(title = "Spatial Clustering Map", width = NULL,
          status = "info", solidHeader = TRUE,
        h5(textOutput("ev_current_run_title")),
      div(class = "tip-box",
        icon("info-circle"),
        tags$b("PAS"), " ↓ lower is better. ",
        tags$b("Median ETA²"), " ↑ higher is better.",
        tags$br(),
        "Drag the sliders below to adjust the cutoff thresholds (range 0–1)."
      ),
        # max-height caps the plot so it never dominates the page
        tags$div(
          style = "max-height:480px; overflow:hidden;",
          plotOutput("ev_spatial_plot", height = "460px")
        )
      )
    )
  ),

  # ── Row 2: Per-metric bar charts ───────────────────────────────────────────
  fluidRow(
    box(title = "Per-Metric Rankings", width = 12,
        status = "success", solidHeader = TRUE,
      p("Each panel shows all runs ranked from best to worst for one metric.
        The currently selected run is highlighted in ",
        tags$span(style = "color:#d7301f; font-weight:bold;", "red"), "."),
      div(class = "tip-box",
        icon("info-circle"),
        tags$b(" Metric directions: "),
        "PAS, Memory, Time \u2014 lower is better (\u2193).  ",
        "Median ETA\u00b2 \u2014 higher is better (\u2191)."
      ),
      plotOutput("ev_metrics_compare_plot", height = "600px")
    )
  ),

  # ── Row 3: Scatter plot + NMI heatmap ─────────────────────────────────────
  fluidRow(

    box(title = "PAS vs Median ETA\u00b2 Trade-off", width = 6,
        status = "warning", solidHeader = TRUE,
      p("Each point is one run. Runs in the shaded quadrant pass both cutoffs",
        " and are highlighted as kept."),
      div(class = "tip-box",
        icon("info-circle"),
        tags$b("PAS"), " ↓ lower is better. ",
        tags$b("Median ETA²"), " ↑ higher is better.",
        tags$br(),
        "Drag the sliders below to adjust the cutoff thresholds (range 0–1)."
      ),
      # Dynamic sliders rendered server-side so defaults track actual data range
      uiOutput("ev_scatter_controls_ui"),
      plotOutput("ev_scatter_plot", height = "340px")
    ),

    box(title = "Run Similarity Heatmap (NMI)", width = 6,
        status = "danger", solidHeader = TRUE,
      p("Pairwise Normalised Mutual Information (NMI) between all runs\u2019
        cluster-label vectors. NMI\u00a0=\u00a01: identical; NMI\u00a0=\u00a00: no shared structure."),
      div(class = "tip-box",
        icon("info-circle"),
        " Requires at least 2 completed runs with ", tags$code("labels.csv"), "."
      ),
      plotOutput("ev_nmi_heatmap", height = "420px")
    )
  ),

  # ── Row 4: Downloads ───────────────────────────────────────────────────────
  fluidRow(
    box(title = "Downloads", width = 12,
        status = "warning", solidHeader = TRUE,
      fluidRow(
        column(4,
          p(tags$b("All runs metrics table"),
            " \u2014 wide-format CSV with every run and all metrics."),
          downloadButton("ev_dl_all_metrics_btn",
                         "Download All Runs Metrics (CSV)",
                         class = "btn-info btn-block")
        ),
        column(4,
          p(tags$b("Combined labels table"),
            " \u2014 X, Y coordinates plus one label column per run."),
          downloadButton("ev_dl_labels_btn",
                         "Download Combined Labels (CSV)",
                         class = "btn-warning btn-block")
        ),
        column(4,
          p(tags$b("Full PDF report"),
            " \u2014 spatial maps for all runs, per-metric bar charts,
            PAS vs median ETA\u00b2 scatter, and NMI heatmap, all on one document."),
          downloadButton("ev_dl_report_btn",
                         "Download Full Report (PDF)",
                         class = "btn-success btn-block")
        )
      )
    )
  )

) # tabItem
