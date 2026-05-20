tabItem(tabName = "preprocess",

  fluidRow(
    column(12,
      h2("Preprocessing"),
      p("Apply an optional ion-level quality filter before clustering. Spatial Noise Scores (SNS)
        are computed automatically as soon as a project is loaded — no manual step required."),
      div(class = "info-step",
        icon("arrow-circle-right"), tags$b(" Prerequisite:"),
        " Complete the ", tags$b("Data Upload"), " step first. Score computation
        starts automatically and its status is shown in the panel below."
      )
    )
  ),

  # ── Row 1: Score Status + SNS Filter — flex so both boxes are equal height ──
  tags$div(
    style = "display:flex; align-items:stretch; gap:0; margin-bottom:20px;",

    # Step 1 — Quality Score Status (width ~4/12)
    tags$div(style = "flex:4; padding:0 10px;",
      box(title = "Spatial Noise Score Status", width = NULL,
          status = "primary", solidHeader = TRUE,
        p("The Spatial Noise Score (SNS) is computed automatically when data is
          loaded. Cached scores are reused if already present in the project folder."),
        # Fixed-height area so the box does not shrink before scores are ready
        tags$div(
          style = "min-height:80px;",
          verbatimTextOutput("pp_score_msg")
        ),
        uiOutput("pp_sns_range_ui")
      )
    ),

    # Step 2 — SNS Filter & Apply (width ~8/12)
    tags$div(style = "flex:8; padding:0 10px;",
      box(title = "SNS Filter Setup & Apply", width = NULL,
          status = "warning", solidHeader = TRUE,
        p("Removes ions with high Spatial Noise Score — ions whose intensities are spatially
          incoherent. Ions with SNS score ", tags$b("\u2264 threshold"), " are ", tags$b("kept."),
          " Click ", tags$b("Apply"), " to confirm the threshold and write the filtered CSV
          to the project folder."),
        fluidRow(
          column(3,
            shinyjs::disabled(
              checkboxInput("pp_pas_enable", "Enable SNS filter", value = TRUE)
            )
          ),
          column(3,
            shinyjs::disabled(
              selectInput("pp_pas_mode", "Set threshold by:",
                          choices  = c("Score (SNS)" = "score", "Top N%" = "rank"),
                          selected = "rank")
            )
          ),
          column(3,
            shinyjs::disabled(
              numericInput("pp_pas_value", "Threshold value (Top N%)",
                           value = 20, min = 0, max = 100, step = 0.1)
            )
          ),
          column(3,
            br(),
            shinyjs::disabled(
              actionButton("pp_pas_apply_btn", "Apply",
                           icon = icon("check"), class = "btn-warning btn-block")
            ),
            br(),
            uiOutput("pp_pas_applied_badge")
          )
        )
      )
    )
  ),

  # ── Row 2: SNS distribution plot ────────────────────────────────────────────
  fluidRow(
    box(title = "Spatial Noise Score (SNS) Distribution", width = 12, status = "info",
      p("Each point is one ion. The red dashed lines mark the applied threshold.
        Ions to the left of the vertical line are kept."),
      plotOutput("pp_pas_dist_plot", height = "280px")
    )
  ),

  # ── Row 3: Ion maps near threshold ──────────────────────────────────────────
  fluidRow(
    box(title = "Ion Maps Near SNS Threshold (10 closest ions)", width = 12, status = "info",
      p("Inspect the spatial patterns of ions right at the SNS threshold to help calibrate it."),
      plotOutput("pp_pas_ion_plot", height = "420px")
    )
  )

) # tabItem
