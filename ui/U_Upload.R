tabItem(tabName = "upload",

  fluidRow(
    column(12,
      h2("Data Upload"),
      p("Upload your peak intensity matrix (CSV) to begin. The platform will automatically
        parse coordinates and ion columns. A project workspace will be created for you.")
    )
  ),

  # ── Row 1: Upload / Example / Summary — equal-height boxes ─────────────────
  # All three boxes are wrapped in a flex row so they stretch to the same height
  # regardless of content. Data Summary has a fixed min-height so it does not
  # collapse before data is loaded.
  tags$div(
    style = "display:flex; align-items:stretch; gap:0; margin-bottom:20px;",

    # Upload box (width ~5/12)
    tags$div(style = "flex:5; padding:0 10px;",
      box(title = "Upload Your Data", width = NULL,
          status = "primary", solidHeader = TRUE,
        fileInput("upload_file", "Select a peak intensity matrix (.csv)",
                  accept = ".csv",
                  placeholder = "No file selected"),
        textInput("upload_project_name", "Project name",
                  placeholder = "Auto-filled from filename — edit if desired"),
        div(class = "tip-box",
          icon("info-circle"), " The project name is used to name the output folder.
          It is auto-generated from your filename but can be changed."
        ),
        actionButton("upload_init_btn", "Initialize Project",
                     icon = icon("play"), class = "btn-primary btn-block"),
        br(),
        verbatimTextOutput("upload_init_msg")
      )
    ),

    # Example data box (width ~4/12)
    tags$div(style = "flex:4; padding:0 10px;",
      box(title = "Or Use Example Data", width = NULL,
          status = "success", solidHeader = TRUE,
        p("No data on hand? Load the built-in example dataset to explore the platform."),
        actionButton("upload_use_example", "Load Example Data",
                     icon = icon("flask"), class = "btn-success btn-block"),
        br(), br(),
        p(tags$b("Example dataset:"), " A spatial metabolomics peak table from mouse brain tissue
          (positive ion mode). Contains 22792 pixels and 2989 ion features.")
      )
    ),

    # Data Summary box (width ~3/12) — fixed min-height so it does not jump on load
    tags$div(style = "flex:3; padding:0 10px;",
      box(title = "Data Summary", width = NULL,
          status = "info", solidHeader = TRUE,
        tags$div(
          style = "min-height:160px;",
          uiOutput("upload_summary_ui")
        )
      )
    )
  ),

  # ── Row 2: Ion Spatial Distribution Preview ─────────────────────────────────
  fluidRow(
    box(title = "Ion Spatial Distribution Preview", width = 12,
        status = "primary",
      p("Select any ion to visualize its spatial intensity distribution across the tissue.
        This is useful for a quick sanity check of your data."),
      column(4,
        selectizeInput("upload_ion_select",
                       "Select an ion (m/z) to visualize:",
                       choices  = NULL,
                       selected = NULL,
                       options  = list(maxOptions = 5000))
      ),
      column(8,
        plotOutput("upload_ion_plot", height = "420px")
      )
    )
  )

) # tabItem
