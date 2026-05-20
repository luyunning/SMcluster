tabItem(tabName = "tutorial",

  fluidRow(
    column(12,
      h2("Welcome to the Spatial Metabolomics Clustering Platform"),
      p("This platform provides an end-to-end workflow for preprocessing spatial
        metabolomics data and benchmarking a wide range of spatial clustering
        algorithms. Follow the tabs from left to right to go from raw data to
        evaluated results.")
    )
  ),

  # ── What does this platform do? ────────────────────────────────────────────
  fluidRow(
    box(title = "What does this platform do?", width = 12,
        status = "primary", solidHeader = TRUE,
      p("The platform covers four major steps:"),
      tags$ol(
        tags$li(
          tags$b("Data Upload:"),
          " Upload a peak intensity matrix (CSV). The platform automatically
          parses pixel coordinates and ion columns, initialises a project
          directory, and displays a basic data summary."
        ),
        tags$li(
          tags$b("Preprocessing:"),
          " An optional ion-level quality filter based on the ",
          tags$b("Spatial Noise Score (SNS)"), " is provided. SNS measures
          spatial incoherence: ions with high SNS values have intensity
          patterns that are spatially random and are candidates for removal.
          Scores are computed automatically when data is loaded."
        ),
        tags$li(
          tags$b("Clustering Run:"),
          " Select one or more algorithms from the method library, configure
          parameters, and execute them sequentially. Each run produces a
          labelled output file and a spatial map. A ",
          tags$b("Common Parameter Settings"), " panel lets you apply shared
          parameter values across all runs without editing each one individually."
        ),
        tags$li(
          tags$b("Result Evaluation:"),
          " Compare clustering quality across all completed runs using PAS,
          median ETA\u00b2, memory, and runtime metrics. Download individual
          results, a combined metrics table, or a combined labels table."
        )
      )
    )
  ),

  # ── Input format + Supported methods ───────────────────────────────────────
  fluidRow(
    box(title = "Input File Format", width = 5,
        status = "info", solidHeader = TRUE,
      p("The input is a ", tags$b("CSV file"), " representing a peak intensity matrix:"),
      tags$ul(
        tags$li(
          "The ", tags$b("first column"), " must be named ", tags$code("X"),
          " (horizontal pixel coordinate)."
        ),
        tags$li(
          "The ", tags$b("second column"), " must be named ", tags$code("Y"),
          " (vertical pixel coordinate)."
        ),
        tags$li(
          "All remaining columns are ", tags$b("ion features"), ", with column
          names representing m/z values."
        ),
        tags$li("Each row represents one pixel on the tissue section.")
      ),
      p("Missing values and zeros are handled automatically."),
      div(class = "tip-box",
        icon("lightbulb"), tags$b(" Tip:"),
        " If your file uses tab-separated format (.txt), rename it to .csv
        and ensure columns are comma-separated before uploading."
      )
    ),

    box(title = "Supported Clustering Methods", width = 7,
        status = "info", solidHeader = TRUE,
      p("Methods are loaded automatically from the ", tags$code("methods.csv"),
        " file in the configured script folder. The 30 benchmarked methods
        fall into two major categories:"),

      tags$b("Spatially Aware Methods"),
      tags$ul(
        tags$li(
          tags$b("MSI-specific:"),
          " dc-DeepMSI, SagMSI, SSC, iSegMSI"
        ),
        tags$li(
          tags$b("Spatial transcriptomics methods adapted for MSI:"),
          " STAGATE, GraphST, SpaGCN, SEDR, DeepST, conST, SpaceFlow,
          SCAN-IT, CCST, DR-SC, BANKSY"
        )
      ),

      tags$b("Non-spatial Baselines"),
      tags$ul(
        tags$li(
          tags$b("Graph-based community detection:"),
          " Leiden, Louvain"
        ),
        tags$li(
          tags$b("Two-stage dimensionality reduction + clustering"),
          " (12 combinations): PCA / t-SNE / UMAP \u00d7 K-Means / GMM /
          Hierarchical Clustering / Spectral Clustering",
          tags$br(),
          tags$small(style = "color:#666;",
            "e.g. pca_Kmeans, tSNE_GMM, umap_Spectral, \u2026")
        ),
        tags$li(
          tags$b("Ensemble (non-spatial):"),
          " eLIMS \u2014 combines UMAP-based learners, K-Means, and GMM
          without explicit spatial neighbourhood constraints"
        )
      )
    )
  ),

  # ── Step-by-step guide ─────────────────────────────────────────────────────
  fluidRow(
    box(title = "Step-by-Step Usage Guide", width = 12,
        status = "success", solidHeader = TRUE,
      tags$ol(
        tags$li(
          tags$b("Upload data:"),
          tags$ul(
            tags$li("Go to the ", tags$b("Data Upload"), " tab."),
            tags$li(
              "Upload your CSV file. A project name is auto-generated from the
              filename (you can rename it before initialising)."
            ),
            tags$li(
              "Click ", tags$b("\"Initialise Project\""), " to create the project
              directory and load the data."
            ),
            tags$li(
              "Inspect the data summary and visualise any ion\u2019s spatial
              distribution using the ion selector."
            )
          )
        ),
        tags$li(
          tags$b("Preprocess (optional but recommended):"),
          tags$ul(
            tags$li(
              "Go to the ", tags$b("Preprocessing"), " tab. SNS scores are
              computed automatically \u2014 no manual action is needed."
            ),
            tags$li(
              "Enable the SNS filter and set a threshold by score value or
              top-N percentile. Ion maps near the threshold are shown to help
              calibrate the cutoff."
            ),
            tags$li(
              "Click ", tags$b("\"Apply SNS Threshold\""), " to confirm the
              threshold, then ", tags$b("\"Run Filter & Save\""),
              " to write the filtered CSV to a subfolder of the project directory."
            )
          )
        ),
        tags$li(
          tags$b("Run clustering:"),
          tags$ul(
            tags$li("Go to the ", tags$b("Clustering Run"), " tab."),
            tags$li(
              "Available methods are loaded automatically. Click ",
              tags$b("\"Add Run\""), " to add individual runs, or ",
              tags$b("\"Add All Methods\""), " to queue every available method
              at once."
            ),
            tags$li(
              "Optionally enter shared parameter values in the ",
              tags$b("Common Parameter Settings"), " panel (e.g., ",
              tags$code("--n_clusters 20"), "). These apply to all runs but
              can be overridden per run."
            ),
            tags$li(
              "Each run has a ", tags$b("Simple"), " mode (form-based parameter
              editor) and an ", tags$b("Advanced"), " mode (free-text CLI string).
              Switch between them with the toggle button next to \u201cParameters\u201d."
            ),
            tags$li(
              "Click ", tags$b("\"Execute All Runs\""), ". Progress is shown
              in the Execution Log panel."
            )
          )
        ),
        tags$li(
          tags$b("Evaluate results:"),
          tags$ul(
            tags$li("Go to the ", tags$b("Result Evaluation"), " tab."),
            tags$li(
              "Click ", tags$b("\"Refresh Runs\""), " to detect completed runs.
              Runs are listed in the Completed Runs panel on the left."
            ),
            tags$li(
              "Click ", tags$b("\"Compute Metrics\""), " for any run that
              requires evaluation (requires a ", tags$code(".h5ad"),
              " file in the same run directory)."
            ),
            tags$li(
              "Click ", tags$b("\"Show Result\""), " to view the spatial
              clustering map and cross-run metric comparisons."
            ),
            tags$li(
              "Use the ", tags$b("PAS vs Median ETA\u00b2"), " scatter plot to
              identify candidate runs: drag the cutoff sliders (range 0\u20131)
              to adjust thresholds. Points in the shaded quadrant are labelled
              ", tags$b("Kept"), "."
            ),
            tags$li(
              "Download results via the buttons at the bottom: ",
              tags$b("All Runs Metrics (CSV)"), ", ",
              tags$b("Combined Labels (CSV)"), " (X, Y + one label column per run), or ",
              tags$b("Full Report (PDF)"), "."
            ),
            tags$li(
              "To add results from an external directory, use the ",
              tags$b("Add from Directory"), " panel. The directory must contain
              a valid ", tags$code("labels.csv"), " (columns: x, y, label)."
            ),
            tags$li(
              "To hide a run from all panels without deleting files, click the
              ", tags$b("\u00d7"), " button on the run row."
            )
          )
        )
      )
    )
  ),

  # ── Evaluation metrics + Contact ───────────────────────────────────────────
  fluidRow(
    box(title = "Evaluation Metrics", width = 6,
        status = "warning", solidHeader = TRUE,
      tags$table(class = "table table-bordered table-condensed",
        tags$thead(tags$tr(
          tags$th("Metric"), tags$th("Direction"), tags$th("Description")
        )),
        tags$tbody(
          tags$tr(
            tags$td("PAS"),
            tags$td("\u2193 lower"),
            tags$td("Pixel Aberration Score \u2014 fraction of pixels whose cluster
                    label differs from the majority of their spatial neighbours.
                    Lower values indicate more spatially coherent clusters.")
          ),
          tags$tr(
            tags$td("Median ETA\u00b2"),
            tags$td("\u2191 higher"),
            tags$td("Median GeoDetector q-statistic across all ion features \u2014
                    measures how well the clustering explains spatial variation
                    in ion intensities.")
          ),
          tags$tr(
            tags$td("ARI"),
            tags$td("\u2191 higher"),
            tags$td("Adjusted Rand Index \u2014 agreement with a reference
                    annotation (requires ground-truth labels).")
          ),
          tags$tr(
            tags$td("NMI"),
            tags$td("\u2191 higher"),
            tags$td("Normalised Mutual Information \u2014 information-theoretic
                    agreement with a reference annotation.")
          ),
          tags$tr(
            tags$td("Memory"),
            tags$td("\u2193 lower"),
            tags$td("Peak memory usage (MB) during the clustering run.")
          ),
          tags$tr(
            tags$td("Time"),
            tags$td("\u2193 lower"),
            tags$td("Wall-clock runtime (seconds) of the clustering run.")
          )
        )
      )
    ),
    box(title = "Contact & Citation", width = 6,
        status = "warning", solidHeader = TRUE,
      p("If you encounter any issues or have suggestions, please open an issue
        on the project repository or contact the development team."),
      p(tags$b("GitHub:"), " https://github.com/your-repo/smcp"),
      p(tags$b("Contact:"), " your-email@institution.edu"),
      hr(),
      p(tags$b("Citation:"),
        " If you use this platform in your research, please cite:"),
      p(tags$em("Author et al. (2025). Spatial Metabolomics Clustering Platform. Journal Name."),
        style = "color:#666;")
    )
  )

) # tabItem
