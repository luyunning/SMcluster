## app.R
## Entry point for the Spatial Metabolomics Clustering Platform.
##
## Responsibilities:
##   - Load all required R packages
##   - Define two fixed global paths (Python interpreter, Python script directory)
##   - Build the top-level UI (dashboard shell + sidebar navigation)
##   - Start the server and source all module files into a shared environment
##
## Fixed paths (edit here if the deployment environment changes):
##   PYTHON_PATH  — absolute path to the Python interpreter
##   SCRIPT_DIR   — directory containing myscript/ Python scripts and methods.csv

library(shinydashboard)
library(shiny)
library(shinyjs)
library(shinyFiles)
library(ggplot2)
library(FNN)
library(spatstat.geom)
library(spatstat.explore)
library(dplyr)
library(purrr)
library(patchwork)
library(tidyr)
library(forcats)
library(png)
library(grid)
library(gridExtra)
# Optional but recommended: ggrepel (label collision avoidance) and aricode (NMI)
if (requireNamespace("ggrepel", quietly = TRUE)) library(ggrepel)
if (requireNamespace("aricode", quietly = TRUE)) library(aricode)

options(shiny.maxRequestSize = 500 * 1024^2)

# Null-coalescing operator: return `a` if non-NULL, otherwise `b`
`%||%` <- function(a, b) if (!is.null(a)) a else b

# ---------------------------------------------------------------------------
# Global fixed paths — adjust these for each deployment environment
# ---------------------------------------------------------------------------
PYTHON_PATH <- "/opt/conda/envs/app/bin/python"
SCRIPT_DIR  <- normalizePath("./scripts", mustWork = FALSE)

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
ui <- dashboardPage(
  skin = "blue",

  dashboardHeader(
    title     = "SMCluster: Spatial Metabolomics Clustering Platform",
    titleWidth = 600
  ),

  # Sidebar: navigation menu only (no user-configurable global settings)
  dashboardSidebar(
    width = 280,
    sidebarMenu(
      menuItem("Tutorial",          tabName = "tutorial",    icon = icon("book")),
      menuItem("Data Upload",       tabName = "upload",      icon = icon("upload")),
      menuItem("Preprocessing",     tabName = "preprocess",  icon = icon("filter")),
      menuItem("Clustering",    tabName = "clustering",  icon = icon("cogs")),
      menuItem("Evaluation", tabName = "evaluation",  icon = icon("chart-bar"))
    )
  ),

  dashboardBody(
    useShinyjs(),

    # Global CSS overrides
    tags$head(
      tags$style(HTML("
        .content-wrapper, .right-side { background-color: #f4f6f9; }
        .box { border-top: 3px solid #3c8dbc; }
        .box.box-success { border-top-color: #00a65a; }
        .box.box-warning { border-top-color: #f39c12; }
        .box.box-danger  { border-top-color: #dd4b39; }
        .info-step { background:#eaf4fb; border-left:4px solid #3c8dbc;
                     padding:10px 14px; margin-bottom:10px; border-radius:3px; }
        .tip-box   { background:#fff8e1; border-left:4px solid #f39c12;
                     padding:10px 14px; margin-bottom:10px; border-radius:3px; }
        pre.shiny-text-output { font-size:12px; max-height:200px; overflow-y:auto; }
        #ev_dir_picker_display { font-size:12px; padding:3px 6px; margin:0;
                                  min-height:0; line-height:1.4;
                                  background:#f5f5f5; border:1px solid #ccc;
                                  border-radius:3px; white-space:nowrap;
                                  overflow:hidden; text-overflow:ellipsis; }
        .sidebar-form .shiny-input-container { margin-bottom: 6px; }
      "))
    ),

    # Tab pages — each sourced from its own UI file
    tabItems(
      source(file.path("ui", "U_Tutorial.R"),   local = TRUE)$value,
      source(file.path("ui", "U_Upload.R"),     local = TRUE)$value,
      source(file.path("ui", "U_Preprocess.R"), local = TRUE)$value,
      source(file.path("ui", "U_Clustering.R"), local = TRUE)$value,
      source(file.path("ui", "U_Evaluation.R"), local = TRUE)$value
    )
  )
)

# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
server <- function(input, output, session) {

  options(shiny.maxRequestSize = 500 * 1024^2)

  # Source all server modules into THIS environment (not isolated sub-environments)
  # so that rv, helper functions, and reactives are shared across all modules.
  env <- environment()
  source(file.path("server", "S_Tutorial.R"),   local = env)$value
  source(file.path("server", "S_Upload.R"),     local = env)$value
  source(file.path("server", "S_Preprocess.R"), local = env)$value
  source(file.path("server", "S_Clustering.R"), local = env)$value
  source(file.path("server", "S_Evaluation.R"), local = env)$value
}

shinyApp(ui, server)
