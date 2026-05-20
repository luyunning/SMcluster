# S_Tutorial.R — no reactive logic needed; example data download only

output$downloadExampleData <- downloadHandler(
  filename = function() "example_peakData.rds",
  content  = function(file) {
    src <- file.path("example_data", "peakData.rds")
    if (file.exists(src)) {
      file.copy(src, file)
    } else {
      saveRDS(data.frame(), file)
    }
  }
)
