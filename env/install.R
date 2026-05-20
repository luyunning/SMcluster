options(
  repos = c(CRAN = "https://mirrors.tuna.tsinghua.edu.cn/CRAN/"),
  warn = 1
)

pkg_file <- "/app/env/R_packages_list.txt"

pkgs <- readLines(pkg_file, warn = FALSE)
pkgs <- trimws(pkgs)
pkgs <- pkgs[nzchar(pkgs)]
pkgs <- pkgs[!grepl("^\\s*#", pkgs)]

cat("Packages to install:\n")
print(pkgs)
cat("\n")

if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager")
}

for (pkg in pkgs) {
  cat(sprintf("=== Installing %s ===\n", pkg))
  
  tryCatch(
    {
      BiocManager::install(pkg, update = FALSE, ask = FALSE)
    },
    error = function(e) {
      stop(sprintf("Installation failed for package '%s': %s", pkg, conditionMessage(e)))
    }
  )
  
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop(sprintf("Package '%s' is not installed or not loadable after installation.", pkg))
  }
  
  cat(sprintf("=== %s installed successfully ===\n\n", pkg))
}

cat("All packages were installed and verified successfully.\n")
