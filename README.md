# SMCluster: Spatial Metabolomics Clustering Platform

An interactive [Shiny](https://shiny.posit.co/) dashboard for benchmarking spatial clustering methods on mass spectrometry imaging (MSI) data. The platform integrates **30 clustering algorithms** and implements a **dual-metric evaluation framework** (PAS + median-η²) to jointly assess spatial continuity and inter-cluster metabolic heterogeneity.

- **Live platform**: [https://metax.genomics.cn/app/smcluster](https://metax.genomics.cn/app/smcluster)
- **Paper**: Lu Y, Mei Z, Deng H, et al. "Benchmarking Spatial Clustering Methods for Mass Spectrometry-Based Spatial Metabolomics."

## Quick start (Docker)

```bash
docker build -t smcluster .
docker compose up -d
# Open http://localhost:3838
```

## Project structure

```
.
├── app.R                  # Shiny entry point
├── Dockerfile             # Container build
├── docker-compose.yml     # Deployment config
├── server/                # R server modules (Upload, Preprocessing, Clustering, Evaluation)
├── ui/                    # R UI modules
├── scripts/               # Python clustering scripts + methods.csv registry
├── env/                   # Conda environment + pip/R package lists
├── tmp/Banksy/            # Banksy R package source
└── example_data/          # Example MSI datasets
```

## Workflow

1. **Upload** — Peak intensity CSV (`X, Y, ion_1, ...`)
2. **Preprocessing** — Spatial Noise Score (SNS) ion filtering
3. **Clustering** — Batch run 30 methods with configurable parameters
4. **Evaluation** — PAS, median-η², NMI, runtime, memory metrics

## Example data

The file `example_data/peakData.rds` (~150 MB) is excluded from the repository due to GitHub file size limits. To use the example data feature, either:

- Build from the full Docker image (`SMCluster_0407.tar`)
- Download the example data separately from the [platform](https://metax.genomics.cn/app/smcluster)
