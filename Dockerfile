FROM docker.xuanyuan.run/continuumio/miniconda3:latest

ENV DEBIAN_FRONTEND=noninteractive
ENV CONDA_ENV_PATH=/opt/conda/envs/app
ENV PATH=${CONDA_ENV_PATH}/bin:${PATH}

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      r-base \
      git \
      ca-certificates \
      libtiff-dev \
      libfftw3-dev \
      libcurl4-openssl-dev \
      libssl-dev \
      libtirpc-dev \
      cmake \
      libuv1-dev \
	libgmp-dev\
	libgmpxx4ldbl\
      libxml2-dev && \
    rm -rf /var/lib/apt/lists/*

COPY env/environment.yml /app/env/environment.yml
RUN conda env create -p ${CONDA_ENV_PATH} -f /app/env/environment.yml && \
    conda clean -afy

COPY env/requirements-torch.txt /app/env/requirements-torch.txt
RUN ${CONDA_ENV_PATH}/bin/pip install --no-cache-dir -r /app/env/requirements-torch.txt

COPY env/requirements-pyg.txt /app/env/requirements-pyg.txt
RUN ${CONDA_ENV_PATH}/bin/pip install --no-cache-dir -r /app/env/requirements-pyg.txt

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential \
      gfortran  && \
    rm -rf /var/lib/apt/lists/*
RUN which gcc && gcc --version && \
    which make && make --version && \
    which R && R --version
COPY env/requirements-pip-final.txt /app/env/requirements-pip-final.txt
RUN ${CONDA_ENV_PATH}/bin/pip install --no-cache-dir -r /app/env/requirements-pip-final.txt
RUN ${CONDA_ENV_PATH}/bin/pip install numpy==1.26.4

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libblas-dev \
        liblapack-dev && \
    rm -rf /var/lib/apt/lists/*
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libopenblas-dev \
        libopenblas0 && \
    rm -rf /var/lib/apt/lists/*

RUN ldconfig -p | grep openblas
RUN R -e "options(repos=c(CRAN='https://mirrors.tuna.tsinghua.edu.cn/CRAN/')); install.packages('igraph'); if (!requireNamespace('igraph', quietly=TRUE)) stop('igraph not loadable')"
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        curl \
        libcurl4-openssl-dev \
        openssl && \
    update-ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY env/R_packages_list_clean.txt /app/env/R_packages_list.txt
COPY env/install.R /app/env/install.R
RUN Rscript /app/env/install.R

RUN R -e "if (!requireNamespace('remotes', quietly = TRUE)) install.packages('remotes', repos='https://cloud.r-project.org')"
COPY scripts/Banksy /app/scripts/Banksy
RUN R -e "remotes::install_local('/app/scripts/Banksy')"
RUN R -e "if (!requireNamespace('callr', quietly = TRUE)) install.packages('callr', repos='https://cloud.r-project.org')"
RUN R -e "if (!requireNamespace('aricode', quietly = TRUE)) install.packages('aricode', repos='https://cloud.r-project.org')"
COPY scripts/ /app/scripts/
COPY app.R /app/app.R
COPY server/ /app/server/
COPY ui/ /app/ui/
COPY example_data/ /app/example_data/

RUN mkdir -p /app/workspace

EXPOSE 3838

CMD ["R", "-e", "shiny::runApp('/app', host='0.0.0.0', port=3838)"]
