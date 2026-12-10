# PENminer (KDD 2020) -- see methods/penminer/README.md.
#
# CPU only, pure Python: upstream needs numpy, scipy and rrcf. The prologue is
# MIDAS's and SedanSpot's, line for line, so the images share those layers.

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential \
    g++ \
    cmake \
    python3 \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir numpy pandas scikit-learn

# rrcf is upstream's random cut forest. Upstream names no version; 0.4.4 is
# the one this integration was checked with.
RUN pip3 install --no-cache-dir rrcf==0.4.4

WORKDIR /app

# Clone the pinned upstream. `test -n` is not ceremony: with SOURCE_REF empty,
# `git checkout --detach` still exits 0 and leaves the clone on whatever the
# default branch holds that day.
ARG SOURCE_CODE
ARG SOURCE_REF
RUN test -n "${SOURCE_CODE}" && test -n "${SOURCE_REF}" \
    && git clone ${SOURCE_CODE} src \
    && git -C src checkout --detach ${SOURCE_REF}

# Every module main.py imports must compile under this image's Python, and the
# output directory upstream saves into must exist, or the build stops here
# rather than at the first run.
RUN python3 -m py_compile src/src/*.py && test -d src/output/online/id

COPY methods/penminer/train_graflag.py ./train_graflag.py

ARG GRAFLAG_LIBS=local
COPY libs/graflag_runner /tmp/graflag_libs/graflag_runner
RUN case "${GRAFLAG_LIBS}" in \
      local) pip3 install --no-cache-dir /tmp/graflag_libs/graflag_runner ;; \
      pypi)  pip3 install --no-cache-dir graflag-runner ;; \
      *) echo "[ERROR] GRAFLAG_LIBS must be local or pypi, got '${GRAFLAG_LIBS}'" >&2; exit 1 ;; \
    esac && rm -rf /tmp/graflag_libs

CMD ["python3", "-m", "graflag_runner"]
