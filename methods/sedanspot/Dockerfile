# SedanSpot (ICDM 2018) -- see methods/sedanspot/README.md.
#
# CPU only, no training: SedanSpot is about 600 lines of C++ that score each
# edge with random walks on a bounded sample. The prologue is MIDAS's, line for
# line, so the two images share those layers on the manager.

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

# Upstream's one dependency: its command line is boost::program_options.
RUN apt-get update && apt-get install -y libboost-program-options-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone the pinned upstream. `test -n` is not ceremony: with SOURCE_REF empty,
# `git checkout --detach` still exits 0 and leaves the clone on whatever the
# default branch holds that day.
ARG SOURCE_CODE
ARG SOURCE_REF
RUN test -n "${SOURCE_CODE}" && test -n "${SOURCE_REF}" \
    && git clone ${SOURCE_CODE} src \
    && git -C src checkout --detach ${SOURCE_REF}

# Upstream's own Makefile, unmodified: on Linux it builds with g++ -O3 and
# links boost_program_options; its macOS Boost path is only an extra -I/-L.
RUN make -C src && test -x src/bin/SedanSpot

COPY methods/sedanspot/train_graflag.py ./train_graflag.py

ARG GRAFLAG_LIBS=local
COPY libs/graflag_runner /tmp/graflag_libs/graflag_runner
RUN case "${GRAFLAG_LIBS}" in \
      local) pip3 install --no-cache-dir /tmp/graflag_libs/graflag_runner ;; \
      pypi)  pip3 install --no-cache-dir graflag-runner ;; \
      *) echo "[ERROR] GRAFLAG_LIBS must be local or pypi, got '${GRAFLAG_LIBS}'" >&2; exit 1 ;; \
    esac && rm -rf /tmp/graflag_libs

CMD ["python3", "-m", "graflag_runner"]
