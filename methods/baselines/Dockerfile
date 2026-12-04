# The reference detectors: CPU only, no CUDA, no GPU.
#
# torch, PyG, NumPy and SciPy are the versions installed in images/bond_base,
# so the .pt graphs load into the same objects the seventeen PyGOD detectors
# see; scikit-learn is the version bond_base has too. All of them pinned:
# an unpinned rebuild would move these baselines onto other versions with
# nothing in the record saying so. This image is its own rather than a step
# in bond_base, because rebuilding bond_base reinstalls its unpinned torch
# and PyG for all seventeen detectors.
FROM python:3.12.4-slim

RUN pip install --no-cache-dir torch==2.5.1 \
    --index-url https://download.pytorch.org/whl/cpu

# PyG is needed only to unpickle the Data objects the .pt files hold; nothing
# here calls a PyG layer, so none of its compiled extensions are installed.
RUN pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1 scikit-learn==1.9.1 \
    torch-geometric==2.8.1

WORKDIR /app
COPY methods/baselines/train_graflag.py ./train_graflag.py

# Where the GraFlag libraries come from. `local` (the default) installs the
# copy on the share, `pypi` the published wheel; graflag passes the choice as
# --build-arg from GRAFLAG_LIBS in its config. The unknown arm exits non-zero
# on purpose: an if/else would read a typo as "pypi".
ARG GRAFLAG_LIBS=local
COPY libs/graflag_runner /tmp/graflag_libs/graflag_runner
RUN case "${GRAFLAG_LIBS}" in \
      local) pip install --no-cache-dir /tmp/graflag_libs/graflag_runner ;; \
      pypi)  pip install --no-cache-dir graflag-runner ;; \
      *) echo "[ERROR] GRAFLAG_LIBS must be local or pypi, got '${GRAFLAG_LIBS}'" >&2; exit 1 ;; \
    esac && rm -rf /tmp/graflag_libs

CMD ["python3", "-m", "graflag_runner"]
