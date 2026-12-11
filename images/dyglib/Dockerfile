# One image for the eight dyglib_* methods (images/README.md). The model is
# chosen at run time from METHOD_NAME by train_graflag.py, so nothing below
# depends on which method builds it.
#
# The first three layers are byte-identical to huge_gad's, ada_gad's and the
# other CUDA 13 images, so the manager builds them once.

FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 python3-pip git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --break-system-packages \
    numpy scipy scikit-learn pandas tqdm "networkx<3"

RUN pip install --no-cache-dir --break-system-packages \
    torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

WORKDIR /app

# DyGLib at the commit every dyglib_* .env pins. Its requirements.txt asks
# for torch>=1.8.1, numpy, pandas, tqdm and tabulate; tabulate is read only by
# its own result printing, which this image does not run.
ARG SOURCE_CODE
ARG SOURCE_REF
RUN test -n "${SOURCE_CODE}" && test -n "${SOURCE_REF}" \
    && git clone ${SOURCE_CODE} src \
    && git -C src checkout --detach ${SOURCE_REF}

# Fail here, not in a run, if the clone lacks a model or helper the script
# imports. `utils` and `models` have no __init__.py in DyGLib, so the import
# check also proves nothing installed shadows them.
RUN cd /app && python3 -c "import sys; sys.path.insert(0, 'src'); \
import models.TGAT, models.MemoryModel, models.CAWN, models.TCL, models.GraphMixer, models.DyGFormer, models.modules; \
import utils.utils, utils.DataLoader, utils.EarlyStopping, evaluate_models_utils; \
assert utils.utils.__file__.startswith('/app/src/'), utils.utils.__file__; \
print('[OK] DyGLib imports from', utils.utils.__file__)"

# evaluate_model_link_prediction draws a tqdm bar per validation pass, which
# would fill method_output.txt; tqdm reads this since 4.66.
ENV TQDM_DISABLE=1

COPY images/dyglib/train_graflag.py ./train_graflag.py

ARG GRAFLAG_LIBS=local
COPY libs/graflag_runner /tmp/graflag_libs/graflag_runner
RUN case "${GRAFLAG_LIBS}" in \
      local) pip install --no-cache-dir --break-system-packages /tmp/graflag_libs/graflag_runner ;; \
      pypi)  pip install --no-cache-dir --break-system-packages graflag-runner ;; \
      *) echo "[ERROR] GRAFLAG_LIBS must be local or pypi, got '${GRAFLAG_LIBS}'" >&2; exit 1 ;; \
    esac && rm -rf /tmp/graflag_libs

# ------------------------------------------------------------------------------
# Step 9: Set the entry point (REQUIRED)
# ------------------------------------------------------------------------------
# This runs graflag_runner which:
#   1. Sets up the environment (DATA, EXP, and every _PARAM from .env)
#   2. Executes your COMMAND from .env
#   3. Monitors CPU, memory and GPU, and captures output
#
# Add --pass-env-args only if the command you run parses CLI arguments --
# typically when you are driving an upstream argparse entry point you cannot
# change. It converts _BATCH_SIZE=128 into --batch_size 128 (lowercased). A
# script written against the SDK reads them with params() and does not need it.

CMD ["python3", "-m", "graflag_runner"]
