# NetWalk from the authors' code. Its README asks for Python 3.6 and
# TensorFlow > 1.4, and the code is TensorFlow 1 throughout (placeholders,
# sessions, tf.contrib), so the image is Python 3.7 with TensorFlow 1.15, the
# last TF 1 release. CPU only: GraFlag runs it with --no-gpu, like DynWalk.

FROM python:3.7-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y git \
    && rm -rf /var/lib/apt/lists/*

# TensorFlow 1.15.5 wants numpy < 1.19 and protobuf < 4. Every version is
# pinned: these are the last ones that install together on Python 3.7.
RUN pip install --no-cache-dir \
    "numpy==1.18.5" "scipy==1.4.1" "scikit-learn==0.24.2" "networkx==2.5.1" \
    "matplotlib==3.3.4" "tqdm==4.64.1" "protobuf==3.20.3" "tensorflow==1.15.5" \
 && python3 -c "import tensorflow as tf, numpy; assert tf.__version__ == '1.15.5', tf.__version__; print('[OK] tensorflow', tf.__version__, 'numpy', numpy.__version__)"

# framework/__init__.py imports matplotlib.pyplot; there is no display.
ENV MPLBACKEND=Agg

WORKDIR /app

ARG SOURCE_CODE
ARG SOURCE_REF
RUN test -n "${SOURCE_CODE}" && test -n "${SOURCE_REF}" \
    && git clone ${SOURCE_CODE} src \
    && git -C src checkout --detach ${SOURCE_REF}

# export-scores.patch: both scorers also return the per-edge distance they
# compute. seed.patch: the run's seed reaches the reservoir, the walks and the
# initialiser, where upstream fixes 24. Applied, never sed: a patch that no
# longer matches fails the build.
COPY methods/netwalk/patches/ /app/patches/
RUN git -C src apply --verbose /app/patches/export-scores.patch /app/patches/seed.patch

RUN cd /app && python3 -c "import sys; sys.path.insert(0, 'src/src'); \
import framework.Model, framework.netwalk_update, framework.anomaly_detection, framework.anomaly_detection_stream; \
from NetWalk_anomaly import getEmbedding; \
print('[OK] NetWalk imports from', framework.Model.__file__)"

COPY methods/netwalk/train_graflag.py ./train_graflag.py

ARG GRAFLAG_LIBS=local
COPY libs/graflag_runner /tmp/graflag_libs/graflag_runner
RUN case "${GRAFLAG_LIBS}" in \
      local) pip install --no-cache-dir /tmp/graflag_libs/graflag_runner ;; \
      pypi)  pip install --no-cache-dir graflag-runner ;; \
      *) echo "[ERROR] GRAFLAG_LIBS must be local or pypi, got '${GRAFLAG_LIBS}'" >&2; exit 1 ;; \
    esac && rm -rf /tmp/graflag_libs \
 && python3 -c "import graflag_runner; print('[OK] graflag_runner on Python 3.7')"

CMD ["python3", "-m", "graflag_runner"]
