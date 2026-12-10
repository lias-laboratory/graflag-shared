# PREM (ICDM 2023) -- see methods/prem/README.md.
#
# The environment steps are huge_gad's, instruction for instruction: torch
# 2.4.0 for CUDA 12.1 and DGL 2.4.0 from the DGL team's conda channel (see
# install_dgl.py, an identical copy of huge_gad's). Identical instructions
# share their layers, so on the manager this image adds little beyond the
# clone. Upstream was tested under torch 1.12 and DGL 1.0; the DGL it calls
# (dgl.graph, add_self_loop, in_degrees, update_all with copy_u and sum) is
# unchanged in 2.4, and the build checks it below.

FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 python3-pip git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --break-system-packages \
    numpy scipy scikit-learn pandas tqdm "networkx<3"

RUN pip install --no-cache-dir --break-system-packages \
    torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

COPY methods/prem/install_dgl.py /tmp/install_dgl.py
RUN pip install --no-cache-dir --break-system-packages \
    packaging pandas psutil "pydantic>=2.0" pyyaml requests tqdm \
 && python3 /tmp/install_dgl.py \
 && python3 -c "import torch, dgl; print('[OK] torch', torch.__version__, 'dgl', dgl.__version__)" \
 && python3 -c "import torch, dgl; g = dgl.graph((torch.tensor([0,1]), torch.tensor([1,2]))); assert g.num_nodes() == 3; print('[OK] dgl graph ops')"

# torch_geometric, to read the bond_* graphs (pickled PyG Data objects) that
# train_graflag.py renders into upstream's .mat. Not used by the method.
RUN pip install --no-cache-dir --break-system-packages torch-geometric==2.6.1 \
 && python3 -c "import torch, torch_geometric; from torch_geometric.data import Data; \
assert torch.__version__.startswith('2.4.0'), torch.__version__; \
print('[OK] torch_geometric', torch_geometric.__version__, 'with torch', torch.__version__)"

# matplotlib: run.py imports it at the top and never plots.
RUN pip install --no-cache-dir --break-system-packages matplotlib \
 && python3 -c "import matplotlib; print('[OK] matplotlib', matplotlib.__version__)"

WORKDIR /app

ARG SOURCE_CODE
ARG SOURCE_REF
RUN test -n "${SOURCE_CODE}" && test -n "${SOURCE_REF}" \
    && git clone ${SOURCE_CODE} src \
    && git -C src checkout --detach ${SOURCE_REF}

# Keep the score vector and its AUC (see the patch's header). `git apply
# --verbose` exits non-zero on drift, so upstream moving those lines fails the
# build rather than producing an image whose runs save no scores.
COPY methods/prem/patches/ /app/patches/
RUN git -C src apply --verbose /app/patches/expose-scores.patch

# train_graflag.py runs run.py as a subprocess with cwd in the clone, so no
# import names src. Its whole DGL path is checked here on a 3-node graph:
# load_dataset's graph construction and the k-hop aggregation and diagonal the
# Dataloader precomputes, all on the CPU, which a build has.
RUN cd src && python3 -c "import numpy as np, scipy.sparse as sp, dgl, torch; \
from modules.model import aggregation, get_diag; \
adj = sp.csr_matrix(np.array([[0,1,0],[1,0,1],[0,1,0]], dtype=float)); \
src, dst = np.nonzero(adj); g = dgl.add_self_loop(dgl.graph((src, dst))); \
d = get_diag(g, 2); a = aggregation(g, torch.eye(3), 2); \
assert d.shape == (3,) and a.shape == (3, 3) and torch.allclose(torch.diag(a), d), (d, a); \
print('[OK] PREM preprocessing under dgl', dgl.__version__)"

COPY methods/prem/train_graflag.py ./train_graflag.py

ARG GRAFLAG_LIBS=local
COPY libs/graflag_runner /tmp/graflag_libs/graflag_runner
RUN case "${GRAFLAG_LIBS}" in \
      local) pip install --no-cache-dir --break-system-packages /tmp/graflag_libs/graflag_runner ;; \
      pypi)  pip install --no-cache-dir --break-system-packages graflag-runner ;; \
      *) echo "[ERROR] GRAFLAG_LIBS must be local or pypi, got '${GRAFLAG_LIBS}'" >&2; exit 1 ;; \
    esac && rm -rf /tmp/graflag_libs

CMD ["python3", "-m", "graflag_runner"]
