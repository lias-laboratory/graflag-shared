# TAM (NeurIPS 2023) -- see methods/tam/README.md.
#
# The environment steps are prem's, instruction for instruction (and so
# huge_gad's): torch 2.4.0 for CUDA 12.1 and DGL 2.4.0 from the DGL team's
# conda channel (install_dgl.py, an identical copy). Identical instructions
# share their layers. Upstream was tested under torch 1.11 and DGL 0.4.2; it
# calls DGL once, to build a graph it never uses, which DGL 2.4 still
# accepts (with a deprecation warning), and networkx's from_scipy_sparse_matrix,
# which needs networkx < 3, as pinned below.

FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 python3-pip git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --break-system-packages \
    numpy scipy scikit-learn pandas tqdm "networkx<3"

RUN pip install --no-cache-dir --break-system-packages \
    torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

COPY methods/tam/install_dgl.py /tmp/install_dgl.py
RUN pip install --no-cache-dir --break-system-packages \
    packaging pandas psutil "pydantic>=2.0" pyyaml requests tqdm \
 && python3 /tmp/install_dgl.py \
 && python3 -c "import torch, dgl; print('[OK] torch', torch.__version__, 'dgl', dgl.__version__)" \
 && python3 -c "import torch, dgl; g = dgl.graph((torch.tensor([0,1]), torch.tensor([1,2]))); assert g.num_nodes() == 3; print('[OK] dgl graph ops')"

# torch_geometric: model.py imports GINConv at the top, and train_graflag.py
# reads the bond_* graphs (pickled PyG Data objects) with it.
RUN pip install --no-cache-dir --break-system-packages torch-geometric==2.6.1 \
 && python3 -c "import torch, torch_geometric; from torch_geometric.data import Data; \
assert torch.__version__.startswith('2.4.0'), torch.__version__; \
print('[OK] torch_geometric', torch_geometric.__version__, 'with torch', torch.__version__)"

# matplotlib: utils.py imports it (and matplotlib.mlab) at the top and never plots.
RUN pip install --no-cache-dir --break-system-packages matplotlib \
 && python3 -c "import matplotlib; print('[OK] matplotlib', matplotlib.__version__)"

WORKDIR /app

ARG SOURCE_CODE
ARG SOURCE_REF
RUN test -n "${SOURCE_CODE}" && test -n "${SOURCE_REF}" \
    && git clone ${SOURCE_CODE} src \
    && git -C src checkout --detach ${SOURCE_REF}

# Three patches, in order (see each header): the GPU upstream hardcodes, the
# seeding it comments out, and the score vector it drops. `git apply
# --verbose` exits non-zero on drift, so the build fails rather than producing
# an image that runs on no GPU, ignores its seed or saves no scores.
COPY methods/tam/patches/ /app/patches/
RUN git -C src apply --verbose /app/patches/visible-gpu.patch \
 && git -C src apply --verbose /app/patches/seed.patch \
 && git -C src apply --verbose /app/patches/expose-scores.patch

# train_graflag.py runs train.py as a subprocess with cwd in the clone, so no
# import names src. What runs on the CPU is checked here on a 3-node graph:
# the unused DGL graph, the edge distances, the normalisation and one forward
# pass of the model. The truncation step needs CUDA, which a build lacks.
RUN cd src && python3 -c "import numpy as np, scipy.sparse as sp, torch; \
from utils import adj_to_dgl_graph, calc_distance, normalize_adj_tensor; \
from model import Model; \
adj = sp.csr_matrix(np.array([[0,1,0],[1,0,1],[0,1,0]], dtype=float)); \
assert adj_to_dgl_graph(adj).num_nodes() == 3; \
raw = torch.FloatTensor((adj + sp.eye(3)).todense()[np.newaxis]); x = torch.rand(1, 3, 4); \
d = calc_distance(raw[0], x[0]); assert d.shape == (3, 3) and d[0, 2] == 0 and d[0, 1] > 0, d; \
emb, f1, f2 = Model(4, 8, 'prelu', 2, 'avg')(x, normalize_adj_tensor(raw)); \
assert emb.shape == (1, 3, 8) and f1.shape == (1, 3, 16), (emb.shape, f1.shape); \
print('[OK] TAM preprocessing and model on the CPU')" \
 && test -f train.py && ! grep -n 'CUDA_VISIBLE_DEVICES' train.py \
 && grep -q '^np.random.seed(args.seed)' train.py

COPY methods/tam/train_graflag.py ./train_graflag.py

ARG GRAFLAG_LIBS=local
COPY libs/graflag_runner /tmp/graflag_libs/graflag_runner
RUN case "${GRAFLAG_LIBS}" in \
      local) pip install --no-cache-dir --break-system-packages /tmp/graflag_libs/graflag_runner ;; \
      pypi)  pip install --no-cache-dir --break-system-packages graflag-runner ;; \
      *) echo "[ERROR] GRAFLAG_LIBS must be local or pypi, got '${GRAFLAG_LIBS}'" >&2; exit 1 ;; \
    esac && rm -rf /tmp/graflag_libs

CMD ["python3", "-m", "graflag_runner"]
