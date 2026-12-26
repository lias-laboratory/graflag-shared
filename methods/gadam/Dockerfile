# GADAM (ICLR 2024) -- see methods/gadam/README.md.
#
# The environment steps are huge_gad's and prem's, instruction for
# instruction: torch 2.4.0 for CUDA 12.1 and DGL 2.4.0 from the DGL team's
# conda channel (install_dgl.py, an identical copy). Identical instructions
# share their layers, so on the manager this image adds little beyond the
# clone. Upstream names torch 1.12 and DGL for CUDA 11.6; the DGL it calls
# (graphs, update_all with copy_u/mean and with Python message and reduce
# functions, save/load_graphs) is unchanged in 2.4, and the build runs both
# of its models below.

FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 python3-pip git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --break-system-packages \
    numpy scipy scikit-learn pandas tqdm "networkx<3"

RUN pip install --no-cache-dir --break-system-packages \
    torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

COPY methods/gadam/install_dgl.py /tmp/install_dgl.py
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

# pytorch_memlab: run.py imports LineProfiler and profile from it at the top
# and never uses them.
RUN pip install --no-cache-dir --break-system-packages pytorch_memlab==0.3.0 \
 && python3 -c "import pytorch_memlab; from pytorch_memlab import LineProfiler, profile; print('[OK] pytorch_memlab')"

WORKDIR /app

ARG SOURCE_CODE
ARG SOURCE_REF
RUN test -n "${SOURCE_CODE}" && test -n "${SOURCE_REF}" \
    && git clone ${SOURCE_CODE} src \
    && git -C src checkout --detach ${SOURCE_REF}

# Two patches, each explained in its header: randint-size.patch gives the
# negative sampler's torch.randint the size it requires (as committed, the
# first local epoch raises TypeError under any torch), and expose-scores.patch
# keeps the score vector and its AUC. `git apply --verbose` exits non-zero on
# drift, so upstream moving those lines fails the build.
COPY methods/gadam/patches/ /app/patches/
RUN git -C src apply --verbose /app/patches/randint-size.patch \
 && git -C src apply --verbose /app/patches/expose-scores.patch

# run.py's imports, and both of GADAM's models on a 4-node graph on the CPU,
# which a build has, the way main() chains them: the local model stores its
# consistency scores on the graph, the graph goes through torch.save and
# torch.load (memo.pth, which is also what makes those scores a leaf tensor
# the global model can freeze), and the global model is built on it.
RUN cd src && python3 -c "import torch, torch.nn as nn, dgl; import run; \
from model import LocalModel, GlobalModel; \
torch.manual_seed(0); g = dgl.graph((torch.tensor([0,1,2,3,1,2]), torch.tensor([1,2,3,0,0,1]))); \
x = torch.randn(4, 5); local = LocalModel(g, 5, 3, nn.PReLU()); loss, l1, l2 = local(x); \
assert torch.isfinite(loss), loss; \
torch.save({'graph': g}, '/tmp/memo.pth'); g = torch.load('/tmp/memo.pth')['graph']; \
glob = GlobalModel(g, 5, 3, nn.PReLU(), torch.tensor([0,1]), torch.tensor([2]), torch.zeros(3)); \
loss, scores = glob(x, 0); assert scores.shape == (4,) and torch.isfinite(loss), (loss, scores); \
print('[OK] GADAM local and global models under dgl', dgl.__version__)"

COPY methods/gadam/train_graflag.py ./train_graflag.py

ARG GRAFLAG_LIBS=local
COPY libs/graflag_runner /tmp/graflag_libs/graflag_runner
RUN case "${GRAFLAG_LIBS}" in \
      local) pip install --no-cache-dir --break-system-packages /tmp/graflag_libs/graflag_runner ;; \
      pypi)  pip install --no-cache-dir --break-system-packages graflag-runner ;; \
      *) echo "[ERROR] GRAFLAG_LIBS must be local or pypi, got '${GRAFLAG_LIBS}'" >&2; exit 1 ;; \
    esac && rm -rf /tmp/graflag_libs

CMD ["python3", "-m", "graflag_runner"]
