"""Debug only, never part of a run that counts: GADY's first generator steps, described.

Mounted on PYTHONPATH by probe.py, so it loads before GADY's code. It records,
for the first PROBE_STEPS calls of upstream's GenFGANLoss:

* the loss, and its two parts: the BCE term on the discriminator's output and
  beta / DL, where DL is the mean over the generator's four outputs of
  mean(std / (mean + 1e-10)) across the batch;
* for each of the four outputs: shape, range, how many columns are constant
  across the batch, and its share of DL;
* the discriminator output's range (the CUDA assertion is a BCE input outside
  [0, 1]);
* for the Tanh that ends the generator: the share of entries at exactly +-1
  and of columns constant across the batch, i.e. whether it saturates;
* for the generator's inputs: the largest magnitude of each argument;
* whether any generator parameter is non-finite.

Then it stops the run. Nothing it prints is a result.
"""
import os

STEPS = int(os.environ.get("PROBE_STEPS", "3"))

try:
    import torch

    state = {"loss_calls": 0, "generator": None}

    def _rng(t):
        t = t.detach().double()
        finite = torch.isfinite(t)
        return (f"min={float(t[finite].min()) if finite.any() else float('nan'):.4g} "
                f"max={float(t[finite].max()) if finite.any() else float('nan'):.4g} "
                f"nonfinite={int((~finite).sum())}")

    def _const_cols(t):
        t2 = t.detach().reshape(t.shape[0], -1).double()
        return int((torch.std(t2, dim=0) == 0).sum()), t2.shape[1]

    def _hook(module, inputs, output):
        name = type(module).__name__
        if name == "Generator":
            state["generator"] = module
            if state["loss_calls"] < STEPS:
                parts = []
                for i, a in enumerate(inputs):
                    if torch.is_tensor(a) and a.numel():
                        parts.append(f"arg{i} absmax={float(a.detach().abs().max()):.4g}")
                    else:
                        parts.append(f"arg{i}={a!r}"[:40])
                print("[DBG] generator inputs: " + "; ".join(parts), flush=True)
        elif name == "Tanh" and state["generator"] is not None and state["loss_calls"] < STEPS:
            if any(m is module for m in state["generator"].modules()):
                y = output.detach()
                c, n = _const_cols(y)
                print(f"[DBG] generator tanh: saturated={float((y.abs() == 1).double().mean()):.4f} "
                      f"const_cols={c}/{n}", flush=True)
        elif name == "GenFGANLoss":
            state["loss_calls"] += 1
            d_out, g_out = inputs
            eps = 1e-10
            lines = [f"[DBG] step {state['loss_calls']} GenFGANLoss={float(output):.6g} "
                     f"d_out {_rng(d_out)} alpha={module.alpha} beta={module.beta}"]
            bce = torch.nn.BCELoss()
            try:
                el = float(bce(d_out.detach().clamp(0, 1), module.alpha * torch.ones_like(d_out)))
            except Exception as e:  # noqa: BLE001 -- debug output only
                el = f"n/a ({e})"
            terms = []
            for i, g in enumerate(g_out):
                g2 = g.detach().reshape(g.shape[0], -1).double()
                term = float(torch.mean(torch.std(g2, dim=0) / (torch.mean(g2, dim=0) + eps)))
                terms.append(term)
                c, n = _const_cols(g)
                lines.append(f"[DBG]   g_out[{i}] shape={tuple(g.shape)} {_rng(g)} const_cols={c}/{n} term={term:.4g}")
            dl = sum(terms) / len(terms)
            lines.append(f"[DBG]   EL={el} DL={dl:.4g} beta/DL={(module.beta / dl) if dl else float('inf'):.4g}")
            gen = state["generator"]
            if gen is not None:
                bad = sum(int((~torch.isfinite(p.detach())).sum()) for p in gen.parameters())
                lines.append(f"[DBG]   generator non-finite parameters={bad}")
            print("\n".join(lines), flush=True)
            if state["loss_calls"] >= STEPS:
                raise RuntimeError(f"[DBG] probe stopped the run after {STEPS} generator steps")

    if hasattr(torch.nn.modules.module, "register_module_forward_hook"):
        torch.nn.modules.module.register_module_forward_hook(_hook)
        print(f"[DBG] probe installed (global hook), torch {torch.__version__}", flush=True)
    else:
        _call = torch.nn.Module.__call__

        def _wrapped(self, *args, **kwargs):
            out = _call(self, *args, **kwargs)
            _hook(self, args, out)
            return out

        torch.nn.Module.__call__ = _wrapped
        print(f"[DBG] probe installed (wrapped __call__), torch {torch.__version__}", flush=True)
except ImportError as e:
    print(f"[DBG] probe NOT installed: {e}", flush=True)
