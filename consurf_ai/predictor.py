"""ESM2-3B embeddings + ConSurf-AI network -> per-residue conservation grades."""
import contextlib
import io
import re

import torch
import torch.nn.functional as F

from .model import MAX_LEN, load_network

# Hugging Face's official safetensors conversion of facebook/esm2_t36_3B_UR50D (same weights as the main branch,
# which only has .bin files; checked to give identical embeddings). Needed with PyTorch < 2.6, because recent
# transformers versions refuse to read .bin checkpoints with older PyTorch (CVE-2025-32434). Intel Macs are
# limited to PyTorch 2.2.
ESM2_3B_SAFETENSORS_REVISION = "6c3c8884b1ac09c09c27990edfe8d3680216e4f2"

ESM2_DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


def resolve_esm_dtype(esm_dtype, device):
    """'auto' / None -> fp16 on CUDA GPUs, fp32 elsewhere (CPU, Apple MPS); 'fp32' / 'fp16' (or torch.float32 /
    torch.float16) -> that precision. On an A100, fp16 ESM2 is ~3.7x faster than fp32, needs about half the memory
    (6.7 vs 11.8 GB) and gives the same accuracy (99.7% of the grades identical to fp32, 1,855 test proteins)."""
    if esm_dtype is None or str(esm_dtype).lower() == "auto":
        return torch.float16 if torch.device(device).type == "cuda" else torch.float32
    if esm_dtype in (torch.float32, torch.float16):
        return esm_dtype
    try:
        return ESM2_DTYPES[str(esm_dtype).lower()]
    except KeyError:
        raise ValueError(f"Unknown ESM2 precision {esm_dtype!r}: use 'auto', 'fp32' or 'fp16'.") from None


def default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ConSurfAI:
    """Loads ESM2-3B and the ConSurf-AI network once; `predict(sequence)` then takes ~1 s per chain on a GPU.

    >>> model = ConSurfAI()
    >>> out = model.predict("MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF")
    >>> out["grades"]          # 1 (variable) ... 9 (conserved)

    esm_dtype: precision of ESM2, 'auto' (default: fp16 on CUDA GPUs, fp32 on CPU and Apple MPS), 'fp32' or 'fp16'.
    Only ESM2 changes precision: its embeddings are converted to fp32 before the ConSurf-AI network, which always
    runs in fp32.
    """

    def __init__(self, weights=None, device=None, esm_dtype=None, verbose=True):
        import transformers
        from transformers import AutoTokenizer, EsmModel
        from transformers.utils import logging as hf_logging

        self.device = torch.device(device) if device else default_device()
        self.net, self.esm_name = load_network(weights, self.device)

        esm_dtype = resolve_esm_dtype(esm_dtype, self.device)
        self.esm_dtype = esm_dtype
        if verbose:
            print(f"Loading {self.esm_name} on {self.device} ({str(esm_dtype).replace('torch.', '')}); "
                  "the first run downloads ~11 GB from Hugging Face...")
        tv = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
        kw = {"add_pooling_layer": False, ("dtype" if tv >= (4, 56) else "torch_dtype"): esm_dtype}
        torch_v = tuple(int(x) for x in re.findall(r"\d+", torch.__version__)[:2])
        if torch_v < (2, 6) and self.esm_name == "facebook/esm2_t36_3B_UR50D":
            kw.update(revision=ESM2_3B_SAFETENSORS_REVISION, use_safetensors=True)
        if tv < (5, 0):
            try:
                import accelerate  # noqa: F401  (needed for low_cpu_mem_usage: avoids holding two copies in RAM)
                kw["low_cpu_mem_usage"] = True
            except ImportError:
                pass
        # Only the encoder is used, so the masked-LM head stored in the checkpoint is skipped on purpose;
        # silence transformers' report about those unused weights.
        prev = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                self.tokenizer = AutoTokenizer.from_pretrained(self.esm_name)
                self.esm = EsmModel.from_pretrained(self.esm_name, **kw).to(self.device).eval()
        finally:
            hf_logging.set_verbosity(prev)

    @torch.no_grad()
    def predict(self, sequence):
        """Returns a dict of numpy arrays (one value per residue):
        grades (1-9), probs (L x 9), uncertainty (raw, 0-8, lower = better),
        uncertainty_rounded, confident (rounded uncertainty < 2); plus perplexity (one float for the protein):
        exp of the mean negative log-likelihood of the predicted grades (1 = fully certain ... 9 = uniform)."""
        sequence = sequence.strip().upper()
        if not sequence:
            raise ValueError("Empty sequence.")
        if len(sequence) > MAX_LEN:
            raise ValueError(f"Sequence has {len(sequence)} residues; ConSurf-AI supports up to {MAX_LEN}.")
        tokens = self.tokenizer(sequence, return_tensors="pt").to(self.device)
        hidden = self.esm(**tokens).last_hidden_state[0, 1:1 + len(sequence)].float()   # drop BOS/EOS
        if not torch.isfinite(hidden).all():
            raise RuntimeError("ESM2 produced non-finite embeddings (fp16 overflow?). Try fp32: esm_dtype='fp32' "
                               "(command line: --esm2-dtype fp32).")
        mask = torch.ones(1, len(sequence), dtype=torch.bool, device=self.device)
        logits, unc = self.net(hidden.unsqueeze(0), mask)
        probs = F.softmax(logits[0].float(), dim=-1)
        # per-protein perplexity: exp(mean over residues of -log p(predicted grade))
        perplexity = torch.exp(-F.log_softmax(logits[0].float(), dim=-1).max(dim=-1).values.mean())
        unc = unc[0].float()
        unc_rounded = torch.floor(unc + 0.5).clamp(0, 8).int()
        return {"grades": (probs.argmax(dim=-1) + 1).cpu().numpy(),
                "probs": probs.cpu().numpy(),
                "uncertainty": unc.cpu().numpy(),
                "uncertainty_rounded": unc_rounded.cpu().numpy(),
                "confident": (unc_rounded < 2).cpu().numpy(),
                "perplexity": float(perplexity)}
