"""personal-news (EM 626 course version)."""

import warnings

# PyTorch Geometric calls torch.jit.script when it is imported (nn/pool/select/base.py), which
# PyTorch 2.15 marks as deprecated. Harmless and not ours to fix; only this message is hidden.
warnings.filterwarnings("ignore", message=r"`torch\.jit\.script` is deprecated", category=FutureWarning)
