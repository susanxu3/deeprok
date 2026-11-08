#!/usr/bin/env python3
"""Convert a legacy 12-input v4 checkpoint (6-channel one-hot with soft-mask) to 10 inputs.

    python dev/convert_softmask_checkpoint.py OLD.pt NEW.pt

The soft-mask channel was 0 for every training base, so dropping its weights
(``model_v4.drop_legacy_softmask_channels``) leaves the predictions unchanged.
The loader does the same conversion on the fly; this writes it to disk so the
shipped ``model.pt`` is native.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deeprok._core.model_v4 import (  # noqa: E402
    LEGACY_SOFTMASK_INPUTS,
    drop_legacy_softmask_channels,
    is_legacy_softmask_state,
)


def main(src: str, dst: str) -> None:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    if not is_legacy_softmask_state(state):
        raise SystemExit(f"{src} is not a legacy soft-mask checkpoint")
    pool = int(ckpt.get("pool_size", 3))
    new_state = drop_legacy_softmask_channels(state, pool_size=pool)
    out = dict(ckpt)
    out["model_state_dict"] = new_state
    if "inp_size" in ckpt:
        out["inp_size"] = int(ckpt["inp_size"]) - len(LEGACY_SOFTMASK_INPUTS)
    out["onehot_channels"] = 5
    torch.save(out, dst)
    w = new_state["initial_conv.weight"]
    print(f"{src} -> {dst}: initial_conv {tuple(state['initial_conv.weight'].shape)} -> "
          f"{tuple(w.shape)}, pre_lstm {tuple(state['pre_lstm.weight'].shape)} -> "
          f"{tuple(new_state['pre_lstm.weight'].shape)}, inp_size {out.get('inp_size')}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
