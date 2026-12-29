"""Carries the weights of a model over to a larger vocabulary.

New tokens are always added to the end of a vocabulary (homr.transformer.vocabulary), so the
rows of all known tokens can be copied as they are. A new token starts as the average of the
known ones. The average is never the highest output, so until it is trained the larger
model reads exactly what the old one did.
"""

from typing import Any

import torch

GROWING_TABLES = {
    "decoder.net.rhythm_emb.emb.weight",
    "decoder.net.to_logits_rhythm.weight",
    "decoder.net.to_logits_rhythm.bias",
    "decoder.net.articulation_emb.emb.weight",
    "decoder.net.to_logits_articulations.weight",
    "decoder.net.to_logits_articulations.bias",
}
NOTE_MASK = "decoder.note_mask"
NEW_OUTPUTS = "decoder.net.to_logits_printed_"


def carry_over_weights(
    state: dict[str, torch.Tensor], model: torch.nn.Module
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """
    Returns the state to load into the model and a report of what was added.
    Raises a ValueError for any other difference in shape. Tensors the state lacks stay
    missing, except for the outputs which were added together with the new tokens.
    """
    result = dict(state)
    grown: dict[str, tuple[int, int]] = {}
    added: list[str] = []
    for name, target in model.state_dict().items():
        if name not in state:
            if name.startswith(NEW_OUTPUTS):
                result[name] = target.detach().clone()
                added.append(name)
            continue
        old = state[name]
        if old.shape == target.shape:
            continue
        can_grow = (
            name in GROWING_TABLES | {NOTE_MASK}
            and old.shape[1:] == target.shape[1:]
            and old.shape[0] < target.shape[0]
        )
        if not can_grow:
            raise ValueError(f"{name}: checkpoint {tuple(old.shape)}, model {tuple(target.shape)}")
        count = target.shape[0] - old.shape[0]
        if name == NOTE_MASK:
            new = target[old.shape[0] :].detach().to(old)
        else:
            new = old.mean(dim=0, keepdim=True).expand(count, *old.shape[1:]).clone()
        result[name] = torch.cat([old, new])
        grown[name] = (old.shape[0], target.shape[0])
    return result, {"grown": grown, "added": added}
