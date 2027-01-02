import hashlib
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from typing import Any

import numpy as np

from homr.simple_logging import eprint
from homr.staff_parsing import add_image_into_tr_omr_canvas
from homr.transformer.configs import Config, default_config
from homr.transformer.vocabulary import Vocabulary
from training.transformer.image_utils import (
    distort_image,
    ndarray_to_tensor,
    pad_to_3_dims,
    prepare_for_tensor,
    random_staff_crop,
    read_crop_info,
    read_image_to_ndarray,
)
from training.transformer.training_vocabulary import (
    DecoderBranches,
    max_ledger_lines,
    read_tokens,
    to_decoder_branches,
)

script_location = os.path.dirname(os.path.realpath(__file__))

git_root = os.path.join(script_location, "..", "..")

label_names = ["rhythms", "positions", "lifts", "pitchs", "articulations", "slurs"]

MAX_ALLOWED_LEDGER_LINES = 5


class DataLoader:
    def __init__(
        self,
        corpus_list: list[str],
        config: Config,
        is_validation: bool = False,
    ) -> None:
        self.corpus_list = self._add_mask_steps(corpus_list)
        self.vocab = Vocabulary()
        self.config = config
        self.is_validation = is_validation

    def _add_mask_steps(self, corpus_list: list[str]) -> Any:
        result = []
        for entry in corpus_list:
            image, token_file = entry.strip().split(",")
            result.append({"image": image, "tokens": token_file})
        return result

    def __len__(self) -> int:
        return len(self.corpus_list)

    def _read_tokens(self, path: str) -> DecoderBranches:
        tokens = read_tokens(path)
        return to_decoder_branches(tokens)

    def _read_sample(self, idx: int) -> tuple[Any, str, Any]:
        for offset in range(len(self)):
            entry = self.corpus_list[(idx + offset) % len(self)]
            sample_filepath = os.path.join(git_root, entry["image"])
            try:
                return entry, sample_filepath, read_image_to_ndarray(sample_filepath)
            except ValueError:
                if self.is_validation:
                    # Another sample in its place would count twice in the score
                    raise
                eprint(f"Warning: skipping corrupted image {sample_filepath}")
        raise ValueError("None of the images in the dataset can be read")

    def __getitem__(self, idx: int) -> Any:
        entry, sample_filepath, img = self._read_sample(idx)

        if self.is_validation:
            state = random.getstate()
            np_state = np.random.get_state()
            random.seed(idx)
            np.random.seed(idx)

        crop_info = read_crop_info(sample_filepath)
        if crop_info is not None:
            img = random_staff_crop(img, crop_info)
        img = distort_image(img, allow_occlusions=not self.is_validation)
        img = add_image_into_tr_omr_canvas(img)

        if self.is_validation:
            random.setstate(state)
            np.random.set_state(np_state)

        img = prepare_for_tensor(img)
        sample_img = ndarray_to_tensor(img)
        sample_img = pad_to_3_dims(sample_img)

        tokens_full_filepath = entry["tokens"]
        tokens = self._read_tokens(tokens_full_filepath)

        # Remember to extend label_names if you add something to the results
        result = {
            "inputs": sample_img,
            "rhythms": tokens.rhythms,
            "pitchs": tokens.pitchs,
            "lifts": tokens.lifts,
            "positions": tokens.positions,
            "articulations": tokens.articulations,
            "slurs": tokens.slurs,
            "mask": tokens.mask,
        }
        return result


def _filter_valid_samples(samples: list[str]) -> list[str]:
    # Filter out samples whose notes require more than the allowed number of ledger lines.
    # MuseScore in these cases might decide to change the clef and then we get a mismatch
    # between what is visible on the image and the ground truth
    valid_samples: list[str] = []
    filter_count = 0
    too_long_count = 0
    for entry in samples:
        image, token_file = entry.strip().split(",")
        tokens = read_tokens(token_file)
        if len(tokens) > default_config.max_seq_len - 2:
            too_long_count += 1
            continue
        if max_ledger_lines(tokens) > MAX_ALLOWED_LEDGER_LINES:
            filter_count += 1
            continue
        valid_samples.append(entry)

    if filter_count > 0:
        eprint(f"Filtered out {filter_count} samples with too many ledger lines")
    if too_long_count > 0:
        eprint(f"Filtered out {too_long_count} samples with sequences longer than max_seq_len")
    return valid_samples


def source_id(sample: str) -> str:
    """The score a sample was cut from. The staffs of a score must not be split between
    training and validation.

    Lieder, PDMX and MuseTrainer store all staffs in a flat folder as <score>-<page>-<staff>.png,
    Grandstaff and PrIMuS have a folder for each score (with its transpositions).
    """
    image = PurePosixPath(sample.strip().split(",")[0].replace("\\", "/"))
    if image.parent.name == "flat":
        return str(image.parent / re.sub(r"-\d+-\d+$", "", image.stem))
    return str(image.parent)


def split_by_source(samples: list[str], val_split: float) -> tuple[list[str], list[str]]:
    """Returns training and validation samples. The scores for validation are picked by the hash
    of their name, so the order of the index has no influence on the split."""
    groups: dict[str, list[str]] = {}
    for sample in samples:
        groups.setdefault(source_id(sample), []).append(sample)
    by_hash = sorted(groups, key=lambda name: hashlib.sha256(name.encode()).hexdigest())
    validation_sources: set[str] = set()
    missing = int(len(samples) * val_split)
    for name in by_hash:
        if missing <= 0:
            break
        validation_sources.add(name)
        missing -= len(groups[name])
    training = [s for s in samples if source_id(s) not in validation_sources]
    validation = [s for s in samples if source_id(s) in validation_sources]
    return training, validation


def _has_readable_image(sample: str) -> bool:
    try:
        read_image_to_ndarray(os.path.join(git_root, sample.strip().split(",")[0]))
        return True
    except ValueError:
        return False


def _filter_readable_images(samples: list[str]) -> list[str]:
    with ThreadPoolExecutor() as pool:
        readable = list(pool.map(_has_readable_image, samples))
    result = [s for s, ok in zip(samples, readable, strict=True) if ok]
    if len(result) < len(samples):
        eprint(
            f"Filtered out {len(samples) - len(result)} validation samples with corrupted images"
        )
    if samples and not result:
        raise ValueError("None of the validation images can be read")
    return result


def load_dataset(samples: list[str], config: Config, val_split: float = 0.0) -> dict[str, Any]:
    samples = _filter_valid_samples(samples)
    training_list, validation_list = split_by_source(samples, val_split)
    validation_list = _filter_readable_images(validation_list)

    eprint(
        "Training with "
        + str(len(training_list))
        + " and validating with "
        + str(len(validation_list))
    )
    return {
        "train": DataLoader(
            training_list,
            config,
            is_validation=False,
        ),
        "train_list": training_list,
        "validation": DataLoader(
            validation_list,
            config,
            is_validation=True,
        ),
        "validation_list": validation_list,
    }
