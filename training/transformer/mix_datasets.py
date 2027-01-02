from typing import Any

import numpy as np


def _calc_number_of_files_to_take(
    data_sources: list[dict[str, Any]], number_of_files: int
) -> list[int]:
    """Share out number_of_files by weight. A source which runs out passes its share on to the
    others, and asking for more files than there are takes all of them."""
    files_to_take = [0 for _ in data_sources]
    data_sources = [dict(s) for s in data_sources if s["len"] > 0 and s["weight"] > 0]
    number_of_files = min(number_of_files, sum(s["len"] for s in data_sources))
    while number_of_files > 0:
        total_weight = sum([s["weight"] for s in data_sources])
        number_of_files_per_source = [
            int(number_of_files * s["weight"] / total_weight) for s in data_sources
        ]
        number_of_files_per_source[-1] = number_of_files - sum(number_of_files_per_source[:-1])

        for source, share in zip(data_sources, number_of_files_per_source, strict=True):
            n = min(share, source["len"])
            number_of_files -= n
            files_to_take[source["id"]] += n
            source["len"] -= n

        data_sources = [s for s in data_sources if s["len"] > 0]
    return files_to_take


def _take_all_training_sets(indexes: list[list[str]]) -> list[str]:
    train_index = []
    for index in indexes:
        train_index += index
    np.random.shuffle(train_index)
    return train_index


def mix_training_sets(
    data_sources: list[list[str]], weights: list[float], number_of_files: int
) -> list[str]:
    # We want the training and validation sets to be the same for each run
    # if the input hasn't changed and therefore set the seed here.
    np.random.seed(1720697007)
    for data_source in data_sources:
        np.random.shuffle(data_source)
    if number_of_files < 0:
        return _take_all_training_sets(data_sources)
    number_of_files_per_index = _calc_number_of_files_to_take(
        [
            {"len": len(index), "weight": weights[i], "id": i}
            for i, index in enumerate(data_sources)
        ],
        number_of_files,
    )
    mixed_source = []
    for i, data_source in enumerate(data_sources):
        mixed_source += data_source[: number_of_files_per_index[i]]
    np.random.shuffle(mixed_source)
    return mixed_source
