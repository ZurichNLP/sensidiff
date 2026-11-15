import math
import random
from dataclasses import dataclass, field
from typing import Callable, Sequence

RESAMPLES = 1000
SEED = 42
CONFIDENCE_LEVEL = 0.95


@dataclass
class Score:
    value: float
    replicates: list[float] = field(default_factory=list, repr=False)

    @property
    def margin_of_error(self) -> float:
        lower, upper = confidence_interval(self.replicates)
        return (upper - lower) / 2


def bootstrap(items: Sequence, statistic: Callable[[Sequence], float], resamples: int = RESAMPLES) -> Score:
    random_generator = random.Random(SEED)
    replicates = [
        statistic(random_generator.choices(items, k=len(items)))
        for _ in range(resamples)
    ]
    return Score(statistic(items), replicates)


def confidence_interval(replicates: Sequence[float]) -> tuple[float, float]:
    sorted_replicates = sorted(replicates)
    tail = (1 - CONFIDENCE_LEVEL) / 2
    lower_index = math.floor(tail * len(sorted_replicates))
    upper_index = math.ceil((1 - tail) * len(sorted_replicates)) - 1
    return sorted_replicates[lower_index], sorted_replicates[upper_index]


def mean_score(scores: Sequence[Score]) -> Score:
    return Score(
        value=sum(score.value for score in scores) / len(scores),
        replicates=[sum(values) / len(values) for values in zip(*(score.replicates for score in scores))],
    )


def is_significant(baseline: Score, treatment: Score) -> bool:
    """
    Paired bootstrap test: both scores need to be resampled from the same items with the same seed
    """
    differences = [t - b for b, t in zip(baseline.replicates, treatment.replicates, strict=True)]
    lower, upper = confidence_interval(differences)
    return lower > 0 or upper < 0
