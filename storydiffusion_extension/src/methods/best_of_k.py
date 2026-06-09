from dataclasses import dataclass
from PIL import Image


@dataclass
class CandidateResult:
    image: Image.Image
    seed: int
    score: float
    details: dict


def simple_candidate_score(image: Image.Image) -> float:
    # scor dummy stabil
    return 0.0


def select_best_candidate(candidates: list[CandidateResult]) -> CandidateResult:
    if not candidates:
        raise ValueError("Nu există candidați pentru selecție.")

    return max(candidates, key=lambda c: c.score)