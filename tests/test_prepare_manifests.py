from pathlib import Path

from scripts.prepare_manifests import sample_round_robin


class PredictableRandom:
    def shuffle(self, values: list[Path]) -> None:
        values.reverse()


def test_sample_round_robin_balances_groups() -> None:
    groups = [
        [Path("a1"), Path("a2")],
        [Path("b1"), Path("b2")],
        [Path("c1"), Path("c2")],
    ]
    selected = sample_round_robin(groups, 5, PredictableRandom())  # type: ignore[arg-type]
    assert selected == [Path("a1"), Path("b1"), Path("c1"), Path("a2"), Path("b2")]

