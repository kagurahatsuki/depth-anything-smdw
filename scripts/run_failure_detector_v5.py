from pathlib import Path

from run_failure_detector_v3 import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            default_operating_profile="recall_preserving",
            default_output=Path("outputs/failure_detector_v5"),
            detector_version="V5",
            default_v5_config=Path("models/failure_detector_v5.json"),
        )
    )
