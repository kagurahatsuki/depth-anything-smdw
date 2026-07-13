from pathlib import Path

from run_failure_detector_v3 import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            default_profile_config=Path(
                "models/failure_detector_v4_operating_profiles.json"
            ),
            default_operating_profile="balanced",
            default_output=Path("outputs/failure_detector_v4"),
            detector_version="V4",
        )
    )
