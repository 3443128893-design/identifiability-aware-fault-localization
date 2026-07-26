from pathlib import Path


def test_expected_project_directories_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    for relative in ("configs", "data", "docs", "models", "results", "scripts", "src"):
        assert (root / relative).is_dir()

