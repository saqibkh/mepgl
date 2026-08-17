"""Packaging contracts for optional plotting support."""

import tomllib
from pathlib import Path


def test_plotting_dependencies_are_not_base_requirements() -> None:
    pyproject_path = Path(__file__).parents[1] / "pyproject.toml"
    with pyproject_path.open("rb") as file:
        project = tomllib.load(file)["project"]

    plotting = {"matplotlib", "scipy", "tqdm"}
    assert plotting.isdisjoint(project["dependencies"])
    assert plotting == set(project["optional-dependencies"]["plot"])
