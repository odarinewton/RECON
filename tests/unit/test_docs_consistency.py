"""Documentation must describe the code that exists: these checks fail when they drift apart."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

import recon

ROOT = Path(__file__).resolve().parents[2]
MARKDOWN = sorted(
    p
    for p in [*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md"), *ROOT.glob("src/**/README.md")]
    if "node_modules" not in p.parts
)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", MARKDOWN, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(path):
    broken = [
        target
        for target in re.findall(r"\]\((?!https?:|#|mailto:)([^)#\s]+)", read(path))
        if not (path.parent / target).exists()
    ]
    assert broken == []


def cli_experiments() -> set[str]:
    help_text = subprocess.run(
        [sys.executable, "-m", "recon.cli", "experiment", "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return set(re.search(r"\{([^}]+)\}", help_text).group(1).split(","))


def test_every_documented_experiment_command_exists():
    available = cli_experiments()
    documented = set()
    for path in MARKDOWN:
        documented |= set(re.findall(r"recon experiment ([a-z][a-z0-9-]*)", read(path)))
    assert documented - available == set()


def test_every_experiment_command_is_documented_in_the_public_api():
    api = read(ROOT / "docs/architecture/PUBLIC_API.md")
    assert [name for name in cli_experiments() if f"recon experiment {name}" not in api] == []


def test_every_public_export_is_documented():
    api = read(ROOT / "docs/architecture/PUBLIC_API.md")
    missing = [name for name in recon.__all__ if name != "__version__" and name not in api]
    assert missing == []


def packages_with_readme():
    return sorted(p.parent for p in (ROOT / "src/recon").glob("*/README.md"))


@pytest.mark.parametrize("package", packages_with_readme(), ids=lambda p: p.name)
def test_every_module_is_described_in_its_package_readme(package):
    text = read(package / "README.md")
    modules = [m.stem for m in package.glob("*.py") if m.stem != "__init__"]
    assert [m for m in modules if f"`{m}.py`" not in text] == []


def test_supported_python_version_is_stated_once_and_agrees_everywhere():
    pinned = read(ROOT / ".python-version").strip()
    project = tomllib.loads(read(ROOT / "pyproject.toml"))["project"]["requires-python"]
    assert project == f">={pinned},<3.{int(pinned.split('.')[1]) + 1}"
    assert f"Python {pinned}" in read(ROOT / "README.md")
    workflows = "".join(read(p) for p in ROOT.glob(".github/workflows/*.yml"))
    assert "python-version-file: .python-version" in workflows
    assert workflows.count("OPENBLAS_CORETYPE: Haswell") == 2  # CI and experiments
    assert "OPENBLAS_CORETYPE=Haswell" in read(ROOT / "README.md")
    assert not re.search(r"python-version:\s*[\"']?3\.", workflows)


@pytest.mark.parametrize("path", MARKDOWN, ids=lambda p: str(p.relative_to(ROOT)))
def test_markdown_renders_without_literal_emphasis_markers_or_empty_headings(path):
    """A space after an opening ``**`` or a heading with no words are common editing slips."""
    tokens = MarkdownIt("commonmark").parse(read(path))
    problems = []
    for index, token in enumerate(tokens):
        if token.type != "inline":
            continue
        line = token.map[0] + 1
        if any("**" in child.content for child in token.children if child.type == "text"):
            problems.append(f"line {line}: literal ** (no space allowed after the opening **)")
        if tokens[index - 1].type == "heading_open" and not any(c.isalnum() for c in token.content):
            problems.append(f"line {line}: heading without text")
    assert problems == []
