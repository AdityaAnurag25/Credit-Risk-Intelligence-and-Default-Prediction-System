"""Guard tests that keep the documentation true to the repository.

- The README's model performance table matches models/champion_metadata.json at the
  precision it displays.
- Every relative link and image in README.md, docs/ and reports/ points at a file
  that exists (and, for links into Markdown files, at a heading that exists).
- Every `make <target>` the README and RUNBOOK mention is a Makefile target, and the
  README's usage table lists every Makefile target.
"""

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
RUNBOOK = REPO_ROOT / "docs" / "RUNBOOK.md"
METADATA = REPO_ROOT / "models" / "champion_metadata.json"
MAKEFILE = REPO_ROOT / "Makefile"

DOC_FILES = sorted(
    [README, *(REPO_ROOT / "docs").rglob("*.md"), *(REPO_ROOT / "reports").glob("*.md")]
)

FENCED_BLOCK = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]+)`")
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
MAKE_COMMAND = re.compile(r"(?<![\w-])make ([a-z][\w-]*)")
MAKEFILE_TARGET = re.compile(r"^([a-zA-Z][\w-]*):(?!=)", re.MULTILINE)


def _section(markdown: str, heading: str) -> str:
    """Text of the `## heading` section, up to the next level-2 heading."""
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", markdown, re.M | re.S)
    assert match, f"README has no '## {heading}' section"
    return match.group(1)


def _table_value(section: str, label: str) -> str:
    """Second cell of the table row whose first cell is `label`."""
    match = re.search(rf"^\| {re.escape(label)} \| ([^|]+) \|$", section, re.MULTILINE)
    assert match, f"no table row for {label!r}"
    return match.group(1).strip()


def _matches_at_displayed_precision(displayed: str, actual: float) -> bool:
    decimals = len(displayed.split(".")[1])
    return f"{actual:.{decimals}f}" == displayed


def _github_anchor(heading: str) -> str:
    slug = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return slug.replace(" ", "-")


def _anchors(markdown_path: Path) -> set[str]:
    text = FENCED_BLOCK.sub("", markdown_path.read_text())
    return {_github_anchor(h) for h in re.findall(r"^#{1,6} (.+)$", text, re.MULTILINE)}


def _code_text(markdown: str) -> str:
    """Fenced blocks and inline code spans: where shell commands appear."""
    fenced = FENCED_BLOCK.findall(markdown)
    inline = INLINE_CODE.findall(FENCED_BLOCK.sub("", markdown))
    return "\n".join(fenced + inline)


def _makefile_targets() -> set[str]:
    return set(MAKEFILE_TARGET.findall(MAKEFILE.read_text()))


@pytest.fixture(scope="module")
def metadata() -> dict:
    return json.loads(METADATA.read_text())


@pytest.fixture(scope="module")
def performance_section() -> str:
    return _section(README.read_text(), "Model performance")


@pytest.mark.parametrize(
    ("label", "key"),
    [
        ("ROC-AUC", "test_auc"),
        ("KS statistic", "test_ks"),
        ("Gini coefficient", "test_gini"),
    ],
)
def test_readme_metric_matches_champion_metadata(performance_section, metadata, label, key):
    displayed = _table_value(performance_section, label)
    assert _matches_at_displayed_precision(displayed, metadata[key]), (
        f"README shows {label} = {displayed}, champion metadata has {metadata[key]}"
    )


def test_readme_calibrated_brier_matches_champion_metadata(performance_section, metadata):
    displayed = _table_value(performance_section, "Brier score, raw → isotonic-calibrated")
    calibrated = displayed.split("→")[1].strip()
    assert _matches_at_displayed_precision(calibrated, metadata["brier"]), (
        f"README shows calibrated Brier {calibrated}, champion metadata has {metadata['brier']}"
    )


def test_readme_model_comparison_champion_row_matches_metadata(performance_section, metadata):
    row = re.search(r"^\| \*\*XGBoost\*\*.*$", performance_section, re.MULTILINE)
    assert row, "model comparison table has no XGBoost row"
    cells = [cell.strip().strip("*") for cell in row.group(0).strip("|").split("|")]
    auc, ks, gini, brier = cells[1:5]
    assert _matches_at_displayed_precision(auc, metadata["test_auc"])
    assert _matches_at_displayed_precision(ks, metadata["test_ks"])
    assert _matches_at_displayed_precision(gini, metadata["test_gini"])
    assert _matches_at_displayed_precision(brier.split("→")[1].strip(), metadata["brier"])


def test_readme_names_the_champion_version(performance_section, metadata):
    assert f"Champion **v{metadata['model_version']}**" in performance_section


def test_readme_policy_matches_champion_metadata(metadata):
    policy = _section(README.read_text(), "Decision policy")
    thresholds = metadata["decision_thresholds"]
    assert f"PD < {thresholds['approve_below']:.2f}" in policy
    assert f"PD ≥ {thresholds['reject_above']:.2f}" in policy
    edges = " / ".join(f"{edge:.2f}" for edge in metadata["risk_band_edges"])
    assert edges in policy


@pytest.mark.parametrize("doc", DOC_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_relative_links_resolve(doc):
    text = FENCED_BLOCK.sub("", doc.read_text())
    broken = []
    for target in MARKDOWN_LINK.findall(text):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target):  # http:, https:, mailto:
            continue
        path_part, _, anchor = target.partition("#")
        resolved = (doc.parent / path_part).resolve() if path_part else doc
        missing_anchor = bool(anchor) and resolved.suffix == ".md"
        if not resolved.exists() or (missing_anchor and anchor not in _anchors(resolved)):
            broken.append(target)
    assert not broken, f"{doc.relative_to(REPO_ROOT)} has broken links: {broken}"


@pytest.mark.parametrize("doc", [README, RUNBOOK], ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_documented_make_targets_exist(doc):
    mentioned = set(MAKE_COMMAND.findall(_code_text(doc.read_text())))
    assert mentioned, f"{doc.name} mentions no make targets"
    missing = mentioned - _makefile_targets()
    assert not missing, f"{doc.relative_to(REPO_ROOT)} mentions unknown make targets: {missing}"


def test_readme_usage_table_lists_every_make_target():
    usage = _section(README.read_text(), "Usage")
    listed = set(re.findall(r"^\| `make ([\w-]+)` \|", usage, re.MULTILINE))
    assert listed == _makefile_targets()
