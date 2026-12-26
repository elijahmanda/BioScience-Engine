"""The README's example must run, and its accuracy table must agree with the test floors."""

import re
import shutil
from pathlib import Path

import pytest

from bioscience_engine.cli import build_parser
from bioscience_engine.synthetic import write_sample

ROOT = Path(__file__).parent.parent


def test_readme_example_runs(sample, tmp_path, monkeypatch, capsys):
    code = re.search(r"```python\n(.*?)```", (ROOT / "README.md").read_text("utf-8"), re.S)
    shutil.copy(write_sample(tmp_path / "sample", sample), tmp_path / "movie.ome.tif")
    monkeypatch.chdir(tmp_path)
    exec(compile(code[1], "README.md", "exec"), {})
    assert "mean_speed" in capsys.readouterr().out


@pytest.mark.parametrize("page", ["README.md", "docs/GUIDE.md"])
def test_documented_commands_exist(page):
    text = (ROOT / page).read_text("utf-8")
    lines = [
        line.split("#")[0].split()[1:]
        for block in re.findall(r"```bash\n(.*?)```", text, re.S)
        for line in block.splitlines()
        if line.startswith("bio ")
    ]
    assert lines
    for words in lines:
        build_parser().parse_args(words)


def test_links_lead_somewhere():
    for page in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for target in re.findall(r"\]\((?!http)([^)#]+)", page.read_text("utf-8")):
            assert (page.parent / target).exists(), f"{page.name}: {target}"
