from fire_ocean import __version__
from fire_ocean.cli import main


def test_version_consistency():
    assert __version__ == "0.1.0"


def test_zero_weight_command(capsys):
    assert main(["zero-weight"]) == 0
    out = capsys.readouterr().out
    assert "learned parameters: 0" in out
