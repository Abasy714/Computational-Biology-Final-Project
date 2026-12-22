from pathlib import Path

from evosim import main

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


def test_fixed_command_writes_csv_and_plot(tmp_path):
    code = main(["fixed", "--N", "50", "--p0", "0.5", "--generations", "30", "--replicates", "3",
                 "--seed", "1", "--out", str(tmp_path)])
    assert code == 0
    assert (tmp_path / "fixed_frequencies.csv").exists()
    assert (tmp_path / "fixed.png").exists()


def test_alleles_command(tmp_path, capsys):
    main(["alleles", "--N", "200", "--generations", "20", "--alleles", str(EXAMPLES / "alleles_selection.yaml"),
          "--seed", "1", "--no-plot", "--out", str(tmp_path)])
    assert "beneficial" in capsys.readouterr().out
    assert (tmp_path / "alleles_frequencies.csv").exists()


def test_demes_command(tmp_path, capsys):
    main(["demes", str(EXAMPLES / "split_migration.yaml"), "--replicates", "2", "--seed", "1",
          "--no-plot", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "population A" in out and "population B" in out
    assert (tmp_path / "demes_frequencies.csv").exists()


def test_demes_timeline_only(tmp_path, capsys):
    main(["demes", str(EXAMPLES / "pulse_merge.yaml"), "--timeline", "--out", str(tmp_path)])
    assert "C: exists from generation 451" in capsys.readouterr().out
    assert not (tmp_path / "demes_frequencies.csv").exists()


def test_seed_makes_runs_repeatable(tmp_path):
    for name in ("a", "b"):
        main(["fixed", "--N", "40", "--p0", "0.3", "--generations", "50", "--seed", "9",
              "--no-plot", "--out", str(tmp_path), "--prefix", name])
    assert (tmp_path / "a_frequencies.csv").read_text() == (tmp_path / "b_frequencies.csv").read_text()
