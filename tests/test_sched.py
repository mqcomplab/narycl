# NOTE: AI written test file
import subprocess
import typing as tp
from pathlib import Path

import pytest
from typer import Abort

from narycl.sched import ScriptRenderer, send_to_scheduler, send_ds_creation_jobs


class FakeRun:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str], **kwargs: tp.Any) -> tp.Any:
        self.calls.append(args)
        return subprocess.CompletedProcess(args, 0, "Submitted batch job 7", "")


def test_script_renderer(tmp_path: Path) -> None:
    renderer = ScriptRenderer(
        unique_id="abc",
        out_ds_dir=tmp_path / "out",
        scripts_dir=tmp_path / "scripts",
        tmp_dir=tmp_path / "tmp",
    )
    assert renderer.suffix == "dsmut-abc"
    paths = [
        renderer.render_dssplit(None, "micro-salsa", 2),
        renderer.render_dsmut(None, "chembl-salsa", 7.0, 3, 2),
        renderer.render_dsmerge(),
    ]
    assert all(p.is_file() for p in paths)
    renderer.cleanup()
    assert not (tmp_path / "tmp" / "dsmut-abc").exists()
    assert not (tmp_path / "out" / "dsmut-abc").exists()


def test_send_to_scheduler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_run = FakeRun()
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("sys.argv", ["narycl", "train", "--hpg", "--gpu", "l4"])
    send_to_scheduler("hpg", "l4", "job", 2, "abc")
    script = tmp_path / "Sched" / "narycl" / "abc_v0" / "hpg.slurm.sh"
    assert script.is_file()
    assert fake_run.calls == [["sbatch", str(script)]]
    with pytest.raises(Abort):
        send_to_scheduler("other", "", "job", 2, "abc")


def test_send_ds_creation_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_run = FakeRun()
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kwargs: dict[str, tp.Any] = dict(
        cluster="hpg",
        splits_num=2,
        mut_workers_num=1,
        muts_num=2,
        maha_threshold=7.0,
        cov_path=None,
        cov_id="",
        out_ds_name="test",
        in_ds_path=None,
        in_ds_id="",
    )
    send_ds_creation_jobs(**kwargs)
    # One split job, one mutation job per split, and one merge job
    assert len(fake_run.calls) == 4
    assert fake_run.calls[-1][1] == "--dependency=afterok:7:7"
    with pytest.raises(Abort):
        send_ds_creation_jobs(**{**kwargs, "cluster": "other"})
    with pytest.raises(Abort):
        send_ds_creation_jobs(**{**kwargs, "cov_path": tmp_path, "cov_id": "x"})
