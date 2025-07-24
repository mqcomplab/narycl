import subprocess
from copy import deepcopy
from pathlib import Path
import sys
from uuid import uuid4
import shutil
import typing as tp

import jinja2
from typer import Abort

from narycl.console import console


# For now only supports slurm scheduler
def send_to_scheduler(
    cluster: str, gpu: str, name: str, hours: int, unique_id: str
) -> None:
    if cluster == "hpg":
        assert gpu in ["2080ti", "b200", "l4", ""]
        if gpu == "b200":
            partition = "hpg-b200"
        elif gpu == "l4":
            partition = "hpg-turin"
        else:
            partition = "gpu"
    else:
        partition = ""
        console.print(f"Unknown cluster {cluster}", style="red")
        raise Abort()

    gpu = f"{gpu}:1" if gpu else "1"

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(Path(__file__).parent / "templates/"),
        undefined=jinja2.StrictUndefined,
        autoescape=jinja2.select_autoescape(),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    arg_list = sys.argv[1:]
    for j, arg in enumerate(deepcopy(arg_list)):
        # TODO: re-introduce quotes in strings
        if arg == "--hpg":
            arg_list[j] = ""
        if arg == "--gpu":
            arg_list[j] = ""
            arg_list[j + 1] = ""
    args = " ".join(arg_list)
    tmpl = env.get_template(f"{cluster}.slurm.sh.jinja").render(
        name=name,
        gpu=gpu,
        args=args,
        unique_id=unique_id,
        partition=partition,
        hours=hours,
    )
    j = 0
    input_root = Path(Path.home(), ".local", "share", "narycl", "sched-scripts")
    input_root.mkdir(exist_ok=True, parents=True)
    input_dir = input_root / f"{unique_id}_v{j}"
    while input_dir.is_dir():
        j += 1
        input_dir = input_root / f"{unique_id}_v{j}"
    input_dir.mkdir(exist_ok=False, parents=True)
    input_fpath = input_dir / f"{cluster}.slurm.sh"
    input_fpath.write_text(tmpl)
    console.print("Launching batch script ...")
    subprocess.run(["sbatch", str(input_fpath)], cwd=input_dir, check=True)


class ScriptRenderer:
    def __init__(
        self,
        unique_id: tp.Optional[str] = None,
        out_ds_dir: tp.Optional[Path] = None,
        scripts_dir: tp.Optional[Path] = None,
        tmp_dir: tp.Optional[Path] = None,
        out_ds_name: str = "dsmut",
    ) -> None:
        if unique_id is None:
            unique_id = str(uuid4()).split("-")[-1]
        self._env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(Path(__file__).parent / "templates"),
            undefined=jinja2.StrictUndefined,
            autoescape=jinja2.select_autoescape(),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        if scripts_dir is None:
            scripts_dir = Path(
                Path.home(), ".local", "share", "narycl", "sched-scripts"
            )
        if out_ds_dir is None:
            out_ds_dir = Path(Path.home(), ".local", "share", "narycl", "created-ds")
        if tmp_dir is None:
            tmp_dir = Path(Path.home(), ".local", "share", "narycl", "tmp-ds-parts")

        self._suffix = f"{out_ds_name}-{unique_id}"
        scripts_dir = scripts_dir / self._suffix
        scripts_dir.mkdir(exist_ok=False, parents=True)
        self._scripts_dir = scripts_dir

        out_ds_dir = out_ds_dir / self._suffix
        out_ds_dir.mkdir(exist_ok=False, parents=True)
        self._out_ds_dir = out_ds_dir

        tmp_dir = tmp_dir / self._suffix
        tmp_dir.mkdir(exist_ok=False, parents=True)
        self._tmp_dir = tmp_dir

    @property
    def suffix(self) -> str:
        return self._suffix

    def cleanup(self) -> None:
        shutil.rmtree(self._tmp_dir)
        # Remove the output dir if it is empty
        try:
            self._out_ds_dir.rmdir()
        except OSError:
            pass

    def render_dssplit(
        self, in_ds_path: tp.Optional[Path], in_ds_id: str, splits_num: int
    ) -> Path:
        return self._render(
            "dssplit",
            in_ds_path=str(in_ds_path) if in_ds_path is not None else None,
            in_ds_id=in_ds_id,
            splits_num=splits_num,
            splits_dir=str(self._tmp_dir),
        )

    def render_dsmut(
        self,
        cov_path: tp.Optional[Path],
        cov_id: str,
        maha_threshold: float,
        muts_num: int,
        mut_workers_num: int,
    ) -> Path:
        return self._render(
            "dsmut",
            splits_dir=str(self._tmp_dir),
            muts_num=muts_num,
            mut_workers_num=mut_workers_num,
            maha_threshold=maha_threshold,
            cov_path=str(cov_path) if cov_path is not None else None,
            cov_id=cov_id,
        )

    def render_dsmerge(self) -> Path:
        return self._render(
            "dsmerge", splits_dir=str(self._tmp_dir), out_ds_dir=str(self._out_ds_dir)
        )

    def _render(self, script_name: str, **kwargs: tp.Any) -> Path:
        fname = f"{script_name}.slurm.sh"
        text = self._env.get_template(f"{fname}.jinja").render(
            name=f"{script_name}-{self._suffix}",
            **kwargs,
        )
        path = self._scripts_dir / fname
        path.write_text(text)
        return path


def send_ds_creation_jobs(
    cluster: str,
    splits_num: int,
    mut_workers_num: int,
    muts_num: int,
    maha_threshold: float,
    cov_path: tp.Optional[Path],
    cov_id: str,
    out_ds_name: str,
    in_ds_path: tp.Optional[Path],
    in_ds_id: str,
) -> None:
    if in_ds_path is not None and in_ds_id:
        console.print("--ds-path and --ds-id are mutually exclusive")
        raise Abort()

    if in_ds_path is None and not in_ds_id:
        in_ds_id = "full-unlabeled-salsa"

    if cov_path is not None and cov_id:
        console.print("cov_path and cov_id are mutually exclusive")
        raise Abort()
    if cov_path is None and not cov_id:
        cov_id = "chembl-salsa"

    if cluster != "hpg":
        console.print(f"Unknown cluster {cluster}", style="red")
        raise Abort()
    renderer = ScriptRenderer(out_ds_name=out_ds_name)
    start_script_path = renderer.render_dssplit(in_ds_path, in_ds_id, splits_num)
    mut_script_path = renderer.render_dsmut(
        cov_path=cov_path,
        cov_id=cov_id,
        maha_threshold=maha_threshold,
        muts_num=muts_num,
        mut_workers_num=mut_workers_num,
    )
    merge_script_path = renderer.render_dsmerge()

    job_ids: list[str] = []

    try:
        console.print("Scheduling split job (0)")
        out = subprocess.run(
            ["sbatch", start_script_path.name],
            capture_output=True,
            text=True,
            check=True,
            cwd=start_script_path.parent,
        )
        stdout = out.stdout
        job_ids.append(stdout.split()[-1])
        console.print(stdout)

        console.print(f"Scheduling mutation jobs (1-{splits_num + 1})")
        for i in range(splits_num):
            out = subprocess.run(
                [
                    "sbatch",
                    f"--dependency=afterok:{job_ids[0]}",
                    f"--job-name={str(i).zfill(3)}-{renderer.suffix}",
                    f"--output={str(i).zfill(3)}-{renderer.suffix}.slurm.out",
                    mut_script_path.name,
                    str(i),
                ],
                capture_output=True,
                text=True,
                check=True,
                cwd=mut_script_path.parent,
            )
            stdout = out.stdout
            job_ids.append(stdout.split()[-1])
            console.print(stdout)

        console.print(f"Scheduling merge job ({splits_num + 2})")
        colon_sep_mut_job_ids: str = ":".join(job_ids[1:])
        out = subprocess.run(
            [
                "sbatch",
                f"--dependency=afterok:{colon_sep_mut_job_ids}",
                merge_script_path.name,
            ],
            capture_output=True,
            text=True,
            check=True,
            cwd=merge_script_path.parent,
        )
        stdout = out.stdout
        job_ids.append(stdout.split()[-1])
        console.print(stdout)
    except subprocess.SubprocessError:
        console.print("Output of failed jobs:", style="red")
        console.print(out.stderr)
        console.print(out.stdout)
        console.print(f"Cancelling all jobs {job_ids}", style="red")
        out = subprocess.run(["scancel"] + job_ids, capture_output=True, text=True)
        console.print(out.stderr)
        console.print(out.stdout)
        console.print("Cleaning up", style="red")
        renderer.cleanup()
        raise Abort()
    console.print("Done scheduling jobs!")
