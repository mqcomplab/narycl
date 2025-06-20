import shutil
from pathlib import Path
import typing as tp
import subprocess
from uuid import uuid4

import jinja2


class Renderer:
    def __init__(
        self,
        unique_id: tp.Optional[str] = None,
        output_dir: tp.Optional[Path] = None,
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
        if output_dir is None:
            output_dir = Path(Path.home(), ".local", "share", "narycl", "created-ds")
        if tmp_dir is None:
            tmp_dir = Path(Path.home(), ".local", "share", "narycl", "tmp-ds-parts")

        scripts_dir = scripts_dir / f"{out_ds_name}-{unique_id}"
        scripts_dir.mkdir(exist_ok=False, parents=True)
        self._scripts_dir = scripts_dir

        output_dir = output_dir / f"{out_ds_name}-{unique_id}"
        output_dir.mkdir(exist_ok=False, parents=True)
        self._output_dir = output_dir

        tmp_dir = tmp_dir / f"{out_ds_name}-{unique_id}"
        tmp_dir.mkdir(exist_ok=False, parents=True)
        self._tmp_dir = tmp_dir

    def cleanup(self) -> None:
        shutil.rmtree(self._tmp_dir)
        # Remove the output dir if it is empty
        try:
            self._output_dir.rmdir()
        except OSError:
            pass

    def render_dssplit(self, ds_path: Path, splits_num: int) -> Path:
        return self._render(
            "dssplit",
            splits_num=splits_num,
            splits_dir=str(self._tmp_dir),
            ds_path=str(ds_path),
        )

    def render_dsmut(
        self,
        descriptors_cov_path: Path,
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
            descriptors_cov_path=str(descriptors_cov_path),
        )

    def render_dsmerge(self) -> Path:
        return self._render(
            "dsmerge", splits_dir=str(self._tmp_dir), output_dir=str(self._output_dir)
        )

    def render_dscleanup(self) -> Path:
        return self._render("dscleanup", splits_dir=str(self._tmp_dir))

    def _render(self, script_name: str, **kwargs: tp.Any) -> Path:
        text = self._env.get_template(f"{script_name}.jinja").render(
            **kwargs,
        )
        path = self._scripts_dir / script_name
        path.write_text(text)
        return path


splits_num = 10
mut_workers_num = 2
muts_num = 10
maha_threshold = 8
descriptors_cov_path = Path("./path/to/descriptors/cov")

# Just obtain the descriptor names from the covariance matrix directly
out_ds_name = "dsmut"
in_ds_path = Path("./path/to/ds").resolve()
renderer = Renderer(out_ds_name=out_ds_name)
script_name = "dssplit.slurm.sh"

start_script_path = renderer.render_dssplit(in_ds_path, splits_num)
mut_script_path = renderer.render_dsmut(
    descriptors_cov_path,
    maha_threshold=maha_threshold,
    muts_num=muts_num,
    mut_workers_num=mut_workers_num,
)
merge_script_path = renderer.render_dsmerge()
cleanup_script_path = renderer.render_dscleanup()

job_ids: tp.List[str] = []

try:
    out = subprocess.run(
        ["sbatch", start_script_path.name],
        capture_output=True,
        text=True,
        check=True,
        cwd=start_script_path.parent,
    )
    job_ids.append(out.stdout.split()[-1])

    for i in range(splits_num):
        out = subprocess.run(
            [
                "sbatch",
                f"--dependency=afterok:{job_ids[0]}",
                mut_script_path.name,
                str(i),
            ],
            capture_output=True,
            text=True,
            check=True,
            cwd=mut_script_path.parent,
        )
        job_ids.append(out.stdout.split()[-1])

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
    job_ids.append(out.stdout.split()[-1])

    out = subprocess.run(
        [
            "sbatch",
            f"--dependency=afterok:{job_ids[-1]}",
            cleanup_script_path.name,
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=cleanup_script_path.parent,
    )
except subprocess.SubprocessError:
    print("Output of failed jobs:")
    print(out.stderr)
    print(out.stdout)
    print(f"Cancelling all jobs {job_ids}")
    out = subprocess.run(["scancel"] + job_ids, capture_output=True, text=True)
    print(out.stderr)
    print(out.stdout)
    print("Cleanup")
    renderer.cleanup()
print("Done!")
