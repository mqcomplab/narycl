import subprocess
from copy import deepcopy
from pathlib import Path
import sys

from rich.console import Console
import jinja2
from typer import Abort


console = Console()


# For now only supports slurm scheduler
def send_to_scheduler(
    cluster: str, gpu: str, name: str, unique_id: str
) -> None:
    if cluster == "hpg":
        assert gpu in ["a100", "2080ti", ""]
    else:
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
            arg_list[j + 1] = ""
        if arg == "--gpu":
            arg_list[j] = ""
            arg_list[j + 1] = ""
    args = " ".join(arg_list)
    tmpl = env.get_template(f"{cluster}.slurm.sh.jinja").render(
        name=name,
        gpu=gpu,
        args=args,
        unique_id=unique_id,
    )
    j = 0
    input_root = Path(Path.home(), ".local", "share", "narycl", "train-inputs")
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
    sys.exit(0)
