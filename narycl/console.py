r"""Global location for the console"""

from rich.console import Console

console = Console()


def get_console(verbose: bool = True) -> Console:
    return Console(quiet=not verbose)
