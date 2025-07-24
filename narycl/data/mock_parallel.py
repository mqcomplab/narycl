# type: ignore
# Taken from
# https://stackoverflow.com/questions/10434593/dummyexecutor-for-pythons-futures
from concurrent.futures import Executor
from threading import Lock
from functools import partial


class DummyFuture:
    def __init__(self, calculation) -> None:
        self.calculation = calculation

    def result(self, timeout=None):
        return self.calculation()

    def cancel(self):
        pass


class DummyExecutor(Executor):

    def __init__(self, num_workers: int = 0):
        self._shutdown = False
        self._shutdown_lock = Lock()

    def submit(self, fn, /, *args, **kwargs):
        with self._shutdown_lock:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after shutdown")

            return DummyFuture(partial(fn, *args, **kwargs))

    def shutdown(self, wait=True, *, cancel_futures=False):
        with self._shutdown_lock:
            self._shutdown = True
