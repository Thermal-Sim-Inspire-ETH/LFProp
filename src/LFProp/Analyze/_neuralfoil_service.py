"""Local, batched NeuralFoil inference owned by the optimizer process."""

import os
import tempfile
import time
from contextlib import AbstractContextManager
from multiprocessing.connection import Client, Listener
from queue import Empty, Queue
from threading import Event, Lock, Thread

import numpy as np

_client = None
_client_lock = Lock()


def connect_worker(address, authkey):
    """Executor initializer: connect without initializing CUDA in the worker."""
    global _client
    _client = Client(address, family="AF_UNIX", authkey=authkey)
    _client.send("ready")


def remote_inference(model_size, device, inputs):
    if _client is None:
        return None
    with _client_lock:
        _client.send((model_size, device, inputs))
        if not _client.poll(120):
            raise RuntimeError("Shared NeuralFoil inference timed out")
        success, result = _client.recv()
    if not success:
        raise RuntimeError(result)
    return result


class NeuralFoilService(AbstractContextManager):
    """Serve worker connections; coalesce requests for up to 1 ms per batch."""

    def __enter__(self):
        self.directory = tempfile.TemporaryDirectory(prefix="lfprop-nf-")
        self.address = self.directory.name + "/inference.sock"
        self.authkey = os.urandom(32)
        self.listener = Listener(self.address, family="AF_UNIX", authkey=self.authkey)
        self.pending = Queue()
        self.handlers = []
        self.acceptor = Thread(target=self._accept, daemon=True)
        self.runner = Thread(target=self._run, daemon=True)
        self.acceptor.start()
        self.runner.start()
        return self

    def _accept(self):
        while True:
            connection = self.listener.accept()
            if connection.recv() == "stop":
                connection.close()
                return
            thread = Thread(target=self._handle, args=(connection,), daemon=True)
            self.handlers.append(thread)
            thread.start()

    def _handle(self, connection):
        try:
            while True:
                request = connection.recv()
                done = Event()
                item = [request, done, None]
                self.pending.put(item)
                done.wait()
                connection.send(item[2])
        except (EOFError, OSError):
            pass
        finally:
            connection.close()

    def _run(self):
        from ._neuralfoil_torch import _NETWORK_LOCK, _network

        while True:
            first = self.pending.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + 0.001
            while len(batch) < 48:
                try:
                    batch.append(
                        self.pending.get(timeout=max(0, deadline - time.monotonic()))
                    )
                except Empty:
                    break
            groups = {}
            for item in batch:
                groups.setdefault(tuple(item[0][:2]), []).append(item)
            for (model_size, device), items in groups.items():
                try:
                    arrays = [item[0][2] for item in items]
                    with _NETWORK_LOCK:
                        network = _network(model_size, device)
                    outputs = network(np.concatenate(arrays))
                    offset = 0
                    for item, array in zip(items, arrays):
                        item[2] = (True, outputs[offset : offset + len(array)])
                        offset += len(array)
                except Exception as error:
                    for item in items:
                        item[2] = (False, str(error))
                finally:
                    for item in items:
                        item[1].set()

    def __exit__(self, *args):
        # The executor must close first, so handlers have no outstanding requests.
        with Client(self.address, family="AF_UNIX", authkey=self.authkey) as connection:
            connection.send("stop")
        self.acceptor.join()
        self.listener.close()
        for handler in self.handlers:
            handler.join(timeout=2)
        self.pending.put(None)
        self.runner.join(timeout=125)
        self.directory.cleanup()
