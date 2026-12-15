"""Run dataset workers' surface stress recovery in the parent GPU process."""

from multiprocessing.connection import Client
from threading import Lock

from ._neuralfoil_service import NeuralFoilService

_client = None
_lock = Lock()
_device = None


def connect_stress_worker(address, authkey, device):
    global _client, _device
    _client = Client(address, family="AF_UNIX", authkey=authkey)
    _client.send("ready")
    _device = device


def shared_stress_device():
    return _device


class RemoteStressRecovery:
    """Keep geometry on CPU and submit recovery through one GPU owner."""

    def __init__(self, derivative, phi, mu, lam, device):
        self.arguments = derivative, phi, mu, lam, device
        self.device = device

    def recover(self, modal, modal_d):
        with _lock:
            _client.send((*self.arguments, modal, modal_d))
            if not _client.poll(120):
                raise RuntimeError("Shared stress recovery timed out")
            success, result = _client.recv()
        if not success:
            raise RuntimeError(result)
        return result


class StressRecoveryService(NeuralFoilService):
    """Serialize recovery requests, bounding GPU buffers to one geometry."""

    def _run(self):
        from ._stress_recovery import CudaStressRecovery

        while True:
            item = self.pending.get()
            if item is None:
                return
            try:
                derivative, phi, mu, lam, device, modal, modal_d = item[0]
                recovery = CudaStressRecovery(derivative, phi, mu, lam, device)
                item[2] = (True, recovery.recover(modal, modal_d))
                del recovery
            except Exception as error:
                item[2] = (False, str(error))
            finally:
                item[1].set()
