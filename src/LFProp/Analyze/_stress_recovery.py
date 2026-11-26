"""Float64 surface stress recovery with CPU or cached CUDA operators."""

from threading import Lock

import numpy as np

# Serialize capture/replay and copies, including concurrent prepared models.
# CUDA graph capture must not overlap another recovery on this device.
_CUDA_LOCK = Lock()


def resolve_recovery_device(device):
    """Resolve auto once per preparation, preserving an explicit CPU override."""
    from ._stress_service import shared_stress_device

    name = str(device).lower()
    if name != "cpu" and shared_stress_device() is not None:
        return shared_stress_device()
    if name == "cpu":
        return "cpu"
    if name != "auto" and name != "cuda" and not name.startswith("cuda:"):
        raise ValueError("recovery_device must be auto, cpu, cuda or cuda:<index>.")
    import torch

    if not torch.cuda.is_available():
        if name == "auto":
            return "cpu"
        raise RuntimeError("CUDA stress recovery requested but CUDA is unavailable.")
    try:
        selected = torch.device("cuda" if name == "auto" else name)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid recovery_device: {device!r}.") from exc
    index = torch.cuda.current_device() if selected.index is None else selected.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable.")
    return f"cuda:{index}"


class CpuStressRecovery:
    device = "cpu"

    def __init__(self, derivative, phi, mu, lam):
        self.derivative, self.phi = derivative, phi
        self.mu, self.lam = mu, lam

    def recover(self, modal, modal_d):
        grad = np.einsum("rpam,rmi->rpia", self.derivative, modal, optimize=True)
        grad[:, :, :, 1] += self.phi @ modal_d
        stress = self.mu * (grad + grad.swapaxes(2, 3))
        trace = np.trace(grad, axis1=2, axis2=3)
        for axis in range(3):
            stress[:, :, axis, axis] += self.lam * trace
        stress = stress.reshape(-1, 3, 3)
        vm = np.sqrt(
            0.5
            * (
                (stress[:, 0, 0] - stress[:, 1, 1]) ** 2
                + (stress[:, 1, 1] - stress[:, 2, 2]) ** 2
                + (stress[:, 2, 2] - stress[:, 0, 0]) ** 2
            )
            + 3 * (stress[:, 0, 1] ** 2 + stress[:, 1, 2] ** 2 + stress[:, 0, 2] ** 2)
        )
        return stress, vm


class CudaStressRecovery:
    """Own CUDA buffers; each call returns independent NumPy arrays."""

    def __init__(self, derivative, phi, mu, lam, device):
        import torch

        self._torch = torch
        self.device = device
        self.mu, self.lam = mu, lam
        self.shape = derivative.shape[:3] + (3,)
        with _CUDA_LOCK, torch.inference_mode(), torch.cuda.device(device):
            self.stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(self.stream):
                self.derivative = torch.as_tensor(
                    derivative.reshape(len(derivative), -1, derivative.shape[-1]),
                    dtype=torch.float64,
                    device=device,
                )
                self.phi = torch.as_tensor(phi, dtype=torch.float64, device=device)
                self.modal = torch.zeros(
                    (len(derivative), derivative.shape[-1], 3),
                    dtype=torch.float64,
                    device=device,
                )
                self.modal_d = torch.zeros_like(self.modal)

    def _compute(self):
        torch = self._torch
        grad = (
            torch.bmm(self.derivative, self.modal).reshape(self.shape).transpose(2, 3)
        )
        grad[:, :, :, 1] += torch.bmm(self.phi, self.modal_d)
        stress = self.mu * (grad + grad.transpose(2, 3))
        trace = grad.diagonal(dim1=2, dim2=3).sum(-1)
        stress.diagonal(dim1=2, dim2=3).add_(self.lam * trace[:, :, None])
        stress = stress.reshape(-1, 3, 3)
        vm = torch.sqrt(
            0.5
            * (
                (stress[:, 0, 0] - stress[:, 1, 1]) ** 2
                + (stress[:, 1, 1] - stress[:, 2, 2]) ** 2
                + (stress[:, 2, 2] - stress[:, 0, 0]) ** 2
            )
            + 3 * (stress[:, 0, 1] ** 2 + stress[:, 1, 2] ** 2 + stress[:, 0, 2] ** 2)
        )
        return stress, vm

    def recover(self, modal, modal_d):
        torch = self._torch
        with _CUDA_LOCK, torch.inference_mode(), torch.cuda.device(self.device):
            with torch.cuda.stream(self.stream):
                self.modal.copy_(torch.from_numpy(modal))
                self.modal_d.copy_(torch.from_numpy(modal_d))
                stress, vm = self._compute()
                # Blocking copies finish before buffers are reused. Each .cpu()
                # allocation stays owned by its returned NumPy array.
                return stress.cpu().numpy(), vm.cpu().numpy()


def make_stress_recovery(derivative, phi, mu, lam, device):
    if device == "cpu":
        return CpuStressRecovery(derivative, phi, mu, lam)
    from ._stress_service import RemoteStressRecovery, shared_stress_device

    if shared_stress_device() is not None:
        return RemoteStressRecovery(derivative, phi, mu, lam, device)
    return CudaStressRecovery(derivative, phi, mu, lam, device)
