"""Choose a kernel the loader can actually call."""

from __future__ import annotations

from ultra_manager.oku_kernels.loader import BackendUnavailable, KernelLoader


class BackendSelector:
    def __init__(self, loader: KernelLoader, order: list[str]) -> None:
        if not order or "reference" not in order:
            raise ValueError("kernel order must include reference")
        self.loader = loader
        self.order = list(order)

    def choose(self, requested: str | None = None) -> str:
        status = self.loader.probe()
        if requested:
            found = status.get(requested)
            if found is None or not found.available:
                reason = None if found is None else found.reason
                raise BackendUnavailable(reason or f"backend {requested} is unavailable")
            return requested
        for name in self.order:
            found = status.get(name)
            if found is not None and found.available:
                return name
        raise BackendUnavailable("no kernel backend is available")
