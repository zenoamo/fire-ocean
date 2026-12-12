"""Register a loader name. Registration does not enable a network source."""

from __future__ import annotations


class LoaderRegistry:
    def __init__(self) -> None:
        self._loaders: dict[str, str] = {}

    def add(self, name: str, description: str) -> None:
        if name in self._loaders:
            raise ValueError(f"loader {name} is already registered")
        self._loaders[name] = description

    def get(self, name: str) -> str:
        try:
            return self._loaders[name]
        except KeyError as exc:
            raise KeyError(f"unknown loader {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._loaders))


def builtin_registry() -> LoaderRegistry:
    registry = LoaderRegistry()
    registry.add("text", "utf-8 text")
    registry.add("image_metadata", "header geometry; recognition unsupported")
    registry.add("sensor", "csv or json series")
    registry.add("audio", "wav header; transcription unsupported")
    registry.add("video", "unsupported; frame recognition is not connected")
    return registry
