from abc import ABC, abstractmethod
from typing import Any

from tactex.configs import FileConfig


class ModuleManager[TConfig: FileConfig](ABC):
    """Base class for managing modules configured by a FileConfig."""

    def __init__(self, config: TConfig):
        self.config: TConfig = config

    def _resolve_config(self, overrides: TConfig | dict | None = None) -> TConfig:
        if overrides is None:
            return self.config
        if isinstance(overrides, type(self.config)):
            return overrides
        valid_keys: set[str] = type(self.config).model_fields.keys()
        filtered: dict[str, Any] = {
            k: v for k, v in overrides.items() if k in valid_keys
        }
        return type(self.config).model_validate(self.config.model_dump() | filtered)

    @abstractmethod
    def build(self, *args: Any, config: dict | None = None, **kwargs: Any) -> Any:
        """Build the managed component, optionally overriding config values."""
        ...
