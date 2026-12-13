import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from tactex.configs import FileConfig


class ModuleManager[TConfig: FileConfig](ABC):
    """Base class for managing modules configured by a FileConfig."""

    def __init__(self, config: TConfig):
        self.config: TConfig = config

    @abstractmethod
    def build(self, *args: Any, **kwargs: Any) -> Any:
        """Build the managed component from self.config."""
        ...

    @staticmethod
    def extract_kwargs(
        fn: Callable, cfg: FileConfig, exclude: set[str] | None = None
    ) -> dict[str, Any]:
        exclude = exclude or set()
        params = inspect.signature(fn).parameters
        return {
            k: v
            for k, v in cfg.model_dump().items()
            if k in params and k not in exclude
        }
