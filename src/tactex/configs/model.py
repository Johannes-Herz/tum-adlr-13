from pathlib import Path

from pydantic import Field

from tactex.configs.file import FileConfig


class ModelConfig(FileConfig):
    type: str
    checkpoint_path: Path | None = Field(default=None)
