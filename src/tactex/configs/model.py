from pathlib import Path

from pydantic import Field

from tactex.configs.file import FileConfig


class ModelConfig(FileConfig):
    type: str
    ckpt_path: str | Path | None = Field(default=None)
