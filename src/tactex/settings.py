from functools import lru_cache
from pathlib import Path
from typing import Self

from dotenv import load_dotenv
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
VAL_SEED, TEST_SEED = 1234, 5678
SPLIT_SEED = 9012


class Settings(BaseSettings):
    """Machine-specific settings, read from environment variables and `.env`.

    Every field can be set via an environment variable with the prefix `TACTEX_`, e.g. `TACTEX_DATA_ROOT`.

    Attributes:
        data_root: Root directory for all datasets and processed data. Either an absolute path, or a path relative to the project root. Defaults to `<project_root>/data`.
        models_root: Root directory for trained models. Relative paths use the
            project root. Defaults to `<project_root>/models`.
        evaluations_root: Root directory for evaluation results. Relative paths use the
            project root. Defaults to `<project_root>/evaluations`.
        theme: Name of the plot theme, see `tactex.visualization.themes`.
    """

    model_config = SettingsConfigDict(
        env_prefix="TACTEX_", env_file=_PROJECT_ROOT / ".env", extra="ignore"
    )

    data_root: Path = Path("data")
    models_root: Path = Path("models")
    evaluations_root: Path = Path("evaluations")
    config_root: Path = Path("configs")
    hf_token: SecretStr | None = None
    log_timings: bool = True
    wandb_key: SecretStr | None = None
    hf_dataset_repo: str | None = None
    theme: str = "tum"

    @property
    def project_root(self) -> Path:
        """Root of the repository (not configurable)."""
        return _PROJECT_ROOT

    @model_validator(mode="after")
    def _resolve_paths(self) -> Self:
        if not (self.project_root / "pyproject.toml").is_file():
            raise ValueError(f"Project root has no pyproject.toml: {self.project_root}")
        if not self.data_root.is_absolute():
            self.data_root = self.project_root / self.data_root
        if not self.models_root.is_absolute():
            self.models_root = self.project_root / self.models_root
        if not self.evaluations_root.is_absolute():
            self.evaluations_root = self.project_root / self.evaluations_root
        if not self.config_root.is_absolute():
            self.config_root = self.project_root / self.config_root
        return self


@lru_cache
def get_settings() -> Settings:
    load_dotenv(_PROJECT_ROOT / ".env")
    return Settings()
