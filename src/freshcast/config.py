"""Typed application settings loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SPLITS: tuple[str, ...] = ("train", "eval")


class Settings(BaseSettings):
    """All runtime configuration. Every field can be overridden via FRESHCAST_<NAME>."""

    model_config = SettingsConfigDict(
        env_prefix="FRESHCAST_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    hf_repo_id: str = "Dingdong-Inc/FreshRetailNet-50K"
    hf_revision: str = Field(
        default="c374e85975c82816c495acfa904cc55ab14a47d3",
        min_length=40,
        max_length=40,
        description="Pinned git commit of the dataset repo.",
    )
    hf_token: SecretStr | None = None

    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")
    results_dir: Path = Field(
        default=Path("docs/results"),
        description="Committed run records (e.g. the one-time Test run), unlike reports/.",
    )

    duckdb_memory_limit: str = "4GB"
    duckdb_threads: int = Field(default=4, ge=1)

    hourly_sum_abs_tol: float = Field(default=1e-3, gt=0)
    max_examples: int = Field(default=5, ge=0)

    sample_n_series: int = Field(default=500, ge=1)
    sample_seed: int = 42

    dbt_project_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "dbt",
        description="dbt project folder (defaults to <repo>/dbt for the editable install).",
    )
    min_free_disk_gb: float = Field(default=10.0, ge=0)

    log_format: Literal["json", "console"] = "console"
    log_level: str = "INFO"

    @property
    def raw_dir(self) -> Path:
        """Raw layer: files exactly as downloaded, one folder per pinned revision."""
        return self.data_dir / "raw" / self.hf_revision

    @property
    def validated_dir(self) -> Path:
        return self.data_dir / "validated" / self.hf_revision

    @property
    def sample_dir(self) -> Path:
        return self.data_dir / "sample" / self.hf_revision

    @property
    def duckdb_temp_dir(self) -> Path:
        return self.data_dir / "tmp" / "duckdb"

    @property
    def marts_dir(self) -> Path:
        """dbt output: one DuckDB file per dataset revision, plus dbt's target/ and logs/."""
        return self.data_dir / "marts" / self.hf_revision

    @property
    def marts_db(self) -> Path:
        return self.marts_dir / "freshcast.duckdb"

    def raw_file(self, split: str) -> Path:
        return self.raw_dir / "data" / f"{split}.parquet"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
