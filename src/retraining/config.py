from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix='ML_', env_file='.env', extra='ignore'
    )

    work_dir: Path = Path('work')
    tracking_uri: str = 'http://localhost:5000'
    router_url: str = 'http://localhost:8000'
    model_name: str = 'digit-parity'

    seed: int = 42
    psi_threshold: float = Field(0.2, gt=0)
    min_validation_f1: float = Field(0.8, ge=0, le=1)

    traffic_b: int = Field(50, ge=0, le=100)
    min_arm_size: int = Field(100, ge=1)
    alpha: float = Field(0.05, gt=0, lt=1)
    recall_tolerance: float = Field(0.02, ge=0, le=1)

    @property
    def data_dir(self) -> Path:
        return self.work_dir / 'data'

    @property
    def database(self) -> Path:
        return self.work_dir / 'requests.sqlite3'
