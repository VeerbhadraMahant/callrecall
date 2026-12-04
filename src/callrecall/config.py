from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://callrecall:callrecall@localhost:5433/callrecall"
    pool_min_size: int = 4
    pool_max_size: int = 16
    pool_timeout: float = 5.0
