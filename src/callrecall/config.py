import sys
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://callrecall:callrecall@localhost:5433/callrecall"
    pool_min_size: int = 4
    pool_max_size: int = 16
    pool_timeout: float = 5.0

    # retrieval
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"
    embed_batch_size: int = 256
    batch_max_size: int = 64
    batch_max_wait_ms: float = 3.0
    cache_size: int = 10_000
    candidates_n: int = 50
    rerank_m: int = 20
    ef_search: int = 64
    warmup: bool = True
    warmup_rerank: bool = False
    keyword_op: Literal["or", "and"] = "or"
    batch_queue_max: int = 4096
    batch_timeout_s: float = 10.0
    # libpq pipeline mode measured ~90 ms slower per query on Windows/Docker loopback (about
    # 5 ms without it); the pipelined path is the intended one on Linux. Verify on target.
    search_pipeline: bool = sys.platform != "win32"

    # answer (local LLM via Ollama)
    ollama_url: str = "http://127.0.0.1:11434"
    answer_model: str = "qwen2.5:7b"
    answer_timeout_s: float = 60.0
    answer_max_tokens: int = 200
    answer_temperature: float = 0.0
    answer_chunk_chars: int = 1200
    answer_num_ctx: int = 8192
