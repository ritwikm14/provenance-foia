from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR.parent / ".env", extra="ignore")

    data_dir: Path = BACKEND_DIR / "data"
    # Where requests, checkpoints and the audit log are written (default: data_dir).
    # Docker sets it to a volume so state survives rebuilds without hiding the baked index.
    state_dir: Path | None = None
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    # Support thresholds (entailment probability); to be calibrated on the dev set in Phase 3.
    support_min: float = 0.8
    weak_min: float = 0.4
    contradiction_max: float = 0.5
    # Reranker logit for (need, claim); only blatantly off-topic claims fall below this.
    relevance_min: float = -8.0

    # The fictional agency this deployment answers for (see data/corpus/agency/).
    agency_name: str = "Federal Product Safety Bureau"
    agency_collection: str = "agency"
    agency_short: str = "FPSB"
    chunk_target_words: int = 220
    chunk_overlap_words: int = 40

    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3.5:9b"
    llm_think: bool = False
    llm_num_ctx: int = 8192
    llm_seed: int = 42
    llm_timeout_s: float = 300.0

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def audit_db(self) -> Path:
        return (self.state_dir or self.data_dir) / "audit.sqlite"

    @property
    def checkpoint_db(self) -> Path:
        return (self.state_dir or self.data_dir) / "checkpoints.sqlite"


settings = Settings()
