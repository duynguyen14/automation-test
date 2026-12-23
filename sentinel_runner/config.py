import socket
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class RunnerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    worker_id: str = "worker-gpu-0"
    gpu_index: int = 0
    host_name: str = socket.gethostname()

    sentinelqa_api_url: str = "http://localhost:5080/api"
    sentinelqa_runner_key: str = "SentinelQA-Runner-Dev-Key-ChangeInProd"

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:14b-instruct"
    llm_timeout_seconds: int = 120

    supported_modes: str = "UI_AUTO,AI_AGENT"
    headless: bool = True
    record_video: bool = True
    ai_max_steps: int = 20
    poll_interval_seconds: float = 3.0
    heartbeat_interval_seconds: float = 15.0
    work_dir: str = "./work_tmp"

    @property
    def modes_list(self) -> list[str]:
        return [m.strip().upper() for m in self.supported_modes.split(",") if m.strip()]

    @property
    def work_path(self) -> Path:
        p = Path(self.work_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
