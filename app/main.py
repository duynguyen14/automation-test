"""SentinelQA Python Runner entrypoint (Playwright + Local AI Worker)."""
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sentinelqa.runner")


def main() -> None:
    worker_id = os.getenv("WORKER_ID", "worker-local")
    llm_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    logger.info("SentinelQA Runner initialized (worker_id=%s, llm_url=%s)", worker_id, llm_url)


if __name__ == "__main__":
    main()
