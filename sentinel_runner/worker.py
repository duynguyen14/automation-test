import logging
import shutil
import time
from pathlib import Path
from typing import Any
from .api_client import SentinelApiClient
from .config import RunnerSettings
from .executors.ai_agent_executor import execute_ai_agent
from .executors.playwright_ui_executor import ExecutionOutcome, execute_playwright_ui
from .llm_client import OpenAiCompatibleLlmClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
)
logger = logging.getLogger("sentinel_runner")


def run_worker_forever() -> None:
    settings = RunnerSettings()
    api = SentinelApiClient(settings)
    llm = OpenAiCompatibleLlmClient(settings)
    last_hb = 0.0

    logger.info(
        "Starting SentinelQA.Runner worker=%s gpu=%d modes=%s api=%s llm=%s (%s)",
        settings.worker_id,
        settings.gpu_index,
        settings.modes_list,
        settings.sentinelqa_api_url,
        settings.llm_base_url,
        settings.llm_model,
    )

    try:
        while True:
            now = time.monotonic()
            if now - last_hb >= settings.heartbeat_interval_seconds:
                try:
                    api.heartbeat(status="IDLE", current_job_id=None)
                    last_hb = now
                except Exception as hb_ex:
                    logger.warning("Heartbeat failed: %s", hb_ex)

            try:
                job = api.claim_next_job()
            except Exception as claim_ex:
                logger.warning("Claim job failed: %s", claim_ex)
                time.sleep(settings.poll_interval_seconds)
                continue

            if not job:
                time.sleep(settings.poll_interval_seconds)
                continue

            _process_claimed_job(job, settings, api, llm)
            last_hb = time.monotonic()
    except KeyboardInterrupt:
        logger.info("Worker %s shutting down gracefully...", settings.worker_id)
    finally:
        try:
            api.heartbeat(status="OFFLINE", current_job_id=None)
        except Exception:
            pass
        api.close()
        llm.close()


def _process_claimed_job(
    job: dict[str, Any],
    settings: RunnerSettings,
    api: SentinelApiClient,
    llm: OpenAiCompatibleLlmClient,
) -> None:
    result_id = job["resultId"]
    mode = (job.get("executionModeCode") or "UI_AUTO").upper()
    max_retries = int(job.get("maxRetries") or 0)
    logger.info("Claimed job resultId=%s mode=%s case='%s'", result_id, mode, job.get("testCaseTitle"))

    run_dir = settings.work_path / result_id
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    last_outcome: ExecutionOutcome | None = None
    attempt = 1

    try:
        for try_idx in range(max_retries + 1):
            attempt = try_idx + 1
            attempt_dir = run_dir / f"attempt_{attempt}"
            attempt_dir.mkdir(parents=True, exist_ok=True)

            if mode == "AI_AGENT":
                last_outcome = execute_ai_agent(job, settings, api, llm, attempt_dir)
            else:
                last_outcome = execute_playwright_ui(job, settings, api, attempt_dir)

            if last_outcome.passed:
                break
            logger.info("Attempt %d/%d failed for resultId=%s: %s", attempt, max_retries + 1, result_id, last_outcome.error_message)

        assert last_outcome is not None

        # Upload evidences (Screenshots, Video .webm, Console/Network logs)
        for path, ev_type, mime in last_outcome.evidence_files:
            try:
                api.upload_evidence(result_id, path, ev_type, mime)
            except Exception as up_ex:
                logger.warning("Failed to upload evidence %s: %s", path.name, up_ex)

        status_code = "FLAKY" if (last_outcome.passed and attempt > 1) else ("PASSED" if last_outcome.passed else "FAILED")
        net_5xx = sum(1 for n in last_outcome.network_errors if int(n.get("status", 0)) >= 500)

        api.complete_job(
            result_id,
            {
                "workerId": settings.worker_id,
                "statusCode": status_code,
                "attemptNumber": attempt,
                "durationMs": last_outcome.duration_ms,
                "errorMessage": last_outcome.error_message,
                "aiReasoningTraceJson": last_outcome.ai_reasoning_trace_json,
                "metricsJson": None,
                "consoleErrorCount": len(last_outcome.console_errors),
                "networkErrorCount": net_5xx,
                "stepResults": last_outcome.step_results,
            },
        )
        logger.info("Completed resultId=%s status=%s duration=%dms", result_id, status_code, last_outcome.duration_ms)
    except Exception as ex:
        logger.exception("Unhandled error executing resultId=%s", result_id)
        try:
            api.complete_job(
                result_id,
                {
                    "workerId": settings.worker_id,
                    "statusCode": "FAILED",
                    "attemptNumber": attempt,
                    "durationMs": 0,
                    "errorMessage": f"Runner exception: {ex}",
                    "aiReasoningTraceJson": None,
                    "metricsJson": None,
                    "consoleErrorCount": 0,
                    "networkErrorCount": 0,
                    "stepResults": [],
                },
            )
        except Exception:
            pass
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
