from pathlib import Path
from typing import Any
import httpx
from .config import RunnerSettings


class SentinelApiClient:
    """HTTP client talking to SentinelQA .NET 9 Internal Runner API."""

    def __init__(self, settings: RunnerSettings) -> None:
        self._settings = settings
        self._base = settings.sentinelqa_api_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self._base,
            headers={"X-Runner-Key": settings.sentinelqa_runner_key},
            timeout=60.0,
            verify=False,
        )

    def close(self) -> None:
        self._client.close()

    def _unwrap(self, resp: httpx.Response) -> Any:
        resp.raise_for_status()
        body = resp.json()
        if isinstance(body, dict) and "code" in body and "data" in body:
            if body["code"] != 0:
                msgs = body.get("errorMessages") or ["Unknown API error"]
                raise RuntimeError(f"API error {body['code']}: {'; '.join(msgs)}")
            return body["data"]
        return body

    def heartbeat(self, status: str, current_job_id: str | None = None) -> None:
        payload = {
            "workerId": self._settings.worker_id,
            "hostName": self._settings.host_name,
            "gpuIndex": self._settings.gpu_index,
            "modelName": self._settings.llm_model,
            "status": status,
            "currentJobId": current_job_id,
        }
        resp = self._client.post("/runner/heartbeat", json=payload)
        self._unwrap(resp)

    def claim_next_job(self) -> dict[str, Any] | None:
        payload = {
            "workerId": self._settings.worker_id,
            "supportedModes": self._settings.modes_list,
        }
        resp = self._client.post("/runner/jobs/claim", json=payload)
        return self._unwrap(resp)

    def complete_job(self, result_id: str, payload: dict[str, Any]) -> None:
        resp = self._client.post(f"/runner/jobs/{result_id}/complete", json=payload)
        self._unwrap(resp)

    def upload_evidence(
        self,
        result_id: str,
        file_path: Path,
        evidence_type_code: str,
        mime_type: str = "application/octet-stream",
    ) -> None:
        if not file_path.exists() or file_path.stat().st_size == 0:
            return
        with file_path.open("rb") as f:
            files = {"file": (file_path.name, f, mime_type)}
            data = {"evidenceTypeCode": evidence_type_code}
            resp = self._client.post(f"/runner/jobs/{result_id}/evidences", files=files, data=data)
            self._unwrap(resp)

    def download_attachment(self, attachment_id: str, dest_path: Path) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with self._client.stream("GET", f"/runner/attachments/{attachment_id}/download") as resp:
            resp.raise_for_status()
            with dest_path.open("wb") as out:
                for chunk in resp.iter_bytes():
                    out.write(chunk)
        return dest_path
