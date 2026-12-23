import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from playwright.sync_api import sync_playwright
from ..api_client import SentinelApiClient
from ..config import RunnerSettings
from .auth_helper import apply_auth_profile, resolve_url, resolve_vars


@dataclass
class ExecutionOutcome:
    passed: bool
    duration_ms: int
    error_message: str | None = None
    step_results: list[dict[str, Any]] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    network_errors: list[dict[str, Any]] = field(default_factory=list)
    evidence_files: list[tuple[Path, str, str]] = field(default_factory=list)  # (path, evidenceTypeCode, mimeType)
    ai_reasoning_trace_json: str | None = None


def execute_playwright_ui(
    job: dict[str, Any],
    settings: RunnerSettings,
    api: SentinelApiClient,
    run_dir: Path,
) -> ExecutionOutcome:
    """
    Executes structured UI_AUTO Test Case steps via Playwright.
    Supports all 12 dynamic STEP_ACTION_TYPE actions including upload_file,
    captures Video (.webm), Screenshots (.png), Console Errors and Failed Network 4xx/5xx.
    """
    start_ts = time.perf_counter()
    outcome = ExecutionOutcome(passed=True, duration_ms=0)

    variables: dict[str, str] = job.get("variables") or {}
    base_url: str = job.get("baseUrl") or ""
    steps: list[dict[str, Any]] = job.get("steps") or []
    attachments: list[dict[str, Any]] = job.get("attachments") or []
    att_by_name = {a["fileName"].lower(): a for a in attachments}

    video_dir = run_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    video_path: Path | None = None

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=settings.headless)
        ctx_kwargs: dict[str, Any] = {"viewport": {"width": 1440, "height": 900}, "ignore_https_errors": True}
        if settings.record_video:
            ctx_kwargs["record_video_dir"] = str(video_dir)
            ctx_kwargs["record_video_size"] = {"width": 1280, "height": 720}

        context = browser.new_context(**ctx_kwargs)
        page = context.new_page()

        page.on("console", lambda msg: outcome.console_errors.append(f"[{msg.type}] {msg.text}") if msg.type == "error" else None)
        page.on("pageerror", lambda err: outcome.console_errors.append(f"[pageerror] {err}"))
        page.on(
            "response",
            lambda resp: outcome.network_errors.append({"status": resp.status, "url": resp.url})
            if resp.status >= 400
            else None,
        )

        try:
            apply_auth_profile(context, page, job)

            start_url = (job.get("startUrl") or "").strip()
            if start_url and (not steps or steps[0].get("actionTypeCode", "").lower() != "goto"):
                page.goto(resolve_url(start_url, variables, base_url), wait_until="domcontentloaded", timeout=30000)

            for step in steps:
                order = int(step.get("stepOrder") or 0)
                action = (step.get("actionTypeCode") or "").strip().lower()
                selector = resolve_vars(step.get("targetSelector"), variables, base_url).strip()
                input_val = resolve_vars(step.get("inputValue"), variables, base_url)
                expected = resolve_vars(step.get("expectedOutcome"), variables, base_url).strip()
                timeout_ms = int(step.get("timeoutMs") or 10000)

                step_start = time.perf_counter()
                summary = f"{action} {selector or input_val}".strip()

                try:
                    actual = _run_single_step(
                        page, action, selector, input_val, expected, timeout_ms,
                        variables, base_url, att_by_name, api, run_dir, outcome, order
                    )
                    outcome.step_results.append({
                        "stepOrder": order,
                        "actionSummary": summary,
                        "statusCode": "PASSED",
                        "durationMs": int((time.perf_counter() - step_start) * 1000),
                        "actualResult": actual,
                        "errorDetail": None,
                    })
                except Exception as step_ex:
                    err_msg = str(step_ex)
                    outcome.passed = False
                    outcome.error_message = f"Bước {order} ({action}) thất bại: {err_msg}"
                    outcome.step_results.append({
                        "stepOrder": order,
                        "actionSummary": summary,
                        "statusCode": "FAILED",
                        "durationMs": int((time.perf_counter() - step_start) * 1000),
                        "actualResult": None,
                        "errorDetail": err_msg,
                    })
                    fail_shot = run_dir / f"failure_step_{order}.png"
                    try:
                        page.screenshot(path=str(fail_shot), full_page=True)
                        outcome.evidence_files.append((fail_shot, "SCREENSHOT_PNG", "image/png"))
                    except Exception:
                        pass
                    break

            if outcome.passed:
                final_shot = run_dir / "final_passed.png"
                try:
                    page.screenshot(path=str(final_shot), full_page=True)
                    outcome.evidence_files.append((final_shot, "SCREENSHOT_PNG", "image/png"))
                except Exception:
                    pass

        except Exception as ex:
            outcome.passed = False
            outcome.error_message = str(ex)
        finally:
            if page.video:
                try:
                    video_path = Path(page.video.path())
                except Exception:
                    video_path = None
            context.close()
            browser.close()

    if video_path and video_path.exists():
        outcome.evidence_files.append((video_path, "VIDEO_WEBM", "video/webm"))

    if outcome.console_errors:
        console_file = run_dir / "console_errors.log"
        console_file.write_text("\n".join(outcome.console_errors), encoding="utf-8")
        outcome.evidence_files.append((console_file, "CONSOLE_LOG", "text/plain"))

    if outcome.network_errors:
        net_file = run_dir / "network_errors.json"
        net_file.write_text(json.dumps(outcome.network_errors, indent=2, ensure_ascii=False), encoding="utf-8")
        outcome.evidence_files.append((net_file, "NETWORK_LOG", "application/json"))

    outcome.duration_ms = int((time.perf_counter() - start_ts) * 1000)
    return outcome


def _run_single_step(
    page: Any,
    action: str,
    selector: str,
    input_val: str,
    expected: str,
    timeout_ms: int,
    variables: dict[str, str],
    base_url: str,
    att_by_name: dict[str, dict[str, Any]],
    api: SentinelApiClient,
    run_dir: Path,
    outcome: ExecutionOutcome,
    step_order: int,
) -> str:
    if action == "goto":
        target = resolve_url(input_val or selector, variables, base_url)
        page.goto(target, wait_until="domcontentloaded", timeout=timeout_ms)
        return f"Đã mở {page.url}"

    if action == "fill":
        page.locator(selector).first.fill(input_val, timeout=timeout_ms)
        return f"Đã nhập vào {selector}"

    if action == "click":
        page.locator(selector).first.click(timeout=timeout_ms)
        return f"Đã nhấn {selector}"

    if action == "select":
        page.locator(selector).first.select_option(input_val, timeout=timeout_ms)
        return f"Đã chọn '{input_val}' tại {selector}"

    if action == "upload_file":
        att = att_by_name.get(input_val.strip().lower())
        if not att:
            raise ValueError(f"Không tìm thấy tệp đính kèm '{input_val}' trong Test Case.")
        local_file = api.download_attachment(att["id"], run_dir / "fixtures" / att["fileName"])
        page.locator(selector).first.set_input_files(str(local_file), timeout=timeout_ms)
        return f"Đã tải lên tệp {att['fileName']}"

    if action == "wait":
        if selector:
            page.locator(selector).first.wait_for(state="visible", timeout=timeout_ms)
            return f"Phần tử {selector} đã hiển thị"
        wait_ms = int(input_val) if input_val.isdigit() else 1000
        page.wait_for_timeout(wait_ms)
        return f"Đã chờ {wait_ms} ms"

    if action == "assert_text":
        actual = (page.locator(selector).first.inner_text(timeout=timeout_ms) or "").strip()
        target_text = expected or input_val
        if target_text and target_text.lower() not in actual.lower():
            raise AssertionError(f"Mong đợi chứa '{target_text}', thực tế '{actual}'")
        return f"Văn bản khớp: {actual[:120]}"

    if action == "assert_url":
        target_url = expected or input_val
        page.wait_for_url(f"**{target_url}**", timeout=timeout_ms)
        return f"URL khớp: {page.url}"

    if action == "assert_visible":
        page.locator(selector).first.wait_for(state="visible", timeout=timeout_ms)
        return f"Phần tử {selector} đang hiển thị"

    if action == "assert_value":
        actual = (page.locator(selector).first.input_value(timeout=timeout_ms) or "").strip()
        target_val = expected or input_val
        if target_val and target_val != actual:
            raise AssertionError(f"Giá trị mong đợi '{target_val}', thực tế '{actual}'")
        return f"Giá trị ô khớp: {actual[:120]}"

    if action == "assert_not_empty":
        loc = page.locator(selector).first
        loc.wait_for(state="visible", timeout=timeout_ms)
        val = ""
        try:
            val = (loc.input_value(timeout=2000) or "").strip()
        except Exception:
            val = (loc.inner_text(timeout=2000) or "").strip()
        if not val:
            raise AssertionError(f"Phần tử '{selector}' đang rỗng.")
        return f"Có dữ liệu: {val[:120]}"

    if action == "screenshot":
        shot = run_dir / f"step_{step_order}.png"
        page.screenshot(path=str(shot), full_page=True)
        outcome.evidence_files.append((shot, "SCREENSHOT_PNG", "image/png"))
        return f"Đã chụp ảnh {shot.name}"

    raise ValueError(f"Chưa hỗ trợ hành động '{action}'.")
