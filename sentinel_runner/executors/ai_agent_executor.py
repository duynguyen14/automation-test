import json
import time
from pathlib import Path
from typing import Any
from playwright.sync_api import Page, sync_playwright
from ..api_client import SentinelApiClient
from ..config import RunnerSettings
from ..llm_client import OpenAiCompatibleLlmClient
from .auth_helper import apply_auth_profile, resolve_url
from .playwright_ui_executor import ExecutionOutcome

_SYSTEM_PROMPT = """You are SentinelQA Autonomous UI Testing Agent running on a local RTX 3090 GPU.
Given the test case goal, current URL, interactive DOM elements, and history of previous actions,
output ONLY a single JSON object with the next action:
{
  "thought": "brief reasoning in Vietnamese",
  "action": "goto" | "click" | "fill" | "wait" | "pass" | "fail",
  "selector": "CSS selector (for click/fill)",
  "value": "URL or text value (for goto/fill)",
  "reason": "final summary (for pass/fail)"
}
Never output any text outside the JSON object."""


def execute_ai_agent(
    job: dict[str, Any],
    settings: RunnerSettings,
    api: SentinelApiClient,
    llm: OpenAiCompatibleLlmClient,
    run_dir: Path,
) -> ExecutionOutcome:
    """
    Autonomous AI Browser Agent using OpenAI-compatible local LLM (Ollama / vLLM on RTX 3090).
    """
    start_ts = time.perf_counter()
    outcome = ExecutionOutcome(passed=False, duration_ms=0)
    traces: list[dict[str, Any]] = []

    variables: dict[str, str] = job.get("variables") or {}
    base_url: str = job.get("baseUrl") or ""
    goal_title = job.get("testCaseTitle") or ""
    expected = job.get("expectedResult") or ""
    preconditions = job.get("preconditions") or ""
    steps_hint = job.get("steps") or []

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
            entry_url = resolve_url(job.get("startUrl") or "/", variables, base_url)
            page.goto(entry_url, wait_until="domcontentloaded", timeout=30000)

            for step_idx in range(1, settings.ai_max_steps + 1):
                dom_snapshot = _extract_interactive_dom(page)
                user_prompt = json.dumps(
                    {
                        "testCase": goal_title,
                        "preconditions": preconditions,
                        "expectedResult": expected,
                        "stepsHint": steps_hint,
                        "currentUrl": page.url,
                        "history": traces[-6:],
                        "interactiveElements": dom_snapshot[:80],
                    },
                    ensure_ascii=False,
                )

                step_start = time.perf_counter()
                decision = llm.decide_next_action(_SYSTEM_PROMPT, user_prompt)
                action = (decision.get("action") or "").lower()
                selector = decision.get("selector") or ""
                value = decision.get("value") or ""
                thought = decision.get("thought") or ""
                reason = decision.get("reason") or thought

                traces.append({"step": step_idx, "thought": thought, "action": action, "selector": selector, "value": value})

                if action == "pass":
                    outcome.passed = True
                    outcome.step_results.append({
                        "stepOrder": step_idx,
                        "actionSummary": f"[AI] PASS: {reason}",
                        "statusCode": "PASSED",
                        "durationMs": int((time.perf_counter() - step_start) * 1000),
                        "actualResult": reason,
                        "errorDetail": None,
                    })
                    break

                if action == "fail":
                    outcome.passed = False
                    outcome.error_message = f"[AI Agent] {reason}"
                    outcome.step_results.append({
                        "stepOrder": step_idx,
                        "actionSummary": f"[AI] FAIL: {reason}",
                        "statusCode": "FAILED",
                        "durationMs": int((time.perf_counter() - step_start) * 1000),
                        "actualResult": None,
                        "errorDetail": reason,
                    })
                    break

                try:
                    if action == "goto":
                        page.goto(resolve_url(value, variables, base_url), wait_until="domcontentloaded", timeout=20000)
                    elif action == "click":
                        page.locator(selector).first.click(timeout=10000)
                    elif action == "fill":
                        page.locator(selector).first.fill(value, timeout=10000)
                    elif action == "wait":
                        page.wait_for_timeout(1500)
                    else:
                        raise ValueError(f"AI trả về hành động không hợp lệ: {action}")

                    outcome.step_results.append({
                        "stepOrder": step_idx,
                        "actionSummary": f"[AI] {action} {selector or value}".strip(),
                        "statusCode": "PASSED",
                        "durationMs": int((time.perf_counter() - step_start) * 1000),
                        "actualResult": thought,
                        "errorDetail": None,
                    })
                except Exception as step_ex:
                    outcome.step_results.append({
                        "stepOrder": step_idx,
                        "actionSummary": f"[AI] {action} {selector or value}".strip(),
                        "statusCode": "FAILED",
                        "durationMs": int((time.perf_counter() - step_start) * 1000),
                        "actualResult": None,
                        "errorDetail": str(step_ex),
                    })
                    traces[-1]["error"] = str(step_ex)
            else:
                outcome.passed = False
                outcome.error_message = f"AI Agent vượt quá số bước tối đa ({settings.ai_max_steps}) chưa đạt kết quả mong đợi."

            final_shot = run_dir / ("ai_passed.png" if outcome.passed else "ai_failed.png")
            try:
                page.screenshot(path=str(final_shot), full_page=True)
                outcome.evidence_files.append((final_shot, "SCREENSHOT_PNG", "image/png"))
            except Exception:
                pass
        except Exception as ex:
            outcome.passed = False
            outcome.error_message = f"Lỗi AI Agent: {ex}"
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
        cfile = run_dir / "console_errors.log"
        cfile.write_text("\n".join(outcome.console_errors), encoding="utf-8")
        outcome.evidence_files.append((cfile, "CONSOLE_LOG", "text/plain"))

    if outcome.network_errors:
        nfile = run_dir / "network_errors.json"
        nfile.write_text(json.dumps(outcome.network_errors, indent=2, ensure_ascii=False), encoding="utf-8")
        outcome.evidence_files.append((nfile, "NETWORK_LOG", "application/json"))

    outcome.ai_reasoning_trace_json = json.dumps(traces, ensure_ascii=False)
    outcome.duration_ms = int((time.perf_counter() - start_ts) * 1000)
    return outcome


def _extract_interactive_dom(page: Page) -> list[dict[str, Any]]:
    script = """
    () => {
      const els = Array.from(document.querySelectorAll('a, button, input, select, textarea, [role="button"]'));
      return els.filter(el => el.offsetParent !== null).slice(0, 80).map((el, idx) => {
        const id = el.id ? `#${el.id}` : '';
        const name = el.getAttribute('name') ? `[name="${el.getAttribute('name')}"]` : '';
        const tag = el.tagName.toLowerCase();
        const selector = id || (name ? `${tag}${name}` : `${tag}:nth-of-type(${idx + 1})`);
        return {
          tag,
          selector,
          type: el.getAttribute('type') || '',
          text: (el.innerText || el.getAttribute('placeholder') || el.getAttribute('aria-label') || '').trim().slice(0, 80)
        };
      });
    }
    """
    try:
        return page.evaluate(script) or []
    except Exception:
        return []
