import json
import re
from typing import Any
from playwright.sync_api import BrowserContext, Page

_VAR_RE = re.compile(r"\{\{([A-Za-z0-9_.\-]+)\}\}")


def resolve_vars(text: str | None, variables: dict[str, str], base_url: str) -> str:
    if not text:
        return ""
    merged = {k.upper(): v for k, v in variables.items()}
    merged["BASE_URL"] = base_url.rstrip("/")

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1).upper()
        return merged.get(key, match.group(0))

    return _VAR_RE.sub(_replace, text)


def resolve_url(url: str | None, variables: dict[str, str], base_url: str) -> str:
    resolved = resolve_vars(url, variables, base_url).strip()
    if not resolved:
        return base_url.rstrip("/")
    if resolved.startswith("http://") or resolved.startswith("https://"):
        return resolved
    return f"{base_url.rstrip('/')}/{resolved.lstrip('/')}"


def apply_auth_profile(
    context: BrowserContext,
    page: Page,
    job: dict[str, Any],
) -> None:
    """Applies WEB_FORM or STATIC_HEADER AuthProfile before executing test steps."""
    auth_type = (job.get("authTypeCode") or "").strip().upper()
    raw_cfg = job.get("authConfigJson")
    if not auth_type or not raw_cfg:
        return

    try:
        cfg = json.loads(raw_cfg)
    except json.JSONDecodeError:
        return

    variables: dict[str, str] = job.get("variables") or {}
    base_url: str = job.get("baseUrl") or ""

    if auth_type == "STATIC_HEADER":
        header_name = cfg.get("headerName") or "Authorization"
        val_var = cfg.get("valueVar") or ""
        header_val = variables.get(val_var) or cfg.get("headerValue") or ""
        if header_name and header_val:
            context.set_extra_http_headers({header_name: resolve_vars(header_val, variables, base_url)})
        return

    if auth_type == "WEB_FORM":
        login_url = resolve_url(cfg.get("loginUrl") or "/login", variables, base_url)
        user_sel = cfg.get("usernameSelector") or "#username"
        pass_sel = cfg.get("passwordSelector") or "#password"
        submit_sel = cfg.get("submitSelector") or "button[type='submit']"
        user_var = cfg.get("usernameVar") or ""
        pass_var = cfg.get("passwordVar") or ""
        username = variables.get(user_var, user_var)
        password = variables.get(pass_var, pass_var)

        page.goto(login_url, wait_until="networkidle", timeout=30000)
        page.locator(user_sel).first.fill(username, timeout=15000)
        page.locator(pass_sel).first.fill(password, timeout=15000)
        page.locator(submit_sel).first.click(timeout=15000)

        success_url = (cfg.get("successUrlContains") or "").strip()
        if success_url:
            page.wait_for_url(f"**{success_url}**", timeout=20000)
        else:
            page.wait_for_load_state("networkidle", timeout=15000)
