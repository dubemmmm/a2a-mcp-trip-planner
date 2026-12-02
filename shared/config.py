"""Centralized, typed configuration.

Settings are loaded from environment variables (and a `.env` file if present)
and validated by Pydantic. `get_settings()` is cached so the validation cost is
paid exactly once per process.

Use `get_api_key(service)` instead of reading the secret fields directly — it
gives clear errors when an optional key is missing at the moment you need it.

"""

from __future__ import annotations
from enum import Enum
from functools import lru_cache

from pydantic import Field, SecretStr

from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEV = "dev"
    PROD = "prod"
    TEST = "test"


class LogFormat(str, Enum):
    JSON = "json"
    PRETTY = "pretty"


class Settings(BaseSettings):
    """All runtime configurations, validated at load time"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- Environment ---

    environment: Environment = Environment.DEV

    # -- OpenAI (required) --
    openai_api_key: SecretStr = Field(..., description="OpenAI API Key")
    openai_default_model: str = "gpt-5.4-mini"
    openai_orchestrator_model: str = "gpt-5.5"

    # --- External APIs (optional at Layer 1) ---
    serpapi_api_key: SecretStr | None = None
    google_places_api_key: SecretStr | None = None
    google_routes_api_key: SecretStr | None = None
    openweather_api_key: SecretStr | None = None
    brave_api_key: SecretStr | None = None

    # -- Agent network --
    travel_a2a_url: str = "http://127.0.0.1:8002"
    local_a2a_url: str = "http://127.0.0.1:8001"
    transit_a2a_url: str = "http://127.0.0.1:8004"
    # How long an agent waits for one MCP tool call. The Agents SDK default is
    # 5s, which a slow provider search (SerpApi flights, for one) exceeds; keep
    # this above the slowest provider client's own HTTP timeout.
    mcp_tool_timeout_seconds: float = Field(default=30.0, gt=0)
    # Most Google Routes requests one Ground Transport task may make. The
    # default Routes quota is 100 requests per day and `compare_modes` spends
    # one per mode, so an uncapped task can use half a day's quota by itself.
    transit_max_route_requests: int = Field(default=8, ge=1)
    # Most SerpApi searches one Travel task may make (each one spends a
    # SerpApi credit). A normal task uses two: flights and hotels.
    travel_max_searches: int = Field(default=5, ge=1)

    # -- Rate limits (0 turns a limit off) --
    # Tasks each specialist A2A server accepts, from all callers together.
    agent_tasks_per_minute: int = Field(default=10, ge=0)
    agent_tasks_per_day: int = Field(default=300, ge=0)
    # Model tokens (input + output) one specialist task may use before it is
    # stopped. A normal task uses 6k-16k.
    agent_max_tokens_per_task: int = Field(default=60_000, ge=0)
    # Plans the web app starts: per browser address, and in total.
    web_plans_per_client_per_hour: int = Field(default=6, ge=0)
    web_plans_per_day: int = Field(default=60, ge=0)
    # Model tokens the Concierge may use on one plan. A normal plan uses ~10k.
    web_max_tokens_per_plan: int = Field(default=120_000, ge=0)

    # -- Agent economy --
    # One shared-secret key per agent; the ledger holds them all, each agent
    # only its own. Missing keys mean that agent cannot use the ledger.
    ledger_url: str = "http://127.0.0.1:8005"
    ledger_db_path: str = "ledger.db"
    economy_admin_key: SecretStr | None = None
    agent_key_concierge: SecretStr | None = None
    agent_key_travel: SecretStr | None = None
    agent_key_local: SecretStr | None = None
    agent_key_transit: SecretStr | None = None
    economy_daily_allowance_mc: int = Field(default=500_000, ge=0)
    economy_daily_cap_mc: int = Field(default=500_000, ge=0)
    economy_hold_seconds: float = Field(default=180.0, gt=0)
    economy_sweep_interval_seconds: float = Field(default=30.0, gt=0)
    # Concierge spend policy: caps on a single delegation and on one trip.
    economy_max_call_mc: int = Field(default=20_000, gt=0)
    economy_max_trip_mc: int = Field(default=45_000, ge=0)
    # Without a Concierge ledger key the web app simulates the economy: each
    # plan opens a wallet with a random budget in this range and charges it
    # from the agents' metered usage. See economy/simulation.py.
    economy_sim_enabled: bool = True
    economy_sim_budget_min_mc: int = Field(default=30_000, gt=0)
    economy_sim_budget_max_mc: int = Field(default=45_000, gt=0)

    # -- Public web app --
    web_plan_timeout_seconds: float = Field(default=360.0, gt=0)
    web_max_turns: int = Field(default=18, ge=1, le=50)
    web_max_concurrent_plans: int = Field(default=2, ge=1, le=20)
    # Visitors sign in with an account from WEB_VISITORS_DB (manage them with
    # `python -m web.visitors`). Each account may plan one trip by default.
    web_auth_enabled: bool = True
    web_visitors_db: str = "visitors.db"
    web_session_hours: float = Field(default=12.0, gt=0)
    # Optional owner account, created or updated at startup with no plan limit.
    web_owner_username: str | None = None
    web_owner_password: SecretStr | None = None
    # Public demo sign-in, printed on the sign-in page. Everyone who uses it
    # gets their own guest account with one plan. Blank either to turn it off.
    web_demo_username: str = "guest"
    web_demo_password: str = "atlas-demo"
    # Also count a plan against the visitor's network address, so clearing
    # cookies does not give a second plan. Turn off behind a proxy that hides
    # visitor addresses, or everyone will share one plan.
    web_demo_limit_by_address: bool = True

    # -- Logging --
    log_level: str = "INFO"
    log_format: LogFormat = LogFormat.PRETTY


class MissingAPIKeyError(RuntimeError):
    """Raised when code requests an API key that was not configured."""


# Services whose keys are tracked in Settings. Maps service name → field name.
_KEY_FIELDS: dict[str, str] = {
    "openai": "openai_api_key",
    "serpapi": "serpapi_api_key",
    "google_places": "google_places_api_key",
    "google_routes": "google_routes_api_key",
    "openweather": "openweather_api_key",
    "brave": "brave_api_key",
}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings instance (loaded and validated once)."""
    return Settings()


def get_api_key(service: str) -> str:
    """Return the API key for `service`, raising if unknown or unconfigured.

    Args:
        service: Lowercase service identifier, e.g. "openai", "serpapi".

    Raises:
        MissingAPIKeyError: If the service is unknown, or its key is not set.
    """
    key_field = _KEY_FIELDS.get(service.lower())
    if key_field is None:
        known = ", ".join(sorted(_KEY_FIELDS))
        raise MissingAPIKeyError(f"Unknown service '{service}'. Known services: {known}")

    settings = get_settings()
    secret: SecretStr | None = getattr(settings, key_field)
    if secret is None:
        env_var = key_field.upper()
        raise MissingAPIKeyError(f"API key for '{service}' is not configured. Set {env_var}.")
    return secret.get_secret_value()


def reset_settings_cache() -> None:
    """Drop the cached Settings. Useful in tests after mutating the environment."""
    get_settings.cache_clear()
