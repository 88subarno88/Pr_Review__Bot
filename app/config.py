"""Per-repo settings from `.prreviewer.yml`, and the App's own settings from the environment.

The repo file is read from the PR's base branch, never its head: a PR must not be
able to raise its own budget or switch categories off. A missing file means the
defaults; an invalid one means the defaults and a note in the review.
"""

import fnmatch
import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from review.findings import SEVERITIES, Category, Finding, Severity

CONFIG_FILE = ".prreviewer.yml"
PRICES = Path(__file__).resolve().parents[1] / "eval" / "prices.json"


class RepoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: list[Category] | None = None  # None: all of them
    min_severity: Severity = "low"
    ignore: list[str] = Field(default_factory=list)  # glob patterns on file paths
    max_cost_per_pr: float | None = Field(default=0.10, ge=0)  # US dollars; None: no cap
    max_cost_per_day: float | None = Field(default=1.00, ge=0)

    def ignored(self, path: str) -> bool:
        return any(fnmatch.fnmatch(path, pattern) for pattern in self.ignore)

    def keeps(self, f: Finding) -> bool:
        if self.categories is not None and f.category not in self.categories:
            return False
        # A finding with no severity (the local model's) is kept: it can't be ranked.
        return f.severity is None or SEVERITIES.index(f.severity) <= SEVERITIES.index(
            self.min_severity
        )


def parse_config(text: str | None) -> tuple[RepoConfig, str | None]:
    """The config in `text` and None, or the defaults and what was wrong with it."""
    if text is None:
        return RepoConfig(), None
    try:
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise ValueError("expected a mapping at the top level")
        return RepoConfig(**data), None
    except (yaml.YAMLError, ValidationError, ValueError, TypeError) as e:
        first = str(e).strip().splitlines()[0]
        return RepoConfig(), f"`{CONFIG_FILE}` is invalid, so the defaults were used: {first}"


def load_config(repo, ref: str) -> tuple[RepoConfig, str | None]:
    """The repo's config at `ref` (the PR's base branch)."""
    from github import GithubException

    try:
        content = repo.get_contents(CONFIG_FILE, ref=ref)
    except GithubException as e:
        if e.status == 404:
            return RepoConfig(), None
        raise
    return parse_config(content.decoded_content.decode("utf-8", errors="replace"))


def cost_usd(usage, model: str | None, prices_path: Path = PRICES) -> float:
    """What a review cost: as the provider reported it, else by its tokens at the
    model's price. A model without a price (a local one) is free."""
    if usage.cost_usd is not None:
        return usage.cost_usd
    price = json.loads(prices_path.read_text())["models"].get(model or "")
    if not price:
        return 0.0
    return (usage.input_tokens * price["input"] + usage.output_tokens * price["output"]) / 1e6


@dataclass(frozen=True)
class Settings:
    app_id: str
    private_key: str
    webhook_secret: str
    database_url: str | None  # None: an in-memory store (one process, nothing kept)
    fallback: str  # "local": the fine-tuned model when a cap is hit; "none": skip the review

    @classmethod
    def from_env(cls, env=os.environ) -> "Settings":
        missing = [k for k in ("GITHUB_APP_ID", "GITHUB_WEBHOOK_SECRET") if not env.get(k)]
        key = env.get("GITHUB_APP_PRIVATE_KEY")
        if not key and env.get("GITHUB_APP_PRIVATE_KEY_PATH"):
            key = Path(env["GITHUB_APP_PRIVATE_KEY_PATH"]).read_text()
        if not key:
            missing.append("GITHUB_APP_PRIVATE_KEY or GITHUB_APP_PRIVATE_KEY_PATH")
        if missing:
            raise SystemExit(f"Error: set {', '.join(missing)}.")
        fallback = env.get("BUDGET_FALLBACK", "local")
        if fallback not in ("local", "none"):
            raise SystemExit("Error: BUDGET_FALLBACK must be local or none.")
        return cls(
            env["GITHUB_APP_ID"],
            key,
            env["GITHUB_WEBHOOK_SECRET"],
            env.get("DATABASE_URL"),
            fallback,
        )
