"""Shared fakes. No test touches the network: pytest-socket blocks it."""

from types import SimpleNamespace

import pytest


def make_file(filename="app.py", status="modified", patch="@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n"):
    """A changed file as PyGithub's PullRequest.get_files() returns it."""
    return SimpleNamespace(filename=filename, status=status, patch=patch)


class FakePR:
    """The parts of a PyGithub PullRequest the bot uses. Records posted reviews."""

    def __init__(self, files, title="Fix bug", body="Fixes the thing.", number=7, base="main"):
        self.title, self.body, self.number = title, body, number
        self.base = SimpleNamespace(ref=base)
        self.head = SimpleNamespace(sha="head-sha")
        self._files = files
        self.reviews = []
        self.review_comments = []  # already on the PR, as get_review_comments() returns them

    def get_files(self):
        return list(self._files)

    def create_review(self, **kwargs):
        self.reviews.append(kwargs)

    def get_review_comments(self):
        return list(self.review_comments)


class FakeRepo:
    """Serves file contents, keyed by path or by (path, ref); a missing one raises like PyGithub."""

    def __init__(self, contents=None, pr=None):
        self.contents = contents or {}
        self.pr = pr

    def get_contents(self, path, ref):
        key = (path, ref) if (path, ref) in self.contents else path
        if key not in self.contents:
            raise FileNotFoundError(path)
        return SimpleNamespace(decoded_content=self.contents[key].encode())

    def get_pull(self, number):
        return self.pr

    def get_commit(self, sha):
        return SimpleNamespace(sha=sha)


@pytest.fixture
def bot_env(monkeypatch):
    for key, value in {"GITHUB_TOKEN": "t", "REPO_NAME": "o/r", "PR_NUMBER": "7"}.items():
        monkeypatch.setenv(key, value)
    for key in (
        "BACKEND",
        "DRY_RUN",
        "ANALYZERS",
        "AGENT",
        "RETRIEVAL",
        "SAMPLES",
        "VERIFY",
        "MIN_SCORE",
        "DEFENSES",
    ):
        monkeypatch.delenv(key, raising=False)
    # The default analyzer floor runs the analyzers; no tools or rule downloads here.
    import review.analyzers.runner as runner

    monkeypatch.setattr(runner, "run_analyzers", lambda units, tools: ({k: [] for k in units}, []))
