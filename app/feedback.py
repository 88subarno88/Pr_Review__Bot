"""What people do with the bot's findings (S17): the signal for whether it helps.

Four kinds, each counted once per person (`actor` is a hash of the login):

- thumbs_up, thumbs_down: 👍 and 👎 reactions on the comment. GitHub sends no
  webhook for reactions, so `sweep` reads them every SWEEP_EVERY.
- resolved: the comment's thread was resolved (webhook
  `pull_request_review_thread`; unresolving removes it).
- replied: someone answered the comment (webhook `pull_request_review_comment`).
- applied: the suggestion's code is now in the PR's head, at or near the line
  (`sweep`), whether by "Commit suggestion" or by hand.

Comments by bots don't count, nor do reactions by them.
"""

import hashlib
import logging
from datetime import timedelta

from github import GithubException

log = logging.getLogger("app.feedback")

SWEEP_EVERY = timedelta(minutes=10)
SWEEP_DAYS = 14  # findings older than this aren't checked any more
NEAR = 10  # lines either side of the finding where its applied suggestion may be
REACTIONS = {"+1": "thumbs_up", "-1": "thumbs_down"}
EVENTS = {"pull_request_review_thread", "pull_request_review_comment"}


def actor(login: str) -> str:
    return hashlib.sha256(login.encode()).hexdigest()[:12]


def _human(user: dict | None) -> bool:
    return bool(user) and user.get("type") != "Bot"


def from_webhook(event: str, payload: dict, store) -> int:
    """Feedback rows a webhook added (or removed, as a negative count)."""
    action, sender = payload.get("action"), payload.get("sender") or {}
    if event == "pull_request_review_thread" and action in ("resolved", "unresolved"):
        if not _human(sender):
            return 0
        changed = 0
        for comment in payload["thread"]["comments"]:
            finding = store.finding_for_comment(comment["id"])
            if finding is None:
                continue
            if action == "resolved":
                changed += store.add_feedback(finding, "resolved", actor(sender["login"]))
            else:
                store.remove_feedback(finding, "resolved")
                changed -= 1
        return changed
    if event == "pull_request_review_comment" and action == "created":
        comment = payload["comment"]
        parent = comment.get("in_reply_to_id")
        if not parent or not _human(comment.get("user")):
            return 0
        finding = store.finding_for_comment(parent)
        if finding is None:
            return 0
        return int(store.add_feedback(finding, "replied", actor(comment["user"]["login"])))
    return 0


def applied(suggestion: str, content: str, line: int, near: int = NEAR) -> bool:
    """Whether the suggestion's lines appear, in order and together, near `line`."""
    wanted = [s.strip() for s in suggestion.strip("\n").splitlines()]
    if not any(wanted):
        return False
    lines = [s.strip() for s in content.splitlines()]
    first = max(line - 1 - near, 0)
    last = min(line - 1 + near, len(lines) - len(wanted))
    return any(lines[i : i + len(wanted)] == wanted for i in range(first, last + 1))


def sweep(store, github_for, now, days: int = SWEEP_DAYS) -> int:
    """Read reactions and applied suggestions for recent findings. Returns how
    many feedback rows it added."""
    added, prs, files = 0, {}, {}
    for f in store.recent_findings(now() - timedelta(days=days)):
        key = (f["repo"], f["pr_number"])
        try:
            if key not in prs:
                repo = github_for(f["installation_id"]).get_repo(f["repo"])
                prs[key] = (repo, repo.get_pull(f["pr_number"]))
            repo, pr = prs[key]
            comment = pr.get_review_comment(f["comment_id"])
            for reaction in comment.get_reactions():
                kind = REACTIONS.get(reaction.content)
                if kind and reaction.user.type != "Bot":
                    added += store.add_feedback(f["id"], kind, actor(reaction.user.login))
            if f["suggestion"] and pr.head.sha != f["head_sha"]:
                at = (f["path"], pr.head.sha)
                if at not in files:
                    blob = repo.get_contents(f["path"], ref=pr.head.sha)
                    files[at] = blob.decoded_content.decode("utf-8", errors="replace")
                if applied(f["suggestion"], files[at], f["line"]):
                    added += store.add_feedback(f["id"], "applied", "code")
        except GithubException as e:
            if e.status != 404:  # a deleted comment or file: nothing to read
                raise
    if added:
        log.info("feedback sweep: %d new rows", added)
    return added
