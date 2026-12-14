import hashlib
import hmac
import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import api.main

PR_EVENT = {
    "action": "opened",
    "installation": {"id": 7},
    "repository": {"full_name": "octo/repo"},
    "pull_request": {"number": 3, "base": {"sha": "base"}, "head": {"sha": "head"}},
}


@pytest.fixture
def pipeline(monkeypatch):
    mock = AsyncMock()
    monkeypatch.setattr(api.main, "review_pipeline", mock)
    return mock


def send(payload, event="pull_request", secret="test-secret", sign=True):
    body = json.dumps(payload).encode()
    headers = {"X-GitHub-Event": event}
    if sign:
        digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        headers["X-Hub-Signature-256"] = f"sha256={digest}"
    return TestClient(api.main.app).post("/webhook", content=body, headers=headers)


@pytest.mark.parametrize("kwargs", [{"sign": False}, {"secret": "wrong"}])
def test_rejects_missing_or_invalid_signature(pipeline, kwargs):
    assert send(PR_EVENT, **kwargs).status_code == 401
    pipeline.assert_not_called()


@pytest.mark.parametrize("action", ["opened", "synchronize"])
def test_starts_review_for_pr_event(pipeline, action):
    assert send({**PR_EVENT, "action": action}).json() == {"status": "accepted"}
    pipeline.assert_awaited_once_with(
        installation_id=7,
        repo_full_name="octo/repo",
        pr_number=3,
        base_sha="base",
        head_sha="head",
    )


@pytest.mark.parametrize(
    ("event", "action"), [("ping", "opened"), ("pull_request", "closed")]
)
def test_ignores_other_events(pipeline, event, action):
    response = send({**PR_EVENT, "action": action}, event=event)
    assert response.json() == {"status": "ignored"}
    pipeline.assert_not_called()
