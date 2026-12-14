import asyncio
import logging
from unittest.mock import AsyncMock

import pytest

from api import pipeline
from api.database import Base, close_db, engine, init_db
from api.diff_parser import extract_before_after

CODE = "SOURCE_LINE = 1\n" * 10


@pytest.fixture
def github(monkeypatch):
    mock = AsyncMock()
    mock.get_file_content.return_value = CODE
    monkeypatch.setattr(pipeline, "GitHubService", lambda: mock)
    return mock


def run_review(create_tables=True):
    """Run the pipeline on a clean database and return the saved reviews."""

    async def run():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        if create_tables:
            await init_db()
        await pipeline.review_pipeline(7, "octo/repo", 3, "base", "head")
        saved = await pipeline.get_reviews("octo/repo", 3) if create_tables else []
        await close_db()
        return saved

    return asyncio.run(run())


@pytest.mark.parametrize(
    ("file_info", "before", "fetched"),
    [
        ({"filename": "a.py", "status": "modified"}, "a.py@base", ["a.py"]),
        ({"filename": "a.py", "status": "added"}, "", []),
        (
            {"filename": "a.py", "status": "renamed", "previous_filename": "old.py"},
            "old.py@base",
            ["old.py"],
        ),
    ],
)
def test_extract_before_after(file_info, before, fetched):
    github = AsyncMock()
    github.get_file_content.side_effect = lambda token, repo, ref, path: f"{path}@{ref}"
    result = asyncio.run(
        extract_before_after(github, "token", "octo/repo", "base", "head", file_info)
    )
    assert result == (before, "a.py@head")
    paths = [call.args[3] for call in github.get_file_content.await_args_list]
    assert paths == [*fetched, "a.py"]


def test_posts_and_saves_review(github, monkeypatch):
    monkeypatch.setattr(pipeline.model_service, "review", lambda *_: "Close the file.")
    github.get_pr_files.return_value = [
        {"filename": "a.py", "status": "modified"},
        {"filename": "gone.py", "status": "removed"},
    ]
    saved = run_review()

    github.post_review.assert_awaited_once()
    comments = github.post_review.await_args.args[-1]
    assert [(c["path"], c["body"]) for c in comments] == [("a.py", "Close the file.")]
    assert [(r["file_path"], r["review_comment"]) for r in saved] == [
        ("a.py", "Close the file.")
    ]


@pytest.mark.parametrize(
    ("code", "review"), [("x = 1\n", "Close the file."), (CODE, "Looks good to me")]
)
def test_posts_nothing_for_short_files_or_clean_reviews(
    github, monkeypatch, code, review
):
    monkeypatch.setattr(pipeline.model_service, "review", lambda *_: review)
    github.get_file_content.return_value = code
    github.get_pr_files.return_value = [{"filename": "a.py", "status": "modified"}]

    assert run_review() == []
    github.post_review.assert_not_awaited()


def test_database_errors_do_not_log_source_code(github, caplog):
    github.get_pr_files.return_value = [{"filename": "a.py", "status": "modified"}]
    with caplog.at_level(logging.INFO):
        run_review(create_tables=False)

    assert "Review pipeline failed for octo/repo#3" in caplog.text
    assert "SOURCE_LINE" not in caplog.text
    github.close.assert_awaited_once()
