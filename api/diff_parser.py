"""
Extract before/after code from PR file changes.

Strategy: fetch full file content at base_sha (before) and head_sha (after).
This matches the training data format better than parsing unified diffs.
"""

import re

from api.github_service import GitHubService

HUNK_HEADER = re.compile(r"@@ -\d+(?:,\d+)? \+(\d+)")


def first_changed_line(patch: str) -> int | None:
    """
    Line number (in the new file) of the first added line in a GitHub patch.

    GitHub only accepts inline comments on lines inside the diff. If the patch
    only deletes lines, returns the first line of its first hunk instead.
    Returns None if the patch has no hunks.
    """
    fallback = line = None
    for text in patch.splitlines():
        if header := HUNK_HEADER.match(text):
            line = int(header[1])
            fallback = fallback or line
        elif line is not None:
            if text.startswith("+"):
                return line
            if not text.startswith(("-", "\\")):
                line += 1
    return fallback


async def extract_before_after(
    github: GitHubService,
    token: str,
    repo_full_name: str,
    base_sha: str,
    head_sha: str,
    file_info: dict,
) -> tuple[str, str]:
    """
    Fetch file content at base and head commits.

    Args:
        file_info: A single entry from GitHub's PR files endpoint.

    Returns:
        (before_code, after_code)

    Edge cases:
        - New file (status="added"): before_code is empty
        - Renamed file: uses previous_filename for before
    """
    file_path = file_info["filename"]
    status = file_info["status"]

    # New file — no before version
    if status == "added":
        before_code = ""
    else:
        before_path = file_info.get("previous_filename", file_path)
        before_code = await github.get_file_content(
            token, repo_full_name, base_sha, before_path
        )

    after_code = await github.get_file_content(
        token, repo_full_name, head_sha, file_path
    )

    return before_code, after_code
