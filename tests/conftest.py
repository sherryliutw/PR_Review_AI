"""Set config before any `api` import, so tests never use a real .env, GPU or database."""

import os
import tempfile

os.environ.update(
    SKIP_MODEL_LOAD="true",
    GITHUB_APP_ID="1",
    GITHUB_WEBHOOK_SECRET="test-secret",
    GITHUB_PRIVATE_KEY_PATH="/nonexistent.pem",
    DATABASE_URL=f"sqlite+aiosqlite:///{tempfile.mkdtemp()}/test.db",
)
