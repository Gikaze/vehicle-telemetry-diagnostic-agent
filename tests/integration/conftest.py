"""Fixtures of the integration tests: the outputs of infra/envs/local and guarded DynamoDB and SQS
clients.

Helpers and the vehicles each test owns live in ingestion.py (imported as `ingestion`): a test file
cannot import from this conftest by name, since tests/conftest.py loads as `conftest` too.
"""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from ingestion import client

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def outputs() -> dict[str, Any]:
    """The output values of infra/envs/local, read from its state (no provider call)."""
    result = subprocess.run(
        ["terraform", "-chdir=infra/envs/local", "output", "-json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    values = {name: output["value"] for name, output in json.loads(result.stdout).items()}
    assert "table_name" in values, f"outputs {sorted(values)} (run make up first)"
    return values


@pytest.fixture(scope="module")
def dynamodb() -> Any:
    return client("dynamodb")


@pytest.fixture(scope="module")
def sqs() -> Any:
    return client("sqs")
