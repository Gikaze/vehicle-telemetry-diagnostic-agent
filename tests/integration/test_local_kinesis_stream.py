"""The telemetry stream that make up creates on LocalStack from infra/envs/local.

Run after make up (make test-int). The stream name and ARN come from the Terraform state through
`terraform output`, which calls no provider. The expected values are written here, not read from
the module or the environment: provisioned mode, one open shard, 24 h retention, KMS encryption,
in eu-central-1 under the LocalStack account. The client is the simulator's guarded LocalStack
client with the dummy `test` credentials, so no profile or ~/.aws file is read.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from simulator.publishers import kinesis_client, local_endpoint

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
STREAM_NAME = "vtda-telemetry"
STREAM_ARN = "arn:aws:kinesis:eu-central-1:000000000000:stream/vtda-telemetry"


def terraform_outputs() -> dict[str, object]:
    """The output values of infra/envs/local, read from its state."""
    result = subprocess.run(
        ["terraform", "-chdir=infra/envs/local", "output", "-json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return {name: output["value"] for name, output in json.loads(result.stdout).items()}


def test_make_up_creates_the_telemetry_stream() -> None:
    outputs = terraform_outputs()
    assert outputs.get("stream_name") == STREAM_NAME, f"outputs {outputs} (run make up first)"
    assert outputs.get("stream_arn") == STREAM_ARN, f"outputs {outputs} (run make up first)"

    endpoint = local_endpoint(os.environ.get("AWS_ENDPOINT_URL", "http://localhost:4566"))
    client = kinesis_client(endpoint, "eu-central-1", "test", "test")
    summary = client.describe_stream_summary(StreamName=outputs["stream_name"])[
        "StreamDescriptionSummary"
    ]

    assert summary["StreamARN"] == STREAM_ARN
    assert summary["StreamStatus"] == "ACTIVE"
    assert summary.get("StreamModeDetails", {}).get("StreamMode") == "PROVISIONED"
    assert summary["OpenShardCount"] == 1
    assert summary["RetentionPeriodHours"] == 24
    assert summary.get("EncryptionType") == "KMS"
