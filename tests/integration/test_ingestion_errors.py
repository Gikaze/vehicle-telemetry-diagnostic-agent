"""FR-19 against LocalStack: a malformed record goes to the dead-letter queue with its bytes, and
the valid records published with it, before and after it in the same call, are all stored.

Run after make up (make test-int). Vehicle VAN-051 belongs to this test only
(ingestion.VEHICLES_BY_TEST). The start date changes on every run (run_date, base 2060) and the
test first checks that none of its items exists at that date; the malformed bytes hold the time of
the run, so they differ on every run too. The last valid record is published in a second call,
which gets later sequence numbers: once it is stored, the function has dealt with every record of
the first call (one shard, parallelization factor 1, so batches of a shard in order). The test
assumes nothing about the order of records inside one PutRecords request.

The queue persists across runs and also holds Lambda's own failure records: the test takes only
the messages with the hash of its malformed bytes (take_messages) and never purges the queue.
"""

import base64
import hashlib
import json
import time
import uuid
from typing import Any

import pytest
from ingestion import (
    expected_sk,
    plans,
    publish,
    run,
    run_date,
    stored,
    take_messages,
    vans,
    wait_for,
)

from simulator.publishers import requests
from simulator.serialise import Payload

pytestmark = pytest.mark.integration

TEST = "test_ingestion_errors"
VEHICLE = "VAN-051"
WAIT_S = 60.0


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_a_malformed_record_goes_to_the_queue_and_the_next_records_are_stored(
    dynamodb: Any, sqs: Any, outputs: dict[str, Any]
) -> None:
    date = run_date(2060)

    # Precondition, counted: nothing of this vehicle at this date yet.
    already = len(stored(dynamodb, VEHICLE, date))
    assert already == 0, f"{date}: {already} items already stored"

    payloads = run(vans(TEST), date, plans([400.0], []))
    *rest, last = payloads
    before, after = rest[: len(rest) // 2], rest[len(rest) // 2 :]
    assert before and after, f"{len(payloads)} messages published, too few to surround the record"
    malformed = Payload(VEHICLE, b"\xff not JSON, run " + str(time.time_ns()).encode())
    first = [*before, malformed, *after]
    # Precondition: the first call is one PutRecords request.
    assert len(list(requests(first))) == 1

    publish(first)
    publish([last])

    valid = [*before, *after, last]
    expected = {expected_sk(json.loads(p.data)): sha256(p.data) for p in valid}
    assert len(expected) == len(valid)  # precondition: one item per valid record

    def all_stored() -> bool:
        return set(stored(dynamodb, VEHICLE, date)) >= set(expected)

    wait_for(all_stored, WAIT_S, "every valid record of both calls in the table")
    items = stored(dynamodb, VEHICLE, date)
    assert {sk: item["payload_sha256"] for sk, item in items.items()} == expected

    messages = take_messages(sqs, outputs["dlq_url"], sha256(malformed.data))
    assert [
        (m["reason"], m["partition_key"], base64.b64decode(m["payload_base64"])) for m in messages
    ] == [("invalid_record", VEHICLE, malformed.data)]


def take_marked(sqs: Any, queue_url: str, marker: str) -> int:
    """Reads the whole queue once, deletes the messages carrying `marker` and makes the others
    visible again; the number deleted."""
    found = 0
    others: list[str] = []
    while True:
        messages = sqs.receive_message(
            QueueUrl=queue_url, MaxNumberOfMessages=10, VisibilityTimeout=60, WaitTimeSeconds=1
        ).get("Messages", [])
        if not messages:
            break
        for message in messages:
            if json.loads(message["Body"]).get("test_marker") == marker:
                sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=message["ReceiptHandle"])
                found += 1
            else:
                others.append(message["ReceiptHandle"])
    for handle in others:
        sqs.change_message_visibility(QueueUrl=queue_url, ReceiptHandle=handle, VisibilityTimeout=0)
    return found


def test_take_messages_leaves_lambda_failure_records_in_the_queue(
    sqs: Any, outputs: dict[str, Any]
) -> None:
    """A body shaped like Lambda's failure record, without payload_sha256, is neither taken nor
    deleted, and is readable again once take_messages returns."""
    queue_url = outputs["dlq_url"]
    marker = str(uuid.uuid4())
    failure_record = {
        "version": "1.0",
        "requestContext": {"condition": "RetryAttemptsExhausted", "approximateInvokeCount": 6},
        "KinesisBatchInfo": {"shardId": "shardId-000000000000", "batchSize": 5},
        "test_marker": marker,
    }
    sqs.send_message(QueueUrl=queue_url, MessageBody=json.dumps(failure_record))

    assert take_messages(sqs, queue_url, sha256(marker.encode())) == []
    assert take_marked(sqs, queue_url, marker) == 1
