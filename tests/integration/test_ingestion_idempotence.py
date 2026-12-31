"""FR-17 against LocalStack: records published twice and out of order leave the stored items as they
were after one publication in order; a record with a known identity and other bytes leaves the
stored item unchanged (the first write wins) and is found in the dead-letter queue with reason
conflict, its bytes and the stored hash; a message never published shows as a missing seq.

Run after make up (make test-int). Vehicles VAN-021 and VAN-022 belong to this test only
(ingestion.VEHICLES_BY_TEST). The start date changes on every run (run_date, base 2050) and the
test first checks that none of its items exists at that date. So every run publishes sentinels
that are not yet stored, and waiting for them means the function has processed everything
published before them: one shard, parallelization factor 1, so batches of a shard in order. The
changed bytes hold the run's date, so the test takes only its own message from the queue.
"""

import base64
import hashlib
import json
from collections import defaultdict
from typing import Any

import pytest
from ingestion import (
    expected_sk,
    plans,
    publish,
    published_fields,
    run,
    run_date,
    stored,
    take_messages,
    vans,
    wait_for,
)

from pipeline.query import missing_seqs
from simulator.serialise import Payload

pytestmark = pytest.mark.integration

TEST = "test_ingestion_idempotence"
DROPPING = "VAN-021"
CHANGING = "VAN-022"
DROPPED_INDEX = 10  # of DROPPING's periodic messages
CHANGED_INDEX = 5  # of CHANGING's periodic messages
CHANGED_SIGNAL = "vehicle_ref_speed"
WAIT_S = 60.0


def changed_bytes(data: bytes) -> bytes:
    """The same message (same identity) with one signal statistic changed."""
    doc = json.loads(data)
    doc["signals"][CHANGED_SIGNAL]["max"] += 1
    return json.dumps(doc, separators=(",", ":")).encode()


def test_duplicates_reordering_and_conflicts_leave_the_items_unchanged(
    dynamodb: Any, sqs: Any, outputs: dict[str, Any]
) -> None:
    date = run_date(2050)
    vehicles = vans(TEST)
    ids = [v.id for v in vehicles]

    # Precondition, counted: nothing of this test's vehicles at this date yet.
    already = {v: len(stored(dynamodb, v, date)) for v in ids}
    assert already == dict.fromkeys(ids, 0), f"{date}: items already stored {already}"

    payloads = run(vehicles, date, plans([400.0], []))
    by_vehicle: dict[str, list[Payload]] = defaultdict(list)
    for payload in payloads:
        by_vehicle[payload.partition_key].append(payload)

    def periodic(vehicle: str) -> list[Payload]:
        return [p for p in by_vehicle[vehicle] if json.loads(p.data)["message_type"] == "periodic"]

    sentinel_1 = [by_vehicle[v][-2] for v in ids]
    sentinel_2 = [by_vehicle[v][-1] for v in ids]
    dropped = periodic(DROPPING)[DROPPED_INDEX]
    target = periodic(CHANGING)[CHANGED_INDEX]
    # Preconditions: the dropped and the changed messages are neither sentinel.
    assert dropped not in sentinel_1 + sentinel_2
    assert target not in sentinel_1 + sentinel_2
    dropped_seq = json.loads(dropped.data)["seq"]

    phase_a = [p for p in payloads if p not in sentinel_1 + sentinel_2 and p != dropped]

    def keys(batch: list[Payload]) -> dict[str, set[str]]:
        found: dict[str, set[str]] = defaultdict(set)
        for p in batch:
            found[p.partition_key].add(expected_sk(published_fields(p.data)))
        return found

    def all_stored(batch: list[Payload]) -> bool:
        return all(set(stored(dynamodb, v, date)) >= k for v, k in keys(batch).items())

    def snapshot() -> dict[str, dict[str, dict[str, Any]]]:
        return {v: stored(dynamodb, v, date) for v in ids}

    # A: once, in order.
    publish(phase_a)
    wait_for(lambda: all_stored(phase_a), WAIT_S, "phase A in the table")
    first = snapshot()

    # B: the same records twice, in reverse order, then the first sentinels in a later call.
    publish(list(reversed(phase_a)) * 2)
    publish(sentinel_1)
    wait_for(lambda: all_stored(sentinel_1), WAIT_S, "sentinel 1 in the table")
    second = snapshot()
    sentinel_keys = keys(sentinel_1)
    without_sentinels = {
        v: {sk: item for sk, item in items.items() if sk not in sentinel_keys[v]}
        for v, items in second.items()
    }
    assert without_sentinels == first

    # C: a known identity with other bytes, then the second sentinels.
    changed = Payload(target.partition_key, changed_bytes(target.data))
    assert changed.data != target.data
    assert expected_sk(json.loads(changed.data)) == expected_sk(json.loads(target.data))
    publish([changed])
    publish(sentinel_2)
    wait_for(lambda: all_stored(sentinel_2), WAIT_S, "sentinel 2 in the table")
    target_sk = expected_sk(json.loads(target.data))
    assert stored(dynamodb, CHANGING, date)[target_sk] == first[CHANGING][target_sk]
    # The conflicting record is in the queue, once: phase B republished the target itself, as
    # duplicates, which are never sent.
    messages = take_messages(sqs, outputs["dlq_url"], hashlib.sha256(changed.data).hexdigest())
    assert [
        (m["reason"], m["stored_sha256"], base64.b64decode(m["payload_base64"])) for m in messages
    ] == [("conflict", hashlib.sha256(target.data).hexdigest(), changed.data)]

    # The message never published is the only gap of its vehicle.
    seqs = [item["seq"] for item in stored(dynamodb, DROPPING, date).values()]
    assert missing_seqs(int(seq) for seq in seqs) == [dropped_seq]
