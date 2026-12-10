"""Reads of the telemetry table: a vehicle's latest measurements (FR-05) and the gaps in its
sequence counter (FR-17)."""

from collections.abc import Iterable
from typing import Any


def latest_measurements(client: Any, table: str, vehicle_id: str, n: int) -> list[dict[str, Any]]:
    """The `n` latest periodic items of `vehicle_id`, newest first, in one Query: the partition is
    the vehicle, the sort key prefix M# selects periodic messages, and the descending sort key
    order is the time order (message.py)."""
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    response = client.query(
        TableName=table,
        KeyConditionExpression="vehicle_id = :v AND begins_with(sk, :m)",
        ExpressionAttributeValues={":v": {"S": vehicle_id}, ":m": {"S": "M#"}},
        ScanIndexForward=False,
        Limit=n,
    )
    return response["Items"]


def missing_seqs(seqs: Iterable[int]) -> list[int]:
    """The sequence numbers absent below the highest of `seqs`, in order. A vehicle's counter
    starts at 0 on every run (simulator spec, section 5), so the numbers of one run only."""
    present = set(seqs)
    if not present:
        return []
    return [seq for seq in range(max(present)) if seq not in present]
