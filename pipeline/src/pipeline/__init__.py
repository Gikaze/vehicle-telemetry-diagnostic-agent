"""Telemetry pipeline: the Lambda function that ingests the Kinesis stream into DynamoDB.

A message is stored under the identity of the simulator spec (docs/simulator-spec.md, section 5):
partition key `vehicle_id`, sort key `sk` built from `message_type`, `window_start` and, for an
event, its trigger (message.py).
"""
