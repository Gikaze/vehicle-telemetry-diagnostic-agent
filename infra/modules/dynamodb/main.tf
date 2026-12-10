# One item per message. Partition key: the vehicle; sort key: M#<window_start> for a periodic message,
# E#<window_start>#<signal> for an event, E#<window_start>#dtcs#<code> for a DTC event, so the lexical
# order of a vehicle's keys is its time order.
resource "aws_dynamodb_table" "this" {
  name         = var.name
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "vehicle_id"
  range_key    = "sk"

  attribute {
    name = "vehicle_id"
    type = "S"
  }

  attribute {
    name = "sk"
    type = "S"
  }

  # Default encryption (AWS owned key), no TTL, no stream, no index, no deletion protection, no
  # point-in-time recovery: the table is disposable like the stream.
}
