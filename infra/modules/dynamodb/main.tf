# One item per message. Partition key: the vehicle; sort key: M#<window_start> for a periodic message,
# E#<window_start>#<signal> for an event, E#<window_start>#dtcs#<code> for a DTC event. Within one
# prefix (M# or E#) the lexical order of a vehicle's keys is their time order; every E# key sorts
# before every M# key, so a time-ordered read stays inside one prefix.
resource "aws_dynamodb_table" "this" {
  #checkov:skip=CKV_AWS_28:a disposable demo environment, destroyed after each demo; continuous backups are a production choice
  #checkov:skip=CKV_AWS_119:encrypted at rest with the AWS owned key at no additional charge; a customer managed key is billed monthly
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
