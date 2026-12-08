variable "name" {
  description = "Name of the Kinesis data stream, unique in its account and region."
  type        = string
}

variable "shard_count" {
  description = "Shards of the stream in provisioned mode. One by default: the On-demand Advantage mode has a billing minimum, and records are spread by the publisher's partition key (vehicle_id), not here."
  type        = number
  default     = 1
}

variable "retention_period" {
  description = "Hours a record stays readable. 24 by default, the minimum the provider accepts."
  type        = number
  default     = 24
}
