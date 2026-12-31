output "stream_name" {
  description = "Name of the telemetry stream."
  value       = module.kinesis.name
}

output "stream_arn" {
  description = "ARN of the telemetry stream."
  value       = module.kinesis.arn
}

output "table_name" {
  description = "Name of the telemetry table."
  value       = module.dynamodb.name
}

output "table_arn" {
  description = "ARN of the telemetry table."
  value       = module.dynamodb.arn
}

output "dlq_name" {
  description = "Name of the dead-letter queue."
  value       = module.dlq.name
}

output "dlq_arn" {
  description = "ARN of the dead-letter queue."
  value       = module.dlq.arn
}

output "dlq_url" {
  description = "URL of the dead-letter queue."
  value       = module.dlq.url
}

output "function_name" {
  description = "Name of the ingest function."
  value       = module.ingest.function_name
}

output "event_source_mapping_uuid" {
  description = "UUID of the mapping from the stream to the ingest function."
  value       = module.ingest.event_source_mapping_uuid
}
