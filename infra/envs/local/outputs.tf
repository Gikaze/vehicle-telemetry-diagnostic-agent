output "stream_name" {
  description = "Name of the telemetry stream."
  value       = module.kinesis.name
}

output "stream_arn" {
  description = "ARN of the telemetry stream."
  value       = module.kinesis.arn
}
