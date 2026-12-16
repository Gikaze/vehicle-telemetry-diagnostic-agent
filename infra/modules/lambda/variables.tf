variable "function_name" {
  description = "Name of the function; also names its log group, its role and its zip."
  type        = string
}

variable "source_dir" {
  description = "Directory zipped as the function's code. It holds the package directory itself (pipeline/src, not pipeline/src/pipeline), so the zip keeps the package path the handler imports."
  type        = string
}

variable "build_dir" {
  description = "Git-ignored directory where the zip is written."
  type        = string
}

variable "stream_arn" {
  description = "ARN of the Kinesis stream that triggers the function."
  type        = string
}

variable "table_name" {
  description = "Name of the DynamoDB table the function writes to, given as TABLE_NAME."
  type        = string
}

variable "table_arn" {
  description = "ARN of the DynamoDB table the function writes to."
  type        = string
}

variable "dlq_url" {
  description = "URL of the dead-letter queue, given as DLQ_URL."
  type        = string
}

variable "dlq_arn" {
  description = "ARN of the dead-letter queue: the mapping's on-failure destination, and the only queue the role may send to."
  type        = string
}

variable "maximum_retry_attempts" {
  description = "Times the mapping retries a failed batch before it gives up. 5, a choice and not a calculation: the SDK already retries each call inside an invocation."
  type        = number
  default     = 5
}

variable "memory_size" {
  description = "Memory in MB. 128, the minimum: the code is I/O-bound (one PutItem per record, one SendMessage per rejected record) and the zip holds no dependency beyond the runtime's boto3."
  type        = number
  default     = 128
}

variable "timeout" {
  description = "Timeout in seconds. 30: the 3 s default leaves no margin for a cold start plus up to batch_size sequential PutItem calls and one SendMessage per rejected record; a timed-out batch is retried, which the conditional write makes harmless for the table and which may send a message to the queue twice."
  type        = number
  default     = 30
}

variable "batch_size" {
  description = "Most records per invocation. 100, the Kinesis default: about 10 s of the whole fleet's output, so it binds only on a backlog."
  type        = number
  default     = 100
}

variable "log_retention_days" {
  description = "Days the function's logs are kept. 7: local logs are disposable."
  type        = number
  default     = 7
}
