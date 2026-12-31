variable "name" {
  description = "Name of the queue, unique in its account and region."
  type        = string
}

variable "message_retention_seconds" {
  description = "Seconds a message is kept. 14 days by default, the maximum: rejected records wait for a person."
  type        = number
  default     = 1209600
}

variable "max_message_size" {
  description = "Largest message in bytes. 1 MiB by default, the maximum; the provider's own default is 256 KiB."
  type        = number
  default     = 1048576
}
