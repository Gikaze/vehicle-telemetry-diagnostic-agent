# A standard queue, encrypted at rest with keys that SQS manages (no KMS key, so no KMS permission).
# No queue policy: the sender is a role of the same account, allowed by its own policy.
resource "aws_sqs_queue" "this" {
  name                      = var.name
  sqs_managed_sse_enabled   = true
  message_retention_seconds = var.message_retention_seconds
  max_message_size          = var.max_message_size
}
