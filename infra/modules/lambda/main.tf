# The zip holds our code only: the function uses the boto3 of its python3.12 runtime. Entries have a
# fixed timestamp in the provider; the fixed file mode and the excluded bytecode keep the archive, and
# so source_code_hash, unchanged until the code changes.
data "archive_file" "this" {
  type             = "zip"
  source_dir       = var.source_dir
  output_path      = "${var.build_dir}/${var.function_name}.zip"
  output_file_mode = "0644"
  excludes         = ["**/__pycache__", "**/__pycache__/**", "**/*.pyc"]
}

resource "aws_cloudwatch_log_group" "this" {
  #checkov:skip=CKV_AWS_338:a disposable demo environment, destroyed after each demo; long retention is a production choice
  #checkov:skip=CKV_AWS_158:CloudWatch Logs always encrypts log data at rest; a customer managed key is billed monthly
  name              = "/aws/lambda/${var.function_name}"
  retention_in_days = var.log_retention_days
}

resource "aws_lambda_function" "this" {
  #checkov:skip=CKV_AWS_50:no tracing in this project; the function logs its counts as Embedded Metric Format lines
  #checkov:skip=CKV_AWS_115:invoked only by the Kinesis event source mapping, which runs one batch per shard at a time (parallelization_factor 1), so concurrency is bounded by the shard count
  #checkov:skip=CKV_AWS_116:a function's dead-letter queue receives failed asynchronous invocations only; the event source mapping invokes it synchronously, so failed batches go to the mapping's on-failure destination
  #checkov:skip=CKV_AWS_117:no private resource to reach: the function calls only AWS service endpoints, and the project defines no VPC
  #checkov:skip=CKV_AWS_173:the variables are the table name and the queue URL, not secrets; Lambda encrypts environment variables at rest with an AWS managed key by default
  #checkov:skip=CKV_AWS_272:the zip is built by Terraform from the reviewed repository source; the project has no signing profile
  function_name    = var.function_name
  role             = aws_iam_role.this.arn
  runtime          = "python3.12"
  architectures    = ["x86_64"]
  handler          = "pipeline.handler.handler"
  filename         = data.archive_file.this.output_path
  source_code_hash = data.archive_file.this.output_base64sha256
  memory_size      = var.memory_size
  timeout          = var.timeout

  environment {
    variables = {
      TABLE_NAME = var.table_name
      DLQ_URL    = var.dlq_url
    }
  }

  depends_on = [aws_cloudwatch_log_group.this, aws_iam_role_policy.this]
}

# Starts at TRIM_HORIZON (safe: writes are idempotent, and nothing published before the first poll is
# lost), with no batching window and one batch per shard at a time, so order is kept within a shard.
# Failures (FR-19): the mapping accepts partial batch responses, retries a failed batch a limited
# number of times, then sends the batch's metadata, not its records, to the queue. The record age is
# left at its default, no limit but the stream's retention. No bisection.
resource "aws_lambda_event_source_mapping" "this" {
  function_name                      = aws_lambda_function.this.arn
  event_source_arn                   = var.stream_arn
  starting_position                  = "TRIM_HORIZON"
  batch_size                         = var.batch_size
  maximum_batching_window_in_seconds = 0
  parallelization_factor             = 1
  function_response_types            = ["ReportBatchItemFailures"]
  maximum_retry_attempts             = var.maximum_retry_attempts

  destination_config {
    on_failure {
      destination_arn = var.dlq_arn
    }
  }
}
