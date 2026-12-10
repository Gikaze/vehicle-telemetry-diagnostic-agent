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
  name              = "/aws/lambda/${var.function_name}"
  retention_in_days = var.log_retention_days
}

resource "aws_lambda_function" "this" {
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
    }
  }

  depends_on = [aws_cloudwatch_log_group.this, aws_iam_role_policy.this]
}

# Starts at TRIM_HORIZON (safe: writes are idempotent, and nothing published before the first poll is
# lost), with no batching window and one batch per shard at a time, so order is kept within a shard.
# No failure settings yet: processing errors are handled with FR-19.
resource "aws_lambda_event_source_mapping" "this" {
  function_name                      = aws_lambda_function.this.arn
  event_source_arn                   = var.stream_arn
  starting_position                  = "TRIM_HORIZON"
  batch_size                         = var.batch_size
  maximum_batching_window_in_seconds = 0
  parallelization_factor             = 1
}
