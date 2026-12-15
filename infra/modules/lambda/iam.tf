data "aws_iam_policy_document" "trust" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "this" {
  name               = var.function_name
  assume_role_policy = data.aws_iam_policy_document.trust.json
}

# Least privilege (NFR-04): each action is scoped to this function's own resources. Not granted:
# kinesis:SubscribeToShard (consumer resource; no enhanced fan-out consumer), kinesis:ListStreams
# (the Lambda docs say an event source mapping does not need it), logs:CreateLogGroup (Terraform
# creates the group), kms:Decrypt (the Kinesis docs require no custom permission for the AWS managed
# key), dynamodb:GetItem (the Service Authorization Reference lists only PutItem for PutItem),
# sqs:GetQueueAttributes and sqs:GetQueueUrl (the Lambda docs ask only for the permission to send to
# an SQS on-failure destination, and the queue's URL is configuration).
# LocalStack does not enforce IAM: the AWS smoke test later in M2 checks this policy.
data "aws_iam_policy_document" "access" {
  statement {
    sid       = "WriteOwnLogStreams"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.this.arn}:log-stream:*"]
  }

  statement {
    sid = "ReadTelemetryStream"
    actions = [
      "kinesis:DescribeStream",
      "kinesis:DescribeStreamSummary",
      "kinesis:GetRecords",
      "kinesis:GetShardIterator",
      "kinesis:ListShards",
    ]
    resources = [var.stream_arn]
  }

  statement {
    sid       = "PutTelemetryItems"
    actions   = ["dynamodb:PutItem"]
    resources = [var.table_arn]
  }

  statement {
    sid       = "SendToDeadLetterQueue"
    actions   = ["sqs:SendMessage"]
    resources = [var.dlq_arn]
  }
}

resource "aws_iam_role_policy" "this" {
  name   = "${var.function_name}-access"
  role   = aws_iam_role.this.id
  policy = data.aws_iam_policy_document.access.json
}
