module "kinesis" {
  source = "../../modules/kinesis"

  name = "vtda-telemetry"
}

module "dynamodb" {
  source = "../../modules/dynamodb"

  name = "vtda-telemetry"
}

module "ingest" {
  source = "../../modules/lambda"

  function_name = "vtda-ingest"
  # pipeline/src holds only the pipeline package; the zip lands in the git-ignored build/.
  source_dir = "${path.module}/../../../pipeline/src"
  build_dir  = "${path.module}/build"
  stream_arn = module.kinesis.arn
  table_name = module.dynamodb.name
  table_arn  = module.dynamodb.arn
}
