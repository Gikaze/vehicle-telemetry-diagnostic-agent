# LocalStack only. `lstk terraform` (make up) adds a generated provider override with the endpoint,
# the region and dummy credentials; allowed_account_ids is not overridden, so the provider refuses any
# account but the LocalStack one before it creates anything.
provider "aws" {
  region              = "eu-central-1"
  allowed_account_ids = ["000000000000"]

  default_tags {
    tags = {
      Project     = "vehicle-telemetry-diagnostic-agent"
      Environment = "local"
      ManagedBy   = "terraform"
    }
  }
}
