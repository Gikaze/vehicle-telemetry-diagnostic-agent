terraform {
  # The version of TERRAFORM_VERSION in .github/workflows/ci.yml and of docs/SETUP.md (NFR-07).
  required_version = "= 1.16.5"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "= 6.74.0"
    }
    # Builds the Lambda zip (infra/modules/lambda).
    archive = {
      source  = "hashicorp/archive"
      version = "= 2.8.1"
    }
  }
}
