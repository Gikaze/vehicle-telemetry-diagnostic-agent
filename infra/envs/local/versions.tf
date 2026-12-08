terraform {
  # The version of TERRAFORM_VERSION in .github/workflows/ci.yml and of docs/SETUP.md (NFR-07).
  required_version = "= 1.16.5"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "= 6.74.0"
    }
  }
}
