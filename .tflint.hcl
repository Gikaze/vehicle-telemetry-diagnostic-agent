config {
  call_module_type = "local"
}

# Bundled ruleset.
plugin "terraform" {
  enabled = true
  preset  = "recommended"
}

# AWS ruleset: installed by the tflint pre-commit hook into .tflint.d/ (git-ignored). signature is
# left at its default, auto: the release's artifact attestations are verified at install.
plugin "aws" {
  enabled = true
  version = "0.50.0"
  source  = "github.com/terraform-linters/tflint-ruleset-aws"
}
