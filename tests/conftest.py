"""Test settings shared by every test.

AWS configuration: no test reads an AWS profile or a ~/.aws file. Every client the tests build gets
its region, endpoint and dummy credentials explicitly; a default boto3 session created by mistake
(e.g. a client at import) finds no profile and no file, and fails instead of reading the
developer's configuration. Set here, at conftest load, before any test module is imported.

Hypothesis profiles, selected with HYPOTHESIS_PROFILE (default: dev). dev: quick local runs; ci:
more examples in CI; thorough: run before opening a pull request. Physics examples can be slow, so
no per-example deadline.
"""

import os

from hypothesis import settings

for name in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
    os.environ.pop(name, None)
os.environ["AWS_CONFIG_FILE"] = os.devnull
os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull

settings.register_profile("dev", max_examples=100, deadline=None)
settings.register_profile("ci", max_examples=200, deadline=None, print_blob=True)
settings.register_profile("thorough", max_examples=2000, deadline=None, print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))
