"""Checks on the repository foundations: pinned versions and secret hygiene."""

import re
import shlex
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = (ROOT / ".github/workflows/ci.yml", ROOT / ".github/workflows/simulator-24h.yml")

# Values allowed in .env.example: placeholders and local development endpoints only.
ALLOWED_ENV_VALUE = re.compile(
    r"^(<[a-z0-9-]+>|http://localhost:\d+|[a-z0-9-]+)$",
)


def _is_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--quiet", path],
        cwd=ROOT,
        check=False,
    )
    return result.returncode == 0


def test_python_version_matches_requires_python() -> None:
    """NFR-07: the interpreter pinned for uv matches the project constraint."""
    pinned = (ROOT / ".python-version").read_text().strip()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert pinned == "3.12"
    assert project["requires-python"] == ">=3.12,<3.13"


def test_dependencies_are_locked() -> None:
    """NFR-07: every dependency is resolved to an exact version in uv.lock."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {package["name"] for package in lock["package"]}
    assert {"ruff", "pytest", "pytest-cov"} <= locked


def test_localstack_image_is_pinned() -> None:
    """NFR-07: make up starts LocalStack from an explicitly tagged image, never `latest`."""
    makefile = (ROOT / "Makefile").read_text()
    match = re.search(r"^LOCALSTACK_IMAGE := (\S+)$", makefile, re.MULTILINE)
    assert match, "LOCALSTACK_IMAGE is not defined in the Makefile"
    repository, _, tag = match.group(1).rpartition(":")
    assert repository == "localstack/localstack-pro"
    assert tag and tag != "latest"
    assert "--image $(LOCALSTACK_IMAGE)" in makefile


def test_simulator_image_bases_are_pinned() -> None:
    """NFR-07: every base image of the simulator image has an explicit tag and a digest."""
    dockerfile = (ROOT / "simulator.Dockerfile").read_text()
    references = re.findall(r"^FROM\s+(\S+)", dockerfile, re.MULTILINE)
    repositories = set()
    for reference in references:
        match = re.fullmatch(r"([a-z0-9./-]+):([A-Za-z0-9._-]+)@sha256:[0-9a-f]{64}", reference)
        assert match, f"{reference} is not pinned as repository:tag@sha256:digest"
        assert match[2] != "latest", reference
        repositories.add(match[1])
    assert len(references) == 3
    assert repositories == {"ghcr.io/astral-sh/uv", "debian", "gcr.io/distroless/cc-debian13"}


def test_trivy_image_is_pinned() -> None:
    """NFR-07: the Trivy image of the Simulator image job has an explicit tag and a digest."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    reference = workflow["jobs"]["image"]["env"]["TRIVY_IMAGE"]
    match = re.fullmatch(r"([a-z0-9./-]+):([A-Za-z0-9._-]+)@sha256:[0-9a-f]{64}", reference)
    assert match, f"{reference} is not pinned as repository:tag@sha256:digest"
    assert match[2] != "latest", reference
    assert match[1] == "ghcr.io/aquasecurity/trivy"


def test_uv_version_agrees_everywhere() -> None:
    """NFR-07: one uv version in both workflows, the install command of docs/SETUP.md and the uv
    image of simulator.Dockerfile; every setup-uv step takes it from env.UV_VERSION."""
    versions = {}
    for path in WORKFLOWS:
        workflow = yaml.safe_load(path.read_text())
        versions[path.name] = workflow["env"]["UV_VERSION"]
        for job in workflow["jobs"].values():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("astral-sh/setup-uv@"):
                    version = step.get("with", {}).get("version")
                    assert version == "${{ env.UV_VERSION }}", f"{path.name}: setup-uv {version!r}"
    setup = re.findall(r"astral\.sh/uv/([^/\s]+)/install\.sh", (ROOT / "docs/SETUP.md").read_text())
    dockerfile = (ROOT / "simulator.Dockerfile").read_text()
    image = re.findall(r"^FROM ghcr\.io/astral-sh/uv:([^@\s]+)@", dockerfile, re.MULTILINE)
    assert len(setup) == 1, f"docs/SETUP.md: {setup}"
    assert len(image) == 1, f"simulator.Dockerfile: {image}"
    versions["docs/SETUP.md"] = setup[0]
    versions["simulator.Dockerfile"] = image[0]
    assert len(set(versions.values())) == 1, f"uv versions differ: {versions}"
    assert re.fullmatch(r"\d+\.\d+\.\d+", versions["ci.yml"]), versions


@pytest.mark.parametrize("member", ["simulator", "pipeline"])
def test_uv_build_bound_follows_the_uv_version(member: str) -> None:
    """NFR-07: each workspace package's build backend requirement starts at the pinned uv and stops
    before its next minor release, so the uv that builds the package satisfies it with the backend
    bundled in its executable (uv docs, "Bundled build backend"). The expected bound comes from
    UV_VERSION."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    uv_version = workflow["env"]["UV_VERSION"]
    major, minor, _ = (int(part) for part in uv_version.split("."))
    build = tomllib.loads((ROOT / member / "pyproject.toml").read_text())["build-system"]
    assert build["build-backend"] == "uv_build"
    expected = f"uv_build>={uv_version},<{major}.{minor + 1}"
    assert build["requires"] == [expected], (
        f"{member}: build-system requires {build['requires']}, expected {expected}"
    )


def test_pipeline_is_a_workspace_member_without_runtime_dependencies() -> None:
    """D2: the pipeline package is a workspace member and declares no runtime dependency (the
    Lambda function runs with its runtime's boto3); the tests' boto3 is declared in the root dev
    group, so no test relies on the simulator's dependency by accident."""
    root = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "pipeline" in root["tool"]["uv"]["workspace"]["members"]
    assert root["tool"]["uv"]["sources"].get("vtda-pipeline") == {"workspace": True}
    pipeline = tomllib.loads((ROOT / "pipeline/pyproject.toml").read_text())
    assert pipeline["project"]["name"] == "vtda-pipeline"
    assert pipeline["project"]["dependencies"] == []
    assert pipeline["tool"]["uv"]["build-backend"]["module-name"] == "pipeline"
    dev = [
        re.split(r"[<>=!~ ;\[]", spec, maxsplit=1)[0] for spec in root["dependency-groups"]["dev"]
    ]
    assert "boto3" in dev, f"boto3 is not in the root dev group: {dev}"
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {package["name"]: package for package in lock["package"]}
    assert "vtda-pipeline" in locked, "uv.lock has no vtda-pipeline: run uv lock"
    assert locked["vtda-pipeline"].get("dependencies", []) == []


def test_terraform_version_agrees_everywhere() -> None:
    """NFR-07: infra/envs/local requires exactly the Terraform of the CI Lint job and of the install
    command in docs/SETUP.md, and the setup-terraform step takes it from env.TERRAFORM_VERSION."""
    versions_tf = ROOT / "infra/envs/local/versions.tf"
    assert versions_tf.exists(), "infra/envs/local/versions.tf is missing"
    required = re.findall(
        r'^\s*required_version\s*=\s*"=\s*(\d+\.\d+\.\d+)"\s*$',
        versions_tf.read_text(),
        re.MULTILINE,
    )
    setup = re.findall(r"\bterraform=(\d+\.\d+\.\d+)-\d+\b", (ROOT / "docs/SETUP.md").read_text())
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    ci = workflow["env"]["TERRAFORM_VERSION"]
    assert len(required) == 1, f"infra/envs/local/versions.tf: exact required_version {required}"
    assert len(setup) == 1, f"docs/SETUP.md: {setup}"
    versions = {"versions.tf": required[0], "docs/SETUP.md": setup[0], "ci.yml": ci}
    assert len(set(versions.values())) == 1, f"Terraform versions differ: {versions}"
    setup_steps = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("hashicorp/setup-terraform@")
    ]
    assert setup_steps, "ci.yml: no hashicorp/setup-terraform step"
    for step in setup_steps:
        version = step.get("with", {}).get("terraform_version")
        assert version == "${{ env.TERRAFORM_VERSION }}", f"setup-terraform {version!r}"


def test_aws_provider_lock_matches_the_exact_pin() -> None:
    """NFR-07: infra/envs/local pins hashicorp/aws to one exact version, its committed lock file
    records that version, and every module states only the major ranges it is written for."""
    versions_tf = ROOT / "infra/envs/local/versions.tf"
    assert versions_tf.exists(), "infra/envs/local/versions.tf is missing"
    pins = re.findall(
        r'source\s*=\s*"hashicorp/aws"\s*\n\s*version\s*=\s*"=\s*(\d+\.\d+\.\d+)"',
        versions_tf.read_text(),
    )
    assert len(pins) == 1, f"infra/envs/local/versions.tf: exact hashicorp/aws pins {pins}"
    lock = ROOT / "infra/envs/local/.terraform.lock.hcl"
    assert lock.exists(), "no lock file: run terraform -chdir=infra/envs/local init"
    locked = re.findall(
        r'^provider "registry\.terraform\.io/hashicorp/aws" \{\n\s*version\s*=\s*"([^"]+)"',
        lock.read_text(),
        re.MULTILINE,
    )
    assert locked == pins, f"lock file records {locked}, versions.tf pins {pins}"
    assert pins[0].split(".")[0] == "6", pins[0]
    # Each module's provider ranges, written here: a new module must be added to this table.
    expected = {
        "kinesis": {"hashicorp/aws": ">= 6.0, < 7.0"},
        "dynamodb": {"hashicorp/aws": ">= 6.0, < 7.0"},
        "lambda": {"hashicorp/aws": ">= 6.0, < 7.0", "hashicorp/archive": ">= 2.8, < 3.0"},
        "sqs": {"hashicorp/aws": ">= 6.0, < 7.0"},
    }
    modules = {path.name for path in (ROOT / "infra/modules").iterdir() if path.is_dir()}
    assert modules == set(expected), f"infra/modules: {sorted(modules)}"
    for name, providers in expected.items():
        versions = ROOT / "infra/modules" / name / "versions.tf"
        assert versions.exists(), f"{versions.relative_to(ROOT)} is missing"
        ranges = dict(
            re.findall(
                r'source\s*=\s*"(hashicorp/\w+)"\s*\n\s*version\s*=\s*"([^"]+)"',
                versions.read_text(),
            )
        )
        assert ranges == providers, f"infra/modules/{name}/versions.tf: {ranges}"


def test_archive_provider_lock_matches_the_exact_pin() -> None:
    """NFR-07: infra/envs/local pins hashicorp/archive, which builds the Lambda zip, to one exact
    version, and its committed lock file records that version."""
    versions_tf = (ROOT / "infra/envs/local/versions.tf").read_text()
    pins = re.findall(
        r'source\s*=\s*"hashicorp/archive"\s*\n\s*version\s*=\s*"=\s*(\d+\.\d+\.\d+)"', versions_tf
    )
    assert len(pins) == 1, f"infra/envs/local/versions.tf: exact hashicorp/archive pins {pins}"
    locked = re.findall(
        r'^provider "registry\.terraform\.io/hashicorp/archive" \{\n\s*version\s*=\s*"([^"]+)"',
        (ROOT / "infra/envs/local/.terraform.lock.hcl").read_text(),
        re.MULTILINE,
    )
    assert locked == pins, f"lock file records {locked}, versions.tf pins {pins}"


def test_tflint_aws_plugin_is_pinned() -> None:
    """NFR-07: .tflint.hcl enables the AWS ruleset of terraform-linters at one exact release, with
    the signature verification of tflint left at its default (no `signature` attribute: auto)."""
    config = (ROOT / ".tflint.hcl").read_text()
    blocks = re.findall(r'^plugin "aws" \{\n(.*?)^\}', config, re.MULTILINE | re.DOTALL)
    assert len(blocks) == 1, f'.tflint.hcl: {len(blocks)} plugin "aws" blocks'
    attributes = dict(re.findall(r'^\s*(\w+)\s*=\s*"?([^"\n]*?)"?\s*$', blocks[0], re.MULTILINE))
    assert attributes.get("enabled") == "true", attributes
    assert attributes.get("source") == "github.com/terraform-linters/tflint-ruleset-aws", attributes
    assert re.fullmatch(r"\d+\.\d+\.\d+", attributes.get("version", "")), attributes
    assert "signature" not in attributes, attributes


def test_tflint_hook_installs_plugins_in_the_ignored_repository_directory() -> None:
    """The tflint hook installs its plugins into the git-ignored .tflint.d/ of the repository
    (mounted at /src) before linting, and also runs when .tflint.hcl changes; the Lint job caches
    that directory, keyed on .tflint.hcl, and gives the hook GITHUB_TOKEN for tflint --init."""
    pre_commit = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    hooks = [
        hook for repo in pre_commit["repos"] for hook in repo["hooks"] if hook["id"] == "tflint"
    ]
    assert len(hooks) == 1, f"{len(hooks)} tflint hooks"
    entry = shlex.split(hooks[0]["entry"])
    assert "TFLINT_PLUGIN_DIR=/src/.tflint.d/plugins" in entry, entry
    assert entry[entry.index("TFLINT_PLUGIN_DIR=/src/.tflint.d/plugins") - 1] == "-e", entry
    # The attestation check keeps its sigstore trust cache under $HOME, which must be writable.
    assert "HOME=/src/.tflint.d/home" in entry, entry
    assert entry[entry.index("HOME=/src/.tflint.d/home") - 1] == "-e", entry
    # Passed on from the caller's environment when set (CI), for tflint --init.
    assert "GITHUB_TOKEN" in entry, entry
    assert entry[entry.index("GITHUB_TOKEN") - 1] == "-e", entry
    script = entry[-1]
    assert "tflint --init" in script, script
    assert script.index("tflint --init") < script.rindex("tflint --recursive"), script
    assert re.search(hooks[0]["files"], ".tflint.hcl"), hooks[0]["files"]
    assert _is_ignored(
        ".tflint.d/plugins/github.com/terraform-linters/tflint-ruleset-aws/0.50.0/tflint-ruleset-aws"
    )

    steps = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]["lint"]["steps"]
    caches = [
        step
        for step in steps
        if step.get("uses", "").startswith("actions/cache@")
        and step.get("with", {}).get("path") == ".tflint.d"
    ]
    assert len(caches) == 1, f"{len(caches)} caches of .tflint.d in the Lint job"
    assert "hashFiles('.tflint.hcl')" in caches[0]["with"]["key"], caches[0]["with"]["key"]
    hook_runs = [step for step in steps if "pre-commit run" in step.get("run", "")]
    assert len(hook_runs) == 1, f"{len(hook_runs)} pre-commit steps in the Lint job"
    token = hook_runs[0].get("env", {}).get("GITHUB_TOKEN")
    assert token == "${{ secrets.GITHUB_TOKEN }}", token


def test_checkov_hook_is_pinned() -> None:
    """NFR-07: Checkov runs as a pre-commit hook pinned to one release. NFR-04: it scans the
    Terraform framework only, leaves out .terraform and .tflint.d, and fails on any failed check
    (no soft fail); the hook's own entry already holds `-d .`, so the arguments add no directory."""
    pre_commit = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    repos = [
        repo
        for repo in pre_commit["repos"]
        if repo["repo"] == "https://github.com/bridgecrewio/checkov"
    ]
    assert len(repos) == 1, f"{len(repos)} checkov repos"
    assert re.fullmatch(r"\d+\.\d+\.\d+", repos[0]["rev"]), repos[0]["rev"]
    hooks = repos[0]["hooks"]
    assert [hook["id"] for hook in hooks] == ["checkov"], hooks
    args = hooks[0].get("args", [])
    pairs = list(zip(args, args[1:], strict=False))
    assert ("--framework", "terraform") in pairs, args
    assert ("--skip-path", ".terraform") in pairs, args
    assert ("--skip-path", ".tflint.d") in pairs, args
    forbidden = {"--soft-fail", "--soft-fail-on", "-d", "--directory"}
    assert not forbidden & {arg.split("=")[0] for arg in args}, args


def test_actions_are_pinned_to_one_commit_everywhere() -> None:
    """NFR-07: every action in both workflows is pinned to a full commit SHA, the same one wherever
    it is used."""
    shas: dict[str, set[str]] = {}
    used_in: dict[str, set[str]] = {}
    for path in WORKFLOWS:
        for reference in re.findall(r"^\s*-?\s*uses:\s*(\S+)", path.read_text(), re.MULTILINE):
            action, _, ref = reference.partition("@")
            assert re.fullmatch(r"[0-9a-f]{40}", ref), (
                f"{path.name}: {reference} is not a commit SHA"
            )
            shas.setdefault(action, set()).add(ref)
            used_in.setdefault(action, set()).add(path.name)
    for action, refs in shas.items():
        assert len(refs) == 1, f"{action} is pinned to several commits: {sorted(refs)}"
    for action in ("actions/checkout", "astral-sh/setup-uv"):
        assert used_in.get(action) == {path.name for path in WORKFLOWS}, action


# The condition of the Integration tests job: pull requests from forks receive no secrets (D14).
SAME_REPOSITORY_ONLY = (
    "github.event_name != 'pull_request' || "
    "github.event.pull_request.head.repo.full_name == github.repository"
)


def test_lstk_version_agrees_everywhere() -> None:
    """NFR-07: one lstk version in ci.yml (LSTK_VERSION), the install commands of docs/SETUP.md and
    the NFR-07 note; the Integration tests job installs that release from LSTK_VERSION and checks it
    against the release checksums, failing when the archive is not listed."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    ci = workflow["env"]["LSTK_VERSION"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", ci), ci
    setup_text = (ROOT / "docs/SETUP.md").read_text()
    setup = set(
        re.findall(r"gh release download v(\d+\.\d+\.\d+) --repo localstack/lstk", setup_text)
    )
    setup |= set(re.findall(r"\blstk_(\d+\.\d+\.\d+)_linux_amd64\b", setup_text))
    assert len(setup) == 1, f"docs/SETUP.md: lstk versions {sorted(setup)}"
    note = re.findall(r"`lstk` CLI \((\d+\.\d+\.\d+)", (ROOT / "docs/requirements.md").read_text())
    assert len(note) == 1, f"docs/requirements.md: lstk versions {note}"
    versions = {"ci.yml": ci, "docs/SETUP.md": setup.pop(), "docs/requirements.md": note[0]}
    assert len(set(versions.values())) == 1, f"lstk versions differ: {versions}"

    installs = [
        step["run"]
        for step in workflow["jobs"]["integration"]["steps"]
        if "gh release download" in step.get("run", "")
    ]
    assert len(installs) == 1, f"{len(installs)} lstk install steps in the Integration tests job"
    script = installs[0]
    assert '"v${LSTK_VERSION}"' in script, script
    assert "lstk_${LSTK_VERSION}_linux_amd64" in script, script
    assert "sha256sum --check --strict" in script, script
    assert "--ignore-missing" not in script, script


def test_localstack_token_reaches_the_make_up_step_only() -> None:
    """D14: the LocalStack CI auth token, a repository secret, is set in the env of one step only,
    the `make up` step of the Integration tests job; that job is skipped for pull requests from
    forks and is never allowed to fail silently."""
    reference = "secrets.LOCALSTACK_AUTH_TOKEN"
    counts = {path.name: path.read_text().count(reference) for path in WORKFLOWS}
    assert sum(counts.values()) == 1, counts

    carriers = []
    for path in WORKFLOWS:
        workflow = yaml.safe_load(path.read_text())
        assert "LOCALSTACK_AUTH_TOKEN" not in workflow.get("env", {}), path.name
        for job_id, job in workflow["jobs"].items():
            assert "LOCALSTACK_AUTH_TOKEN" not in job.get("env", {}), f"{path.name}: {job_id}"
            for step in job.get("steps", []):
                assert "LOCALSTACK_AUTH_TOKEN" not in step.get("run", ""), f"{path.name}: {step}"
                if "LOCALSTACK_AUTH_TOKEN" in step.get("env", {}):
                    carriers.append((path.name, job_id, step))
    assert len(carriers) == 1, carriers
    workflow_name, job_id, step = carriers[0]
    assert (workflow_name, job_id) == ("ci.yml", "integration"), carriers[0]
    assert step["run"] == "make up", step
    assert step["env"]["LOCALSTACK_AUTH_TOKEN"] == "${{ secrets.LOCALSTACK_AUTH_TOKEN }}", step

    job = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]["integration"]
    assert job.get("if") == SAME_REPOSITORY_ONLY, job.get("if")
    assert "continue-on-error" not in job, job
    runs = [step.get("run") for step in job["steps"]]
    assert "make test-int" in runs, runs
    assert runs.index("make up") < runs.index("make test-int"), runs


def test_simulator_image_data_directory_is_root_owned_and_runs_as_nonroot() -> None:
    """The final stage creates /data as root (WORKDIR creates it as the current user, and the
    distroless nonroot base is already 65532), then runs as 65532:65532. Rules as written; the
    image itself is checked with os.stat in the image re-proof."""
    dockerfile = (ROOT / "simulator.Dockerfile").read_text()
    final_stage = re.split(r"^FROM\s", dockerfile, flags=re.MULTILINE)[-1]
    instructions = re.findall(r"^([A-Z]+)\s+(.*?)\s*$", final_stage, re.MULTILINE)
    workdir = instructions.index(("WORKDIR", "/data"))
    assert instructions[workdir - 1] == ("USER", "0:0"), "WORKDIR /data is not created as root"
    users = [argument for keyword, argument in instructions if keyword == "USER"]
    assert users[-1] == "65532:65532", "the image does not end as 65532:65532"


def test_dockerignore_is_an_allowlist_of_the_image_inputs() -> None:
    """Only the files the simulator image is built from reach the Docker build context (the real
    context is listed by Docker in the image re-proof; this checks the rules as written)."""
    rules = [
        line.strip()
        for line in (ROOT / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert rules[0] == "*", "the first rule must exclude everything"
    exceptions = [index for index, rule in enumerate(rules) if rule.startswith("!")]
    assert len(exceptions) == len({rules[index] for index in exceptions}), "duplicate exception"
    assert {rules[index][1:] for index in exceptions} == {
        "pyproject.toml",
        "uv.lock",
        "simulator/pyproject.toml",
        "pipeline/pyproject.toml",
        "simulator/src/",
        "simulator/catalogue.yaml",
        "simulator/config/",
        "simulator/scenarios/",
        "simulator/schema/",
    }
    # The last matching rule wins: a re-exclusion before an exception would be overridden by it.
    for pattern in ("**/__pycache__", "**/*.pyc"):
        assert pattern in rules, f"{pattern} is not excluded"
        assert rules.index(pattern) > max(exceptions), f"{pattern} comes before an exception"


def test_every_build_context_copy_is_allowed_and_an_image_input() -> None:
    """Each COPY of the simulator image from the build context (not --from another stage) names
    paths that a .dockerignore exception lets in and that IMAGE_INPUTS lists, so a data directory
    added to the image without its allowlist entry, or without being an input `make image` checks
    for uncommitted changes, is caught here rather than by a failing build."""
    allowed = {
        line.strip()[1:].rstrip("/")
        for line in (ROOT / ".dockerignore").read_text().splitlines()
        if line.strip().startswith("!")
    }
    makefile = (ROOT / "Makefile").read_text()
    match = re.search(r"^IMAGE_INPUTS := ((?:.*\\\n)*.*)$", makefile, re.MULTILINE)
    assert match, "IMAGE_INPUTS is not defined in the Makefile"
    inputs = set(match[1].replace("\\\n", " ").split())
    dockerfile = (ROOT / "simulator.Dockerfile").read_text()
    copies = re.findall(r"^COPY\s+(?!--from)(.+)$", dockerfile, re.MULTILINE)
    sources = {
        source.rstrip("/")
        for copy in copies
        for source in copy.split()[:-1]
        if not source.startswith("--")
    }
    assert "simulator/scenarios" in sources  # precondition: the scenario files are copied
    for source in sorted(sources):
        assert source in allowed, f"COPY {source}: no .dockerignore exception lets it in"
        assert source in inputs, f"COPY {source}: not in IMAGE_INPUTS"


def test_image_build_sees_every_workspace_member_but_only_the_simulator_code() -> None:
    """uv needs every workspace member's pyproject.toml to discover the workspace, and --locked
    validates the lock for all members (uv docs, Docker guide, "Intermediate layers in
    workspaces"). So each member's pyproject.toml is copied before the first `uv sync`, let in by
    .dockerignore and listed in IMAGE_INPUTS; nothing else of a member other than the simulator
    enters the build. The members come from the root pyproject.toml, not from the Dockerfile."""
    root = tomllib.loads((ROOT / "pyproject.toml").read_text())
    members = root["tool"]["uv"]["workspace"]["members"]
    # Precondition: no member passes by vacuity.
    assert members == ["simulator", "pipeline"], members
    allowed = {
        line.strip()[1:].rstrip("/")
        for line in (ROOT / ".dockerignore").read_text().splitlines()
        if line.strip().startswith("!")
    }
    makefile = (ROOT / "Makefile").read_text()
    match = re.search(r"^IMAGE_INPUTS := ((?:.*\\\n)*.*)$", makefile, re.MULTILINE)
    assert match, "IMAGE_INPUTS is not defined in the Makefile"
    inputs = set(match[1].replace("\\\n", " ").split())
    lines = (ROOT / "simulator.Dockerfile").read_text().splitlines()
    first_copy: dict[str, int] = {}
    for number, line in enumerate(lines):
        if re.match(r"COPY\s+(?!--from)", line):
            for source in line.split()[1:-1]:
                if not source.startswith("--"):
                    first_copy.setdefault(source.rstrip("/"), number)
    first_sync = next(
        number
        for number, line in enumerate(lines)
        if "uv sync" in line and not line.lstrip().startswith("#")
    )
    for member in members:
        pyproject = f"{member}/pyproject.toml"
        assert pyproject in first_copy, f"{pyproject} is not copied from the build context"
        assert first_copy[pyproject] < first_sync, f"{pyproject} is copied after the first uv sync"
        assert pyproject in allowed, f"{pyproject}: no .dockerignore exception lets it in"
        assert pyproject in inputs, f"{pyproject}: not in IMAGE_INPUTS"
    for member in members:
        if member == "simulator":
            continue
        code = [
            source
            for source in first_copy
            if (source == member or source.startswith(f"{member}/"))
            and source != f"{member}/pyproject.toml"
        ]
        assert not code, f"COPY of {member} beyond its pyproject.toml: {code}"


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        "infra/envs/local/terraform.tfstate",
        "infra/envs/local/terraform.tfstate.backup",
        "infra/envs/local/.terraform/providers",
        "infra/envs/local/localstack_providers_override.tf",
        "infra/envs/local/build/vtda-ingest.zip",
        "infra/envs/aws-demo/demo.tfvars",
        "certs/vehicle-001.pem",
        "certs/vehicle-001.key",
        "certs/vehicle-001.crt",
        ".claude/settings.local.json",
    ],
)
def test_sensitive_files_are_ignored(path: str) -> None:
    """NFR-03: secrets, keys, certificates and local state never reach git."""
    assert _is_ignored(path)


@pytest.mark.parametrize(
    "path", [".env.example", ".claude/settings.json", "infra/envs/local/.terraform.lock.hcl"]
)
def test_shared_configuration_is_tracked(path: str) -> None:
    """NFR-03: the committed templates are not swallowed by the ignore rules."""
    assert not _is_ignored(path)


def test_env_example_holds_placeholders_only() -> None:
    """NFR-03: .env.example contains no real credential values."""
    for line in (ROOT / ".env.example").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        assert ALLOWED_ENV_VALUE.match(value), f"{key} has a non-placeholder value"
