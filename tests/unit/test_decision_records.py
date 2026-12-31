"""Checks on the architecture decision records: their form, their README links, and the access
policy review that NFR-04 asks of the relevant ADR."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DECISIONS = ROOT / "docs/decisions"
TEMPLATE = DECISIONS / "000-template.md"
STORAGE_ADR = DECISIONS / "003-telemetry-storage.md"
INGEST_IAM = ROOT / "infra/modules/lambda/iam.tf"

HEADER_FIELD = re.compile(r"^- \*\*([A-Za-z ]+):\*\* (.+)$", re.MULTILINE)
README_LINK = re.compile(r"\[([^\]]+)\]\((docs/decisions/[^)]+)\)")
ACTION = re.compile(r"\b((?:kinesis|logs|kms|dynamodb|sqs):[A-Za-z]+)\b")


def _records() -> list[Path]:
    return sorted(path for path in DECISIONS.glob("[0-9][0-9][0-9]-*.md") if path != TEMPLATE)


def _header(text: str) -> list[tuple[str, str]]:
    """The `- **Field:** value` lines before the first section (Consequences uses the same form)."""
    return HEADER_FIELD.findall(text.split("\n## ", 1)[0])


def _headings(text: str) -> list[str]:
    return re.findall(r"^## (.+?)\s*$", text, re.MULTILINE)


def _first_column(text: str, header: str) -> list[str]:
    """The first-column values of the markdown table whose header row is `header`, backticks
    removed."""
    lines = text.splitlines()
    assert lines.count(header) == 1, f"{lines.count(header)} tables with the header {header!r}"
    values = []
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("|"):
            break
        values.append(line.split("|")[1].strip().strip("`"))
    return values


def test_every_decision_record_follows_the_template() -> None:
    """Each record is numbered like its file, carries the template's header fields in order, a
    valid status and an ISO date, and the template's sections in order."""
    records = _records()
    numbers = {path.name[:3] for path in records}
    assert {"001", "002"} <= numbers, sorted(numbers)  # precondition: the accepted records are read
    template = TEMPLATE.read_text()
    fields = [name for name, _ in _header(template)]
    assert fields == ["Status", "Date", "Milestone", "Related requirements"], fields
    sections = _headings(template)
    for path in records:
        text = path.read_text()
        number = path.name[:3]
        assert re.match(rf"# ADR-{number}: \S", text), (
            f"{path.name}: title is not '# ADR-{number}: …'"
        )
        header = dict(_header(text))
        assert list(header) == fields, f"{path.name}: header fields {list(header)}"
        status = header["Status"]
        superseded = re.fullmatch(r"Superseded by ADR-(\d{3})", status)
        assert status in ("Accepted", "Proposed") or superseded, f"{path.name}: status {status!r}"
        if superseded:
            assert superseded[1] in numbers, f"{path.name}: {status} names no record"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", header["Date"]), (
            f"{path.name}: date {header['Date']!r}"
        )
        assert _headings(text) == sections, f"{path.name}: sections {_headings(text)}"


def test_every_decision_record_is_linked_from_the_readme() -> None:
    """The README decisions table links each record once, under its ADR number, and every link into
    docs/decisions/ names an existing file."""
    links = README_LINK.findall((ROOT / "README.md").read_text())
    for path in _records():
        target = f"docs/decisions/{path.name}"
        texts = [text for text, link in links if link == target]
        assert texts == [f"ADR-{path.name[:3]}"], f"README links to {target}: {texts}"
    for _, link in links:
        assert (ROOT / link).is_file(), f"README links to a missing file: {link}"


def test_decision_record_reviews_the_ingest_policy_as_written() -> None:
    """NFR-04: ADR-003 reviews the access policy of the ingest function; its tables of granted and
    not granted actions equal the Terraform policy and the actions its comment leaves out."""
    assert STORAGE_ADR.is_file(), "docs/decisions/003-telemetry-storage.md is missing"
    terraform = INGEST_IAM.read_text()
    access = re.search(
        r'^data "aws_iam_policy_document" "access" \{\n(.*?)^\}',
        terraform,
        re.MULTILINE | re.DOTALL,
    )
    assert access, f"{INGEST_IAM.relative_to(ROOT)}: no access policy document"
    granted = set(ACTION.findall(access[1]))
    comment = re.search(r"Not granted:(.*?)\n(?!#)", terraform, re.DOTALL)
    assert comment, f"{INGEST_IAM.relative_to(ROOT)}: no 'Not granted:' comment"
    left_out = set(ACTION.findall(comment[1]))
    # Preconditions: the nine actions of the policy and the seven it leaves out, all read.
    assert len(granted) == 9, sorted(granted)
    assert len(left_out) == 7, sorted(left_out)
    both = granted & left_out
    assert not both, f"iam.tf grants actions its comment lists as not granted: {sorted(both)}"

    record = STORAGE_ADR.read_text()
    reviewed = _first_column(record, "| Action | Resource | Why it is needed |")
    not_granted = _first_column(record, "| Action | Basis |")
    assert set(reviewed) == granted, (
        f"granted in ADR-003 {sorted(reviewed)}, in iam.tf {sorted(granted)}"
    )
    assert set(not_granted) == left_out, (
        f"not granted in ADR-003 {sorted(not_granted)}, in the iam.tf comment {sorted(left_out)}"
    )
