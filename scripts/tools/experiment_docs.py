"""Write canonical experiment batch reports and their global index rows."""

import fcntl
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT = Path(__file__).resolve().parents[2]
DOCS = PROJECT / "docs"
END_ROWS = "<!-- BATCH ROWS END -->"


def batch_docs(experiment, batch):
    return DOCS / "exp" / experiment / batch


def write_text(path, content):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(content)
    pending = Path(stream.name)
    pending.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
    pending.replace(path)


def replace_section(path, marker, content):
    start, end = f"<!-- {marker} START -->", f"<!-- {marker} END -->"
    before, head, rest = path.read_text(encoding="utf-8").partition(start)
    _, tail, after = rest.partition(end)
    if not head or not tail:
        raise ValueError(f"Missing section {marker}: {path}")
    write_text(path, f"{before}{start}\n{content.rstrip()}\n{end}{after}")


def index_rows(records, results=False):
    rows = {}
    for experiment, batch, method, work, state, detail, artifact in records:
        key = f"| `{experiment}/{batch}` |"
        doc = f"exp/{experiment}/{batch}"
        if results:
            report = f"[\u7ed3\u679c]({doc}/results.md)"
            if artifact:
                report += f" \u00b7 `{artifact}`"
            columns = (work, state, detail, report)
        else:
            columns = (method, work, state, detail, f"[\u8bbe\u8ba1]({doc}/exp.md)")
        rows[key] = key + " " + " | ".join(columns) + " |"
    return rows


def update_indexes(records):
    lock_path = PROJECT / "outputs/lead-method-search/.doc-index.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in ("EXP.md", "RESULTS.md"):
            path = DOCS / name
            before, marker, after = path.read_text(encoding="utf-8").partition(END_ROWS)
            if not marker:
                raise ValueError(f"Missing batch table: {path}")
            rows = index_rows(records, results=name == "RESULTS.md")
            lines = []
            for line in before.splitlines():
                _, sep, rest = line.partition("` |")
                key = line[:-len(rest)] if sep and rest else line
                lines.append(rows.pop(key, line))
            lines.extend(rows.values())
            write_text(path, "\n".join(lines) + "\n" + marker + after)
