"""Compare the chapter 7 fixtures with the isolated replay's JSON output."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from hashlib import sha256
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

CHAPTER = Path("vol-02/ch07_end_to_end_traces.md")
REPLAY = Path("vol-02/examples/replay_traces.py")

SECTION = re.compile(r"(?m)^##[ \t]+7\.(\d+)\b[^\n]*\n")
FENCE = re.compile(
    r"(?ms)^(?P<fence>~{3,}|\x60{3,})(?P<lang>text|json)[ \t]*\n"
    r"(?P<content>.*?)^(?P=fence)[ \t]*$"
)
TABLE = re.compile(r"(?m)(?:^\|[^\n]*\|[ \t]*$\n?)+")
DISPLAY = re.compile(r"(?ms)^\$\$[ \t]*\n(.*?)^\$\$[ \t]*$")


def _one(items, label):
    items = list(items)
    if len(items) != 1:
        raise ValueError(f"{label}: expected one fixture, found {len(items)}")
    return items[0]


def _blocks(section, lang):
    return (
        match["content"] for match in FENCE.finditer(section) if match["lang"] == lang
    )


def _value(section, label, key, separator="="):
    pattern = re.compile(rf"(?m)^{re.escape(key)}[ \t]*{separator}[ \t]*(.+)$")
    return _one(
        (match[1].strip() for block in _blocks(section, "text") for match in pattern.finditer(block)),
        f"{label} {key}",
    )


def _table_rows(section, label, first_column, width):
    tables = [
        [[cell.strip() for cell in line.strip().strip("|").split("|")]
         for line in match[0].splitlines()]
        for match in TABLE.finditer(section)
    ]
    table = _one(
        (rows for rows in tables if rows[0][0].startswith(first_column)), label
    )
    if len(table) < 3 or any(len(row) != width for row in table):
        raise ValueError(f"{label}: expected a {width}-column fixture table")
    return table[2:]


def _compare(errors, label, manuscript, actual, reference="replay"):
    if isinstance(manuscript, dict) and isinstance(actual, dict):
        for key in sorted(manuscript.keys() | actual.keys()):
            field = f"{label}.{key}"
            if key not in manuscript:
                errors.append(f"{field}: absent from manuscript, {reference}={actual[key]!r}")
            elif key not in actual:
                errors.append(f"{field}: manuscript={manuscript[key]!r}, absent from {reference}")
            else:
                _compare(errors, field, manuscript[key], actual[key], reference)
        return
    if isinstance(manuscript, list) and isinstance(actual, list) and len(manuscript) == len(actual):
        for index, (written, observed) in enumerate(zip(manuscript, actual)):
            _compare(errors, f"{label}[{index}]", written, observed, reference)
        return
    both_numbers = type(manuscript) in (int, float) and type(actual) in (int, float)
    same_type = type(manuscript) is type(actual)
    if manuscript != actual or not (both_numbers or same_type):
        errors.append(f"{label}: manuscript={manuscript!r}, {reference}={actual!r}")


def _check_text(sections, result, errors):
    words = {
        int(token_id): word
        for token_id, word in _table_rows(sections["2"], "7.2 vocabulary", "ID", 2)
    }
    [prompt_ids] = json.loads(_value(sections["3"], "7.3", "input_ids"))
    first_logits = _table_rows(sections["3"], "7.3 first logits", "token ID", 3)
    rows = _table_rows(sections["4"], "7.4 choice ledger", "选择步", 7)

    selections, deltas, starts, ends, writes, listed_logits = [], [], [], [], [], []
    for step, row in enumerate(rows, start=1):
        number, cache_start, top_id, score, choice, decode, cache_end = row
        token_id, piece = choice.split(maxsplit=1)
        _compare(errors, f"7.4 steps[{step}].number", int(number), step, "row position")
        _compare(errors, f"7.4 steps[{step}].piece", piece, words[int(token_id)], "7.2 vocabulary")
        selections.append(int(token_id))
        starts.append(int(cache_start))
        ends.append(int(cache_end))
        writes.append({"是": True, "否": False}[decode])
        if writes[-1]:
            deltas.append({"sequence_no": len(deltas), "text": piece})
        listed_logits.append({top_id: float(score)})

    first_scores = {token_id: float(score) for token_id, _, score in first_logits}
    for token_id, piece, _ in first_logits:
        _compare(errors, f"7.3 logits[{token_id}].piece", piece, words[int(token_id)], "7.2 vocabulary")
    first_top_id = max(first_scores, key=lambda token_id: (first_scores[token_id], -int(token_id)))
    _compare(errors, "7.4 first raw top", listed_logits[0],
             {first_top_id: first_scores[first_top_id]}, "7.3 logits")
    listed_logits[0] = first_scores

    _compare(errors, "7.3 input_ids", prompt_ids, result["prompt_ids"])
    for step, (book_row, replay_row) in enumerate(
        zip(listed_logits, result["listed_logits"]), start=1,
    ):
        _compare(errors, f"7.4 listed_logits[{step}]", book_row, replay_row)
    _compare(errors, "7.4 listed_logits count", len(listed_logits), len(result["listed_logits"]))
    _compare(errors, "7.4 selected_ids", selections, result["selected_ids"])
    _compare(errors, "7.4 stream_deltas", deltas, result["stream_deltas"])
    _compare(errors, "7.4 cache_before", starts, result["cache_lengths"])
    actual_ends = result["cache_lengths"][1:] + [result["cache_final_length"]]
    _compare(errors, "7.4 cache_after", ends, actual_ends)
    _compare(errors, "7.4 decode", writes,
             [after != before for before, after in zip(result["cache_lengths"], actual_ends)])

    returned = _one(
        re.finditer(r"(?m)^(?:>[^\n]*\n?)+", sections["4"]), "7.4 returned text"
    )[0]
    book_text = "".join(line[1:].strip() for line in returned.splitlines())
    _compare(errors, "7.4 returned text", book_text, result["text"])

    terminal = _one(
        (block for block in _blocks(sections["4"], "text") if "response.completed(" in block),
        "7.4 response.completed",
    )
    for key, actual in {
        "sequence_no": len(result["stream_deltas"]),
        "output_tokens_selected": len(result["selected_ids"]),
        "output_tokens_returned": len(result["stream_deltas"]),
        "cache_final_length": result["cache_final_length"],
        "finish_reason": result["finish_reason"],
    }.items():
        book_value = _one(
            re.findall(rf"\b{key}[ \t]*=[ \t]*(\w+)", terminal), f"7.4 terminal {key}"
        )
        _compare(errors, f"7.4 terminal {key}", type(actual)(book_value), actual)


def _vector(value):
    coordinates = [float(number) for number in value.strip().removeprefix("(").removesuffix(")").split(",")]
    if len(coordinates) != 2:
        raise ValueError(f"7.8: expected two vector coordinates, found {value!r}")
    return coordinates


def _check_diffusion(sections, result, errors):
    fixture = sections["8"]
    alpha_bar = [float(_value(fixture, "7.8", f"alpha_bar[{i}]")) for i in range(3)]
    book_fixture = {
        "alpha_bar": alpha_bar,
        **{name: _vector(_value(fixture, "7.8", name))
           for name in ("z_2", "epsilon_2", "epsilon_1")},
        "sigma": float(_value(fixture, "7.8", "sigma")),
    }
    _compare(errors, "7.8 DDIM fixture", book_fixture, result["fixture"])

    equations = [match[1].strip() for match in DISPLAY.finditer(fixture)]
    tolerance = result["absolute_tolerance"]
    if not 0 < tolerance <= 1e-6:
        raise ValueError(f"7.8 absolute_tolerance must be in (0, 1e-6], found {tolerance!r}")
    for lhs, name in (
        (r"\widehat z_0^{(2)}", "z0_hat_from_2"),
        ("z_1", "z1"),
        (r"\widehat z_0^{(1)}", "z0_hat_from_1"),
    ):
        expression = _one(
            (eq for eq in equations if eq.split("=", 1)[0].strip() == lhs),
            f"7.8 {name} equation",
        )
        rounded = _one(re.findall(r"\\approx\s*(\([^)\n]+\))", expression), f"7.8 {name} vector")
        book_value = _vector(rounded)
        replay_value = result[name]
        if len(replay_value) != 2 or not all(
            isclose(a, b, rel_tol=0, abs_tol=tolerance)
            for a, b in zip(book_value, replay_value)
        ):
            errors.append(f"7.8 {name}: manuscript={book_value!r}, replay={replay_value!r}")

    schedule = json.loads(_value(sections["6"], "7.6", "schedule"))
    shape_ledger = result["declared_shape_ledger"]
    epsilon_shape = json.loads(_value(sections["7"], "7.7", "epsilon_batch", ":"))
    _compare(errors, "7.6 schedule", schedule, shape_ledger["denoiser_times"] + [0])
    _compare(errors, "7.6 scheduled denoising steps", len(schedule) - 1,
             shape_ledger["batched_denoising_steps"])
    _compare(errors, "7.7 epsilon_batch", epsilon_shape, shape_ledger["epsilon_batch_shape"])
    _compare(errors, "7.7 branches_per_step", epsilon_shape[0], shape_ledger["branches_per_step"])
    for key, actual_key in (("latent_shape", "final_latent_shape"), ("image_shape", "image_shape")):
        _compare(errors, f"7.6 {key}", json.loads(_value(sections["6"], "7.6", key)),
                 shape_ledger[actual_key])


def _digest(*fields):
    encoded = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


def _check_calendar(sections, result, errors):
    runtime, proposal, invoke, execution = (sections[n] for n in ("10", "11", "12", "13"))
    tool_spec = json.loads(_one(_blocks(runtime, "json"), "7.10 ToolSpec"))
    proposal_fields = json.loads(_one(_blocks(proposal, "json"), "7.11 proposal"))
    invocation = json.loads(_one(_blocks(invoke, "json"), "7.12 invocation"))
    receipt = json.loads(_one(_blocks(execution, "json"), "7.13 receipt"))
    tenant = _value(runtime, "7.10", "tenant")
    subject = _value(runtime, "7.10", "subject")
    tool = f"{tool_spec['name']}@{tool_spec['version']}"
    args = invocation["normalized_arguments"]
    expires_at = _value(invoke, "7.12", "expires_at")
    expected_digest = _value(invoke, "7.12", "expected_invocation_digest")
    confirmation = result["confirmation"]
    _compare(errors, "7.10 clock", _value(runtime, "7.10", "clock"), result["reference_clock"])
    _compare(errors, "7.11 local_date", proposal_fields["local_date"], result["resolved_local_date"])
    start = datetime.fromisoformat(args["start"])
    actual_args = result["normalized_arguments"]
    actual_start = datetime.fromisoformat(actual_args["start"])
    _compare(errors, "7.11 local_time", proposal_fields["local_time"], actual_start.strftime("%H:%M"))
    for key in ("title", "duration_minutes"):
        _compare(errors, f"7.11 proposal {key}", proposal_fields[key], actual_args[key])
    _compare(errors, "7.12 invocation.subject", invocation["subject"], subject, "7.10 runtime")
    _compare(errors, "7.12 invocation.tool", invocation["tool"], tool, "7.10 ToolSpec")
    _compare(errors, "7.12 invocation.required_capability", invocation["required_capability"],
             f"calendar.write:{actual_args['calendar_id']}")
    _compare(errors, "7.12 invocation.normalized_arguments", args, actual_args)
    _compare(errors, "7.12 invocation.end", (start + timedelta(minutes=args["duration_minutes"])).isoformat(),
             result["end"])
    _compare(errors, "7.12 confirmation_id", _value(invoke, "7.12", "confirmation_id"),
             confirmation["confirmation_id"])
    _compare(errors, "7.12 expires_at", expires_at, confirmation["expires_at"])
    _compare(errors, "7.12 expected_invocation_digest", expected_digest, confirmation["invocation_digest"])
    _compare(errors, "7.12 digest of manuscript invocation",
             _digest(tenant, invocation["subject"], invocation["tool"], args, expires_at),
             confirmation["invocation_digest"])
    _compare(errors, "7.12 decision", _value(invoke, "7.12", "decision"),
             "approve" if confirmation["accepted"] else "reject")

    _compare(errors, "7.13 tool_version", _value(execution, "7.13", "tool_version"), tool, "7.10 ToolSpec")
    _compare(errors, "7.13 idempotency_key", _value(execution, "7.13", "idempotency_key"),
             result["idempotency_key"])
    _compare(errors, "7.13 request_digest",
             _digest(tenant, _value(execution, "7.13", "tool_version"), args), result["request_digest"])
    _compare(errors, "7.13 receipt.start", receipt["start"], result["normalized_arguments"]["start"])
    _compare(errors, "7.13 receipt.event_id", receipt["event_id"],
             result["timeout_reconciliation"]["event_id"])


def _run_replay(book_root):
    with TemporaryDirectory(prefix="parrot-replay-") as run_dir:
        copy = Path(run_dir) / REPLAY.name
        shutil.copyfile(book_root / REPLAY, copy)
        run = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", str(copy)],
            cwd=run_dir,
            capture_output=True,
            encoding="utf-8",
            timeout=15,
        )
    if run.returncode:
        details = (run.stderr.strip() or run.stdout.strip())[-500:]
        raise ValueError(f"exit {run.returncode}: {details}")
    return json.loads(run.stdout)


def validate_replay(book_root: Path) -> list[str]:
    """Return book-relative diagnostics for the chapter 7 fixtures."""
    try:
        markdown = (book_root / CHAPTER).read_text(encoding="utf-8")
        parts = SECTION.split(markdown)
        numbers = parts[1::2]
        if len(numbers) != len(set(numbers)):
            return [f"{CHAPTER}: repeated section number"]
        sections = dict(zip(numbers, parts[2::2]))
    except (OSError, UnicodeError) as error:
        return [f"{CHAPTER}: {error}"]

    try:
        results = _run_replay(book_root)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return [f"{REPLAY}: isolated replay failed: {error}"]

    errors = []
    for key, check in (
        ("text", _check_text), ("diffusion", _check_diffusion), ("calendar", _check_calendar)
    ):
        try:
            check(sections, results[key], errors)
        except (ValueError, IndexError, KeyError, TypeError, AttributeError) as error:
            errors.append(f"{key}: invalid chapter fixture or replay field: {error}")
    return [f"{CHAPTER}: {error}" for error in errors]


def main() -> int:
    errors = validate_replay(Path(__file__).resolve().parents[1])
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("卷二复算通过。文本、二维 DDIM 和模拟日历与第七章相符。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
