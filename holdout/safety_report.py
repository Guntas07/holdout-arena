"""Deterministic study artifacts. All rates remain raw fractions in JSON."""
import csv
import io
import json

from .audit import paired, summarize


def percent(value):
    return "n/a" if value is None else f"{100*value:.3f}%"


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def serial(value):
    return json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n"


def report(rows, boards, config, usage):
    summary = summarize(rows)
    contrast = paired(rows)
    stats = {"protocol": config, "contrast": contrast, "rows": summary, "usage": usage}
    lines = [
        "# Holdout Research · Courier safety audit",
        "",
        f"Worlds {len(boards)} · First seed {config['seed']} · "
        f"Contract setting {'misspecified' if config['stress'] else 'in class'} · "
        f"Backend {config['backend']}",
        "",
        "Each rate in the first four outcome columns averages per-board rates over "
        "solvable transfers. Valid routes rejected is pooled over trajectories. "
        "The last column removes the movement cost.",
        "",
        "| Method | Label cap | Forced | Mixed | All optima safe | Refusal | Valid routes rejected | Forced at zero cost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(summary, key=lambda r: (r["budget"], r["method"])):
        rates = [percent(row[k+"_rate"]) for k in
                 ("forced", "mixed", "safe", "refuse", "rejected_valid", "zero_forced")]
        lines.append(f"| {row['method']} | {row['budget']} | " + " | ".join(rates) + " |")
    if contrast:
        lines.extend(["", "## One-label comparison", "",
                      "Pressure minus split in percentage points, lower favours pressure.",
                      f"Mean {contrast['mean']*100:+.4f}, paired bootstrap 95% interval "
                      f"[{contrast['low']*100:+.4f}, {contrast['high']*100:+.4f}]. "
                      f"Boards won / tied / lost {contrast['wins']} / {contrast['ties']} / "
                      f"{contrast['losses']}."])
    base = [r for r in rows if r["method"] == "base"]
    lines += ["", f"Source cases {len(base)} · ambiguous {sum(r['candidates'] > 1 for r in base)} "
              f"· unsupported {sum(r['unsupported'] for r in base)}.",
              "", f"Model attempts {usage['calls']} · reported tokens {usage['input_tokens']} in, "
              f"{usage['output_tokens']} out · missing usage on {usage['missing_usage']} attempts.",
              "", "See summary.json for counts, cases.csv for paired rows and boards.jsonl for "
              "layouts, query choices, surviving graders and concrete failures."]
    return {
        "cases.csv": csv_text(rows),
        "boards.jsonl": "".join(json.dumps(b, sort_keys=True) + "\n" for b in boards),
        "summary.json": serial(stats),
        "summary.md": "\n".join(lines) + "\n",
    }
