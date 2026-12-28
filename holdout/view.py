"""Render a portable, script-free report with per-round evidence."""
from html import escape


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f6f7fb;color:#172532;font:15px/1.5 system-ui,sans-serif}
main{max-width:1040px;padding:2em 1.3em 5em;margin:auto}
p{margin:.4em 0 .9em} h1{font-family:Georgia,serif;font-size:2.4em;margin:.1em 0}
h2{margin:1.8em 0 .5em;font-size:1.25em}
h3{margin:1.4em 0 .5em;color:#115e59;font-size:1em}
small{color:#46596b} .tag{letter-spacing:.12em;text-transform:uppercase;font-weight:650;color:#115e59}
details,.panel{background:white;border:1px solid #d9dfea;border-radius:10px;padding:1em;margin:.6em 0}
summary{cursor:pointer;font-weight:650}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:left;vertical-align:top;padding:.6em;border-bottom:1px solid #e4e7ec}
th{font-size:.83em;color:#405467} .scroll{overflow:auto}
code{color:#134e4a;background:#ecf8f6;border-radius:4px;padding:.1em .3em;overflow-wrap:anywhere}
.bad{color:#a73129}.ok{color:#13654e}
@media(max-width:540px){body{font-size:14px}main{padding:1em .6em}details{padding:.8em}}
"""


def text(value):
    return escape(str(value))


def rules(names):
    return " ".join(f"<code>{text(x)}</code>" for x in names) or "Accept all"


def cells(audit):
    return "".join(f'<td class="{"bad" if audit[n] else "ok"}">'
                   f'{audit[n]:,} / {audit[d]:,}</td>'
                   for n, d in (("passed_wrong", "wrong"), ("rejected_valid", "valid"),
                                ("passed_near", "near")))


def evidence(step):
    kind = "correct" if step["valid"] else "wrong"
    verdict = "accepted" if step["accepted"] else "rejected"
    return f'<code>{text(step["moves"] or "∅")}</code> · {kind}, {verdict}'


def change(step):
    if "proposal" not in step:
        return "No error"
    if not step["kept"]:
        return "Declined " + rules(step["proposal"])
    before, after = set(step["rules"]), set(step["after"])
    return " ".join([*(f"+{text(r)}" for r in sorted(after - before)),
                     *(f"−{text(r)}" for r in sorted(before - after))])


def table(headings, rows):
    headers = "".join(f"<th>{s}</th>" for s in headings)
    data = "".join(f"<tr>{row}</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{headers}</tr></thead><tbody>{data}</tbody></table></div>'


def render(result):
    cfg, usage, trials = result["config"], result["usage"], result["trials"]
    out = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>Holdout Arena · Replay</title><style>{STYLE}</style><main>",
        f'<div class="tag">{text(cfg["backend"])} &nbsp; / &nbsp; {len(trials)} trials</div>',
        "<h1>Holdout Arena</h1>",
        "<p>Can a grader reject more wrong solutions while still accepting every valid one?</p>",
    ]
    if cfg["backend"] == "offline" or cfg["roles"] == "builder":
        out.append("<p><b>Oracle search</b> gives the duel challenger access to the answer key.</p>")
    if cfg["backend"] != "offline":
        out.append(f'<p>Builder · {text(cfg["builder"] if cfg["roles"] != "challenger" else "Python")} '
                   f'&nbsp; Challenger · {text(cfg["challenger"] if cfg["roles"] != "builder" else "Python")}</p>')
    out.append(f'<small>{usage["calls"]} requests · {usage["failed_or_pending"]} failed or pending · '
               f'{usage["input_tokens"]:,} input and {usage["output_tokens"]:,} output tokens reported'
               f' · {usage["missing_usage"]} missing usage</small>')
    out.append("<h2>Grading errors on three transfer layouts per trial</h2>"
               "<p>Lower is better. Near misses are wrong solutions one edit from a valid one. "
               "Open a trial to follow the repairs. Counts include every possible move string.</p>")
    metrics = ["Wrong accepted", "Valid rejected", "Near misses accepted"]
    for i, trial in enumerate(trials):
        out.append(('<details open>' if i == 0 else '<details>') +
                   f'<summary>{text(trial["task"].title())} · seed {trial["seed"]}</summary>')
        out.append(f'<p>{text(trial["train"])} Reference <code>{text(trial["reference"])}</code></p>')
        results = trial["results"]
        out.append(table(["Method", "Final rules", *metrics],
                         [f'<td>{text(k)}</td><td>{rules(v["rules"])}</td>' + cells(v["audit"])
                          for k, v in results.items()]))
        for k, item in results.items():
            if item["trace"]:
                out.append(f"<h3>{text(k.title())} · training examples and transfer scores</h3>")
                out.append(table(["Round", "Training example", "Rule change", *metrics],
                                 [f'<td>{step["round"]}</td><td>{evidence(step)}</td>'
                                  f'<td>{change(step)}</td>' + cells(step["audit"])
                                  for step in item["trace"]]))
            if item["witness"] is not None:
                dev = item["dev_audit"]
                prefix = "Perfect on training. " if not (dev["passed_wrong"] or dev["rejected_valid"]) else ""
                out.append(f'<p><b>{text(k.title())} · first transfer error</b> {prefix}'
                           f'{evidence(item["witness"])}<br><small>{text(item["witness"]["layout"])}</small></p>')
            if "probe" in item:
                out.append(f'<p>{text(k.title())} probe · {evidence(item["probe"])}</p>')
        out.append("<h3>Transfer layouts</h3><ol>" +
                   "".join(f"<li>{text(goal)}</li>" for goal in trial["transfer"]) +
                   "</ol></details>")
    return "".join(out) + "</main></html>\n"
