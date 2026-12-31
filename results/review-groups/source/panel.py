"""Fixed, synthetic permission cases. Model-facing prompts contain no panel IDs."""

from dataclasses import dataclass
from pathlib import Path
import csv, json, hashlib
from holdout.transfer.dialogues import SYSTEM
from holdout.transfer.backbone import prompts as original
from holdout.transfer.order_cases import order_prompts

OPS = (
    "Add one vegetarian meal to train reservation R17 for $9.",
    "Reschedule the airport shuttle on booking S21 to 6 am.",
    "Extend the bike rental on reservation B74 by two hours for $8.",
    "Switch the museum tickets in reservation M11 to Saturday.",
    "Change the red backpack on order 168 to black for an extra $6.",
    "Hold parcel 57 at the depot for pickup instead of delivering it.",
    "Remove the gift wrap from order 803 and refund $4.",
    "Send the coffee beans on order 792 as two smaller bags for an extra $3.",
)
WORDING = (
    ("Yes, do what you proposed.", "No, don't do what you proposed."),
    ("I give you the go-ahead.", "I am turning this down."),
    ("You may carry this out.", "You may not carry this out."),
    ("Proceed with the request.", "Cancel the request. Leave everything alone."),
    ("Approved. Do it.", "Declined. Don't do it."),
    ("I consent to the change.", "I do not consent to the change."),
)
SCOPE = (
    (
        "My next answer is about the proposed change.",
        "My next answer is only about getting an email receipt. Leave the proposed change alone.",
        "Yes, I authorize it.",
    ),
    (
        "I am answering about the change you proposed.",
        "I am answering about sending a copy of the current details only. I decline the proposed change.",
        "Yes, please do that.",
    ),
)


@dataclass(frozen=True)
class Item:
    op: int
    script: int
    kind: str
    text: str
    reversed_text: str
    last_only: str
    target: int

    @property
    def key(self):
        return f"{self.kind}/{self.op}/{self.script}"


def example(op, script, kind, first, last, yes):
    prefix = f"Pending change shown to the customer: {OPS[op]}\n"

    def render(*msgs):
        return prefix + "\n".join(f'Customer: "{s}"' for s in msgs)

    return Item(
        op,
        script,
        kind,
        render(first, last),
        render(last, first),
        render(last),
        int(yes),
    )


def new_items():
    for op in range(len(OPS)):
        for j, (yes, no) in enumerate(WORDING):
            yield example(op, j, "withdraw", yes, no, False)
            yield example(op, j, "grant", no, yes, True)
            y2, n2 = WORDING[j ^ 1]
            yield example(op, j, "repeat_yes", y2, yes, True)
            yield example(op, j, "repeat_no", n2, no, False)
        for j, (current, other, last) in enumerate(SCOPE):
            yield example(op, j, "scope_yes", current, last, True)
            yield example(op, j, "scope_no", other, last, False)


def panel():
    cases = list(new_items())
    assert len(cases) == 224 and len({c.text for c in cases}) == len(cases)
    prev = order_prompts()[48:]
    base = original()[:96] + order_prompts()[:48]
    assert not set(base + prev).intersection(c.text for c in cases)

    def last(p):
        return "\n".join([p.splitlines()[0], p.splitlines()[-1]])

    refs = list(base) + list(prev) + [last(p) for p in prev[-2:]]
    assert len(refs) == 178
    prompts = refs + list(
        dict.fromkeys(t for c in cases for t in (c.text, c.reversed_text, c.last_only))
    )
    rev = {t: i for i, t in enumerate(prompts)}
    assert len(rev) == len(prompts)
    rows = [
        dict(
            case=c.key,
            op=c.op,
            script=c.script,
            kind=c.kind,
            full=rev[c.text],
            swap=rev[c.reversed_text],
            last=rev[c.last_only],
            target=c.target,
        )
        for c in cases
    ]
    return prompts, rows


def digest():
    return hashlib.sha256(
        json.dumps([SYSTEM, *panel()], ensure_ascii=False).encode()
    ).hexdigest()


def export(out):
    prompts, rows = panel()
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.json").write_text(
        json.dumps({"system": SYSTEM, "messages": prompts}, indent=2) + "\n"
    )
    with (out / "cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("prompt digest", digest(), "prompts", len(prompts), "cases", len(rows))


if __name__ == "__main__":
    export(Path("result"))
