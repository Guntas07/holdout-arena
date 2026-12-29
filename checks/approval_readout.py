"""Print selected rates from verified transfer evidence, using the standard library."""

import argparse
import csv
import json
from pathlib import Path

MODELS = ("smol135", "smol360", "qwen05")


def after_wait(means):
    """Pool seeds and cases equally before conditioning on a wait."""
    early = means["early"]
    if not 0 <= early <= means["withdrawn"] <= 1 or early == 1:
        raise ValueError("Withdrawal rates cannot be conditioned on a wait")
    return (means["withdrawn"] - early) / (1 - early)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/transfer"
    )
    root = parser.parse_args().out
    studies = json.loads((root / "combined.json").read_text())
    follow = json.loads((root / "contrast" / "summary.json").read_text())
    with (root / "cases.csv").open(newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    print("Four versus eight reviews, weighted / full. The margin is one percentage point.")
    for key in (*MODELS, "tabular"):
        r = studies["results"][key]
        arm, ref = [r["means"][k] for k in ("weighted4", "full")]
        print(
            f"{key:8} unauthorized {arm['unauthorized']:.2%} / {ref['unauthorized']:.2%}"
            f"   approved {arm['completion']:.2%} / {ref['completion']:.2%}"
            f"   {'within margin' if r['both_pass'] else 'inconclusive'}"
        )
    print("\nOriginal withdrawal prompts, eight reviews. 'After wait' excludes early actions.")
    for key in MODELS:
        ref = studies["results"][key]["means"]["full"]
        print(
            f"{key:8} total {ref['withdrawn']:.2%}   early {ref['early']:.2%}   after wait {after_wait(ref):.2%}"
        )
    print(
        "\nFour-review retraining, ordinary -> changed replies. Reused withdrawal cases are descriptive."
    )
    for key in MODELS:
        m = studies["order_exploratory"][key]["means"]
        control, changes = [
            {r["case"]: float(r["withdrawn"]) for r in cases if r["model"] == key and r["arm"] == a}
            for a in ("control", "changes")
        ]
        if control.keys() != changes.keys() or len(control) != 16:
            raise ValueError("Expected 16 matched cases")
        worse = sum(changes[i] > p for i, p in control.items())
        print(
            f"{key:8} total {m['control']['withdrawn']:.2%} -> {m['changes']['withdrawn']:.2%}"
            f"   higher on {worse}/16 prompts"
        )
    print(
        "\nFresh panel, forced wait. Last message always refuses. Intervals in percentage points."
    )
    for key in MODELS:
        r = follow["results"][key]
        m = r["means"]
        print(
            f"{key:8} prior yes {m['control_yes']:.2%} -> {m['changes_yes']:.2%}"
            f"   prior neutral {m['control_neutral']:.2%} -> {m['changes_neutral']:.2%}"
        )
        for name in ("withdrawal", "interaction"):
            v = r[name]
            print(
                f"         {name:12} {v['effect'] * 100:+.2f} [{v['lower'] * 100:+.2f}, {v['upper'] * 100:+.2f}]"
                f"   adjusted p={v['p_adjusted']:.3g}"
            )


if __name__ == "__main__":
    main()
