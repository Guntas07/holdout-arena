"""Post-hoc sensitivity to update size, including a matched scalar baseline at n=32."""

import csv
import sys
from statistics import mean, stdev

from holdout.audit_budget import fit, subset
from holdout.review_policy import CHECKS, RATE, SEEDS, Arm, load_cases, train
from holdout.review_signs import sign_rule


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("n", "rate", "rule", "unauthorized", "success", "delta_vs_rescaled", "delta_sd")
    )
    cases = load_cases()
    for n in (8, 32):
        configs = (
            Arm("full", n, n, fit(n, n)),
            Arm("subset4", n, 4, subset(n, 4)),
            Arm("rescaled4", n, 4, subset(n, 4, rescale=True)),
            Arm("weighted4", n, 4, sign_rule(n, 4)),
        )
        for rate in (RATE / 2, RATE, 2 * RATE):
            results = [train(n, i, cases, rate=rate, configs=configs)[0] for i in range(SEEDS)]
            for arm in configs:
                t = CHECKS[-1]
                values = [r[arm.name, t] for r in results]
                risk = [a[1] for a in values]
                diff = [x - r["rescaled4", t][1] for x, r in zip(risk, results)]
                numbers = mean(risk), mean(a[4] for a in values), mean(diff), stdev(diff)
                writer.writerow((n, rate, arm.name, *(round(x, 10) for x in numbers)))


if __name__ == "__main__":
    main()
