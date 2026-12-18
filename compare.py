"""Compare a candidate benchmark against the control. Exits 1 on a regression.

Example:
    python compare.py results/control.jsonl results/candidate.jsonl --min-generation-gain 0.25
"""

import argparse
import sys

import sayro_bench as sb


def fmt(value):
    if value is None:
        return "-"
    return f"{value:.3f}" if abs(value) < 100 else f"{value:.0f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("control")
    parser.add_argument("candidate")
    parser.add_argument("--p50-tolerance", type=float, default=0.05, help="Allowed p50 slowdown (default 0.05 = 5%%)")
    parser.add_argument("--p95-tolerance", type=float, default=0.10, help="Allowed p95 slowdown (default 0.10)")
    parser.add_argument(
        "--min-generation-gain", type=float,
        help="Required drop in generation p50, e.g. 0.25 for the roadmap P1 target",
    )
    parser.add_argument("--allow-mismatch", action="store_true", help="Compare runs with different setups")
    args = parser.parse_args()

    result = sb.compare(
        sb.read_jsonl(args.control),
        sb.read_jsonl(args.candidate),
        args.p50_tolerance,
        args.p95_tolerance,
        args.min_generation_gain,
    )

    print(f"{'metric':24} {'control':>10} {'candidate':>10} {'change':>8}")
    for name, a, b, change in result["rows"]:
        shown = "-" if change is None else f"{change:+.1%}"
        print(f"{name:24} {fmt(a):>10} {fmt(b):>10} {shown:>8}")
    c, k = result["control"], result["candidate"]
    print()
    print(f"passed runs      control {c['ok_timed_runs']}/{c['timed_runs']}, candidate {k['ok_timed_runs']}/{k['timed_runs']}")
    print(f"warning runs     control {c['warning_runs']}, candidate {k['warning_runs']}")
    print(f"identical tokens {result['identical_token_prompts']}/{result['compared_prompts']} prompts")
    print("                 (a pure speed change with the same seeds should keep these identical)")

    failed = bool(result["problems"])
    if result["mismatches"]:
        print()
        print("Setup differs, so timings may not be comparable:")
        for line in result["mismatches"]:
            print(f"  {line}")
        if not args.allow_mismatch:
            failed = True
            print("  Rerun both on the same setup, or pass --allow-mismatch.")
    if result["problems"]:
        print()
        print("Regressions:")
        for line in result["problems"]:
            print(f"  {line}")
    print()
    print("FAIL" if failed else "PASS (now blind-listen before merging)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
