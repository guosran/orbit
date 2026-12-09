#!/usr/bin/env python3
"""Check a review unit's actual added + deleted lines, including deletions."""

import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Exact base revision")
    parser.add_argument("--head", default="HEAD", help="Exact review head revision")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--preferred", type=int, default=1000)
    args = parser.parse_args()
    if not 0 < args.preferred <= args.limit:
        parser.error("require 0 < preferred <= limit")
    # Resolve revisions before diffing: a revision beginning with '-' must not
    # become a git option. Two trees also work for independent publication
    # histories, where a three-dot diff has no merge base.
    revisions = [subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", value + "^{commit}"],
        text=True).strip() for value in (args.base, args.head)]
    output = subprocess.check_output(
        ["git", "diff", "--numstat", "--no-renames", *revisions, "--"], text=True)
    added = deleted = paths = 0
    for row in output.splitlines():
        first, second, path = row.split("\t", 2)
        if first == "-" or second == "-":
            parser.exit(1, "Cannot budget a binary change: " + path + "\n")
        added += int(first)
        deleted += int(second)
        paths += 1
    total = added + deleted
    print(f"{paths} paths: +{added} -{deleted} = {total} changed lines")
    if total > args.limit:
        parser.exit(1, f"FAIL: exceeds hard limit {args.limit}\n")
    if total > args.preferred:
        print(f"PASS, above preferred {args.preferred}; explain the review boundary")
    else:
        print(f"PASS: within preferred {args.preferred}")


if __name__ == "__main__":
    main()
