#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read CPU isolation/SMT configuration and task placement from sysfs/procfs."""
import argparse
from pathlib import Path


def cpu_set(value):
    result = set()
    for entry in value.strip().split(","):
        if not entry:
            continue
        bounds = [int(v) for v in entry.split("-")]
        if len(bounds) > 2 or any(v < 0 for v in bounds) or bounds[-1] < bounds[0]:
            raise ValueError("Invalid CPU list")
        result.update(range(bounds[0], bounds[-1] + 1))
    return result


def verify(rt_cpu, sibling_cpu, sys_cpu=Path("/sys/devices/system/cpu"), proc=Path("/proc")):
    for label in ("isolated", "nohz_full"):
        value = (sys_cpu / label).read_text().strip()
        if not {rt_cpu, sibling_cpu}.issubset(cpu_set(value)):
            raise ValueError(f"{label} does not contain CPUs {rt_cpu} and {sibling_cpu}: {value}")
        print(f"ok: {label} contains CPUs {rt_cpu} and {sibling_cpu} ({value})")
    siblings = (sys_cpu / f"cpu{rt_cpu}/topology/thread_siblings_list").read_text().strip()
    if sibling_cpu not in cpu_set(siblings):
        raise ValueError(f"CPUs {rt_cpu} and {sibling_cpu} are not SMT siblings: {siblings}")
    print(f"ok: CPUs {rt_cpu} and {sibling_cpu} are SMT siblings ({siblings})")
    print("Threads currently scheduled on the reserved pair: PID TID CPU POLICY RTPRIO NAME")
    for process in proc.iterdir():
        if not process.name.isdecimal():
            continue
        try:
            tasks = list((process / "task").iterdir())
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        for task in tasks:
            try:
                stat = (task / "stat").read_text()
                prefix, fields = stat.rsplit(")", 1)
                fields = fields.split()  # starts with stat field 3 (state)
                if int(fields[36]) in (rt_cpu, sibling_cpu):
                    print(process.name, task.name, fields[36], fields[38], fields[37], prefix.split("(", 1)[1])
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rt_cpu", nargs="?", type=int, default=1)
    parser.add_argument("sibling_cpu", nargs="?", type=int, default=19)
    args = parser.parse_args()
    if args.rt_cpu < 0 or args.sibling_cpu < 0 or args.rt_cpu == args.sibling_cpu:
        parser.error("Select two distinct nonnegative CPU numbers")
    try:
        verify(args.rt_cpu, args.sibling_cpu)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
