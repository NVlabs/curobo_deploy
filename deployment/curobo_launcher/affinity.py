# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Set child affinity before exec, without preexec_fn in the threaded launcher."""
import os
import sys


def main():
    cpus = {int(value) for value in sys.argv[1].split(",")}
    if not cpus or not cpus.issubset(os.sched_getaffinity(0)):
        raise ValueError("Requested CPUs are unavailable")
    os.sched_setaffinity(0, cpus)
    os.execvpe(sys.argv[2], sys.argv[2:], os.environ)


if __name__ == "__main__":
    main()
