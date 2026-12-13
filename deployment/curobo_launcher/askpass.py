# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Password goes only to sudo's askpass pipe; never to application logs."""
import sys


def main():
    import tkinter as tk
    from tkinter import simpledialog

    root = tk.Tk()
    root.withdraw()
    try:
        password = simpledialog.askstring("cuRobo — Administrator authentication",
            "Enter your sudo password to configure this machine.", show="*", parent=root)
    finally:
        root.destroy()
    if password is None:
        return 1
    sys.stdout.write(password + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
