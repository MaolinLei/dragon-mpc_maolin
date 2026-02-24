#!/usr/bin/env python3

"""
Step 1: Minimal standalone script.

Goal: print tf = nsim * dt (and a small time grid sanity check).
No robot/URDF/aligator imports yet.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dt", type=float, default=0.01, help="simulation timestep [s]")
    parser.add_argument("--nsim", type=int, default=100, help="number of simulation steps")
    args = parser.parse_args()

    tf = float(args.nsim) * float(args.dt)
    n_times = int(args.nsim) + 1
    print(f"dt={args.dt:.6f} s, nsim={args.nsim}, tf={tf:.6f} s, times_len={n_times}")


if __name__ == "__main__":
    main()

