"""evaluate: the trained policy as a closed-loop benchmark client (method identity "flashdexretarget").

    python -m flashdex_h2r.evaluate --socket SOCK --run RUN [--checkpoint DIR] [--output DIR] [--device cpu]
        [--no-compile]

RUN is a flashdex_h2r.train run; the default checkpoint is its final/ (the confirmed deployment rule). The
server must publish full contact coverage (contact_sensing.include_robot_robot=true).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--device", default="cpu", help="a few episodes run faster on the CPU than on a GPU")
    ap.add_argument("--no-compile", dest="compile", action="store_false",
                    help="start faster and without a C++ compiler, with slower steps (flashdex_h2r.step_graph)")
    ap.add_argument("--timeout-s", type=float, default=900.0)
    args = ap.parse_args(argv)
    import torch

    torch.set_num_threads(1)  # the tensors of a step are small: more threads do not help
    from flashdex_h2r.client_loop import run
    from flashdex_h2r.controller import Controller

    run(Controller(args.run, args.checkpoint, args.device, args.compile), args.socket, args.timeout_s, args.output)


if __name__ == "__main__":
    main()
