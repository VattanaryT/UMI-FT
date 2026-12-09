#!/usr/bin/env python3
"""ACP runner for an r1rel-local checkpoint.

Patches ``action21_postprocess`` before the controller binds it, then calls
the existing runner. ``UMIFT_R1REL_LOCAL=1`` maps carried-frame positions back
to the fixture frame. With the flag unset, the patched function is the stock
postprocess.
"""

from __future__ import annotations


def main() -> None:
    from surface.backends.hardware.r1rel_local import install_postprocess

    install_postprocess()
    from PyriteEnvSuites.env_runners.umift_env_runner import main as run

    run()


if __name__ == "__main__":
    main()
