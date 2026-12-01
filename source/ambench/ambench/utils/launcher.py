# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab 3 launch options shared by the benchmark's standalone scripts."""

import argparse
import traceback
from collections.abc import Callable


def add_benchmark_launcher_args(parser: argparse.ArgumentParser, *, gui: bool = True) -> None:
    from isaaclab.app import add_launcher_args

    add_launcher_args(parser)
    parser.set_defaults(visualizer=["kit"] if gui else [])
    parser.add_argument("--headless", action="store_const", dest="visualizer", const=[], help="Run without a viewport.")
    parser.add_argument("--enable_cameras", action="store_true", help="Enable offscreen camera rendering.")


def run_and_close(main: Callable[[], None], simulation_app) -> None:
    """Report evaluation failures before Kit's fast shutdown exits the process."""
    try:
        main()
    except KeyboardInterrupt:
        simulation_app.close(exit_code=130)
        raise
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else int(error.code is not None)
        simulation_app.close(exit_code=code)
        raise
    except Exception:
        traceback.print_exc()
        simulation_app.close(exit_code=1)
        raise
    simulation_app.close()
