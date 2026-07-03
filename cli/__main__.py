# SPDX-License-Identifier: Apache-2.0
"""cli — AReaL 2.0 hybrid prototype CLI.

Subcommands (mirroring real AReaL's ``areal agent ...``):

- ``python -m cli run``     — spawn the 4-tier agent service
- ``python -m cli ps``      — list running components
- ``python -m cli status``  — same, with --watch for polling
- ``python -m cli stop``    — stop everything
- ``python -m cli logs -c <name> [-f]`` — show component logs
"""

from cli.areal_cli import main

if __name__ == "__main__":
    import sys
    sys.exit(main())
