"""Keep package discovery independent of expensive compute imports."""

import subprocess
import sys


def test_geometry_import_does_not_load_compute_or_plotting_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import LFProp.geometry; "
            "assert not {'torch', 'matplotlib', 'pymoo', 'aerosandbox'} "
            "& sys.modules.keys(); "
            "import LFProp; assert set(LFProp.__all__) <= set(dir(LFProp))",
        ],
        check=True,
    )
