"""Install-space launch test for the process-only profile."""

from pathlib import Path
from runpy import run_path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchService
from launch.actions import ExecuteProcess
import pytest


def test_installed_launch():
    """Run the isolated process and propagate a simulated nonzero exit."""
    path = Path(get_package_share_directory('rover_bringup'))
    module = run_path(str(path / 'launch' / 'replay.launch.py'))
    description = module['generate_launch_description']()
    assert len(description.entities) == 1
    assert type(description.entities[0]) is ExecuteProcess
    service = LaunchService(argv=[])
    service.include_launch_description(description)
    assert service.run() == 0
    with pytest.raises(RuntimeError):
        module['_check_return_code'](type('Exit', (), {'returncode': 3})(), None)
