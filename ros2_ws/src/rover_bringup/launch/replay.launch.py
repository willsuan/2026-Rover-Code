"""Launch the installed offline navigation check with no ROS nodes."""

from pathlib import Path

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import ExecuteProcess


def _check_return_code(event, context):
    """Fail the launch as well if the process failed."""
    if event.returncode != 0:
        raise RuntimeError(f'Offline navigation check exited {event.returncode}')
    return []


def generate_launch_description():
    """Use the installed fixture with fixed arguments and no shell."""
    prefix = Path(get_package_prefix('rover_replay'))
    executable = prefix / 'lib' / 'rover_replay' / 'rover_replay'
    return LaunchDescription([
        ExecuteProcess(
            cmd=[str(executable), 'nav-check'],
            output='screen',
            on_exit=_check_return_code,
        ),
    ])
