# Rover replay

This is an offline test package in the team's ROS workspace. It can also run directly with Python 3.10+ without a ROS graph. Its only sink is a mathematical model. It has no hardware mode.

From the repository root, use a fresh environment with NumPy and pytest.

```sh
export PYTHONPATH="$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
python -m rover_replay preflight --output preflight.jsonl
python -m rover_replay verify preflight.jsonl
python -m pytest -q ros2_ws/src/rover_replay/test
```

Pass `--profile FILE` before the subcommand for a stricter copy of [the closed fixture profile](rover_replay/profiles/laptop-v1.json). Unknown writers, online sinks, repeated keys, weaker ceilings and remaps fail. No dynamic class loading or plugin names come from that file.

## Semantics

- All clocks are integer milliseconds in one run epoch. Each input carries its own acquisition time. A small affine fit checks held-out clock pairs for recorded data and refuses extrapolation. Real clock qualification needs separate evidence.
- A task acquires all its resources or none. A cancel, deadline or stop removes eligibility immediately. Locks remain until a distinct, fresh post-hold rest sample. A global stop latches for the life of the executive. Verified completion also needs the skill's independent outcome sample.
- An event stores a monotone decision time and optional references to earlier evidence. Bytes are canonical JSON lines with per-source sequence and a count and SHA-256 trailer. These detect accidental changes. Source permissions and witness trust require separate review.
- Run and epoch IDs are fixture inputs. Preserve the same identity for an exact replay. Allocate a new identity on reset or changed inputs. Immutable output files accept byte-identical retries and refuse replacements. Use a local POSIX filesystem with hard links.

No synthetic test can qualify the real vehicle, its control authority or stopping behavior.
