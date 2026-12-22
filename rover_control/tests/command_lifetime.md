# Receive-side command lifetime audit

This test calls only the in-memory controller. It opens no transport or actuator. It deliberately probes a stronger proposed behavior than the original unit tests on `comms-dev`. The branch that introduces the test is a red reference. Run the candidate patch separately. All deadlines and commands here are numerical fixtures.

From `rover_control`

```sh
out="$(mktemp -d)"
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Iinclude src/*.cpp tests/test_command_lifetime.cpp -o "$out/audit"
"$out/audit"
```

The test returns nonzero on a violation. The pinned 6888766f implementation failed 19 of 29 assertions. A single event can violate multiple assertions. Some assertions impose deliberately changed requirements, including disabled output after release or timeout and rejection of a partially non-finite request.

## Proposed contract for review

1. Only an explicit valid mode selection followed by a fresh input of that mode may enable output. Clear intent after expiry, mode change, link loss and stop. Link and motion lifetimes are separate. The receive-side test ceiling is 150 ms.
2. Reject invalid timestamps, clock rollback and stale sequence numbers, including across a link gap. A software stop is always honored. Releasing it clears intent. Fresh packets received during a stop must never be replayed.
3. Apply the same tests before processing an incoming event and before output. A delayed first tick must not hide a timeout or resurrect the previous request.
4. An input containing a non-finite scalar is invalid in its entirety. Test timeouts at equality. Require explicit mode reselection and new input after expiry, even when the next input arrives before the next controller tick.

## Limits

This is one proposed local cache policy. The current wire cannot prove source-generation time, authenticated origin, boot epoch or a new human grant. A delayed, previously unseen packet can appear locally fresh. A restarted client or link loss needs a reviewed session protocol. Testing this file cannot qualify a field command path. Verify physical inhibit, queue drain, selected writer, smoothing, electrical outputs, watchdog independence and stopping with the qualified owners before physical use.
