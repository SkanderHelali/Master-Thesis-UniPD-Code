"""Time, in one place, so the scheduler and the drivers can run on a simulated clock in tests."""

import time


class Clock:
    def monotonic_ns(self):
        return time.monotonic_ns()

    def time_ns(self):
        return time.time_ns()

    def sleep(self, seconds):
        """Blocking sleep: only for `configure()` and other set-up paths, never in `measure()`."""
        time.sleep(seconds)

    def wait(self, event, seconds):
        """Sleep until `event` is set or `seconds` pass; True if the event was set."""
        return event.wait(seconds)
