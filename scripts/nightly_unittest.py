"""Run registered unittest targets without mixing native diagnostics into case lines."""

import sys
import unittest


class ResultLines:
    """Hold only the current partial unittest line, even across runner flushes."""

    def __init__(self, stream):
        self.stream = stream
        self.pending = ""

    def write(self, text):
        self.pending += text
        complete, newline, partial = self.pending.rpartition("\n")
        if newline:
            # A C library may have left stderr in the middle of a line.
            prefix = "\n" if complete.startswith(("test", "setUpClass", "setUpModule")) else ""
            self.stream.write(prefix + complete + newline)
            self.pending = partial
        return len(text)

    def flush(self):
        self.stream.flush()


if __name__ == "__main__":
    runner = unittest.TextTestRunner(stream=ResultLines(sys.stderr), verbosity=2, descriptions=False)
    unittest.main(module=None, testRunner=runner)
