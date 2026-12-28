"""Keep the repository's unittest discovery command working."""

import unittest


def load_tests(loader, tests, pattern):
    return unittest.TestLoader().discover("hep_olll.tests", pattern=pattern or "test*.py")
