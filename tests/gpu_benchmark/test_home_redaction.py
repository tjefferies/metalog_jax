"""Regression test: published results never contain the home directory.

``home_as_tilde`` writes the home directory as ``~`` so that results don't name
the user. It rewrites the home directory wherever a path under it starts, that
is wherever it is not the tail of a longer absolute path, and leaves paths that
only resemble it as they are (FR-018). The home directory here is made up.
"""
# Copyright: Travis Jefferies 2026

from absl.testing import absltest, parameterized

from benchmarks.gpu.common import home_as_tilde

HOME = "/home/tester"


class HomeRedactionTest(parameterized.TestCase):
    """The home directory is rewritten wherever a path under it starts."""

    @parameterized.named_parameters(
        ("square_bracket", "[/home/tester/x]", "[~/x]"),
        ("bracket_alone", "[/home/tester]", "[~]"),
        ("round_bracket", "(/home/tester/x)", "(~/x)"),
        ("curly_bracket", "{/home/tester/x}", "{~/x}"),
        ("list", "['/home/tester/a', '/home/tester/b']", "['~/a', '~/b']"),
        ("comma", "a,/home/tester/b", "a,~/b"),
        ("comma_at_end", "/opt/a,/home/tester", "/opt/a,~"),
        ("semicolon", "a;/home/tester/b", "a;~/b"),
        ("include_flag", "-I/home/tester/include", "-I~/include"),
        ("include_flag_in_command", "cc -I/home/tester/inc x.c", "cc -I~/inc x.c"),
        ("library_flag", "-L/home/tester/lib", "-L~/lib"),
        ("file_url", "file:///home/tester/x", "file://~/x"),
        ("file_url_in_text", "see file:///home/tester/x.html", "see file://~/x.html"),
        ("file_url_after_equals", "url=file:///home/tester", "url=file://~"),
    )
    def test_the_home_directory_is_rewritten(self, text, expected):
        """The home directory after the delimiter is written as ~."""
        self.assertEqual(home_as_tilde(text, HOME), expected)

    @parameterized.named_parameters(
        ("longer_user_name", "/home/testers/x"),
        ("longer_user_name_after_bracket", "[/home/testers]"),
        ("longer_user_name_after_flag", "-I/home/testers/include"),
        ("other_root", "/data/home/tester/x"),
        ("other_root_after_bracket", "[/data/home/tester]"),
        ("other_root_after_comma", "a,/data/home/tester"),
        ("other_root_after_flag", "-I/data/home/tester/include"),
        ("other_root_in_file_url", "file:///data/home/tester/x"),
        ("other_scheme", "https://example.org/home/tester"),
    )
    def test_a_look_alike_path_is_left_unchanged(self, text):
        """A path that only resembles the home directory stays as it is."""
        self.assertEqual(home_as_tilde(text, HOME), text)


if __name__ == "__main__":
    absltest.main()
