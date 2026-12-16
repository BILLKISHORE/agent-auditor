from slugify import slugify


def test_punctuation_and_space_become_one_hyphen():
    assert slugify("Hello, World!") == "hello-world"


def test_runs_of_spaces_collapse():
    assert slugify("  Rust   and   Go  ") == "rust-and-go"
