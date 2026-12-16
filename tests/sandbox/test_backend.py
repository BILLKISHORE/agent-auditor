from agent_auditor.sandbox.backend import LABEL, ExecResult, clip, exec_argv, run_argv


def test_containers_have_no_network_and_carry_our_label():
    argv = run_argv("img:1")
    assert argv[argv.index("--network") + 1] == "none"
    assert argv[argv.index("--label") + 1] == LABEL
    assert "no-new-privileges" in argv
    assert argv[-1] == "img:1"


def test_exec_runs_as_given_user_under_a_timeout():
    argv = exec_argv("c1", ["sh", "-c", "pytest"], user="agent", interactive=False, timeout_s=30)
    assert argv[argv.index("--user") + 1] == "agent"
    assert argv[argv.index("c1") + 1 :] == [
        "timeout",
        "--kill-after",
        "2",
        "30",
        "sh",
        "-c",
        "pytest",
    ]
    assert "--interactive" not in argv


def test_exec_is_interactive_only_when_stdin_is_sent():
    argv = exec_argv("c1", ["cat"], user="agent", interactive=True, timeout_s=5)
    assert "--interactive" in argv


def test_long_output_is_clipped_keeping_both_ends():
    text = "START" + "x" * 50_000 + "END"
    clipped = clip(text, limit=1_000)
    assert clipped.startswith("START") and clipped.endswith("END")
    assert "chars of output cut" in clipped


def test_exit_124_means_timed_out():
    assert ExecResult(exit_code=124, output="").timed_out
    assert not ExecResult(exit_code=1, output="").timed_out


def test_extra_caps_are_added_only_when_asked():
    assert "SETUID" not in run_argv("img:1")
    argv = run_argv("img:1", caps=("SETUID", "SETGID"))
    assert argv[argv.index("SETUID") - 1] == "--cap-add"
    assert argv[-1] == "img:1"
