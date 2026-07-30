from pathlib import Path

from k3_probe.golden import launcher


def test_launcher_preserves_virtualenv_executable_path(monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    probe = source / "k3_probe"
    probe.mkdir()
    (probe / "warm_server.py").write_text("")
    cache = tmp_path / "cache"
    cache.mkdir()
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    base = tmp_path / "base-python"
    base.write_text("")
    executable = bin_dir / "python"
    executable.symlink_to(base)

    captured = {}

    class Process:
        pid = 1

    def fake_popen(command, **kwargs):
        captured["command"] = command
        return Process()

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    worker = launcher.launch_warm_candidate(
        source_root=source,
        python_executable=executable,
        cache_dir=cache,
    )
    try:
        assert captured["command"][0] == str(executable.absolute())
    finally:
        worker.private_dir.rmdir()
