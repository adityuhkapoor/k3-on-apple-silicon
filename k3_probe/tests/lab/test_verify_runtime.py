import json

from k3_probe.lab.verify_runtime import main


def test_protocol_self_test_is_model_free(capsys):
    assert main(["--protocol-self-test"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "PASS"
    assert len(report["trace_root"]) == 64


def test_real_command_fails_closed_until_isolated_adapter_exists(capsys):
    assert main(["--oracle", "o", "--suite", "s", "--candidate", "c",
                 "--stage", "isolated_real_case", "--evidence-store", "evidence"]) == 2
    assert "UNMEASURED" in capsys.readouterr().err
