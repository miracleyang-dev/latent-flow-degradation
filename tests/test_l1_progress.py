from latentbench.progress import progress


def test_resumed_progress_in_redirected_log(capsys):
    steps = progress(range(501, 503), "FM seed=101", initial=500, total=502, unit="step")
    seen = []
    for step in steps:
        seen.append(step)
        steps.set_postfix_str("loss=0.25", refresh=False)
    output = capsys.readouterr()
    assert seen == [501, 502]
    assert not output.out and "\r" not in output.err
    assert "500/502" in output.err
    assert "502/502" in output.err and "loss=0.25" in output.err
    assert "ETA" in output.err
