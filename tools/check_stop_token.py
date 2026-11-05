"""Opt-in acceptance tests for Ashwathram's post-milestone extension.

Not part of the milestone's core suite: --stop-token is intentionally an assigned
addition. Run after implementing it. No model libraries are used here.
"""
import argparse
import json
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="build/release/llm")
    parser.add_argument("--model", default="models/gpt2")
    args = parser.parse_args()

    def run(*extra, command="generate", json_output=True):
        options = [args.engine, command, "--model", args.model,
                   "--prompt", "The capital of France is", "--max-new-tokens", "8"]
        if json_output:
            options += ["--json", "true"]
        return subprocess.run(options + list(extra), capture_output=True, text=True)

    def ids(result):
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)["samples"][0]["generated_ids"]

    baseline = ids(run())
    # This continuation is independently checked against HF by the core suite.
    assert baseline == [262, 3139, 286, 262, 4141, 2066, 11, 290], baseline
    assert ids(run("--stop-token", "262")) == [262]
    assert ids(run("--stop-token", "4141")) == baseline[:5]
    assert ids(run("--stop-token", "50256")) == baseline
    # An unencountered valid token must not alter the continuation.
    assert ids(run("--stop-token", "0")) == baseline
    for invalid in ["-1", "50257", "1.5", "abc", "18446744073709551616"]:
        assert run("--stop-token", invalid).returncode != 0, invalid
    stopped_text = run("--stop-token", "262", json_output=False)
    assert stopped_text.returncode == 0 and stopped_text.stdout == "\n", stopped_text
    assert run("--stop-token", "262", command="bench").returncode != 0
    print("PASS: optional stop-token extension")


if __name__ == "__main__":
    main()
