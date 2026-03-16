"""
Command-line utilities for running and manipulating training commands.
"""

import os
import re
import subprocess


def run_cmd_with_log(cmd: str, log_file_path: str, env_vars: dict = None) -> None:
    """Run a shell command, streaming output to both console and log file."""
    with open(log_file_path, "w") as log_file:
        process_env = os.environ.copy()
        if env_vars:
            process_env.update(env_vars)

        process = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=process_env,
        )

        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()

        return_code = process.wait()
        log_file.write(f"\nProcess completed with return code: {return_code}\n")


def replace_args_in_cmd(cmd: str, arg_name: str, arg_value: str):
    """Replace the value of a CLI argument in a command string."""
    pattern = f"(?P<p>--{arg_name}(\\s+)([^\\s]+))(\\s+)"
    match = re.search(pattern, cmd)
    if match:
        left_index = match.start("p")
        right_index = match.end("p")
        return cmd[:left_index] + f" --{arg_name} {arg_value} " + cmd[right_index:]
    return None


def extract_value_from_cmd(cmd: str, arg_name: str):
    """Extract the value of a CLI argument from a command string."""
    pattern = f"(?P<p>--{arg_name}(\\s+)(?P<value>[^\\s]+))(\\s+)"
    match = re.search(pattern, cmd)
    if match:
        return match.group("value")
    return None


def extract_output_dir(train_cmd: str):
    """Extract output_dir path from a training command."""
    match = re.search(r"--output_dir\s+(.*?)\s+", train_cmd)
    if match:
        return match.group(1)
    return None
