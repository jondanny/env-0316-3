"""
Training-specific utilities: OOM handling, WandB env setup, checkpoint management.
"""

import os

from core.models.utility_models import TaskType

from cmd_utils import extract_value_from_cmd, replace_args_in_cmd, run_cmd_with_log

OOM_ERROR = "torch.OutOfMemoryError: CUDA out of memory"
VLLM_OOM_ERROR = "ValueError: No available memory for the cache blocks"


def get_error_type(log_path: str):
    """Detect OOM error type from log file content."""
    if not os.path.exists(log_path):
        return None
    with open(log_path, "r") as f:
        text = f.read()
    if OOM_ERROR in text:
        return OOM_ERROR
    if VLLM_OOM_ERROR in text:
        return VLLM_OOM_ERROR
    return None


def apply_oom_recovery(
    train_cmd: str,
    log_path: str,
    task_type: str,
) -> str:
    """
    Apply OOM recovery: reduce batch size or disable VLLM.
    Returns the modified command.
    """
    error_type = get_error_type(log_path)
    if not error_type:
        return train_cmd

    if error_type == OOM_ERROR:
        current_batch_size = extract_value_from_cmd(
            train_cmd, "per_device_train_batch_size"
        )
        if current_batch_size:
            batch_size = int(current_batch_size)
            if batch_size > 1:
                new_batch_size = batch_size // 2
                print(
                    f"Reducing batch size from {batch_size} to {new_batch_size}",
                    flush=True,
                )
                result = replace_args_in_cmd(
                    train_cmd,
                    "per_device_train_batch_size",
                    str(new_batch_size),
                )
                if result:
                    return result
            else:
                print("batch size is 1, cannot reduce further", flush=True)
                if task_type == TaskType.GRPOTASK.value:
                    result = replace_args_in_cmd(train_cmd, "use_vllm", "False")
                    if result:
                        return result

    elif error_type == VLLM_OOM_ERROR and task_type == TaskType.GRPOTASK.value:
        print("VLLM OOM error, disable VLLM", flush=True)
        result = replace_args_in_cmd(train_cmd, "use_vllm", "False")
        if result:
            return result

    return train_cmd


def build_wandb_env_vars(
    task_id: str,
    expected_repo_name: str,
    wandb_mode: str = "offline",
    wandb_project: str = None,
    wandb_entity: str = None,
) -> dict:
    """Build environment variables for WandB logging."""
    env_vars = {
        "WANDB_MODE": wandb_mode,
        "WANDB_RUN_ID": f"{task_id}_{expected_repo_name}",
        "WANDB_NAME": f"{task_id}_{expected_repo_name}",
    }
    wandb_token = os.environ.get("WANDB_API_KEY") or os.environ.get("WANDB_TOKEN")
    if wandb_token:
        env_vars["WANDB_API_KEY"] = wandb_token
    if wandb_mode == "online":
        if wandb_project:
            env_vars["WANDB_PROJECT"] = wandb_project
        if wandb_entity:
            env_vars["WANDB_ENTITY"] = wandb_entity
    return env_vars


def reset_log_file(log_path: str) -> None:
    """Clear log file and write starting marker."""
    with open(log_path, "w") as f:
        f.write("STARTING TRAINING")
