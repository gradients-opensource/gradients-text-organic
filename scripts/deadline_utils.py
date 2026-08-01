"""Shared training-deadline helpers.

The container entrypoint owns the actual wall-clock deadline.  Python accepts
that absolute Unix timestamp so startup work and retries cannot reset the
budget.  The fallback is kept for direct/manual invocations of text_trainer.
"""

import time
from datetime import datetime, timedelta, timezone
from typing import Optional


SHELL_RESERVE_SECONDS = 5 * 60
MINIMUM_TRAINING_SECONDS = 60
DEADLINE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEV_PASS_COMPLETION_RESERVE_SECONDS = 3 * 60
DEV_PASS_RUNTIME_MARGIN = 1.5
DEV_PASS_MIN_TIMING_SAMPLES = 3


def resolve_training_deadline(
    hours_to_complete: float,
    deadline_epoch: Optional[int] = None,
    *,
    now: Optional[datetime] = None,
) -> datetime:
    """Return the UTC deadline used by every stage of the training process."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    if deadline_epoch is not None:
        deadline = datetime.fromtimestamp(deadline_epoch, tz=timezone.utc)
        if deadline <= now:
            raise ValueError("training deadline must be in the future")
        return deadline

    # Direct text_trainer invocations do not have an outer timeout to supply
    # the canonical timestamp. Mirror entrypoint.sh's conservative budget.
    training_seconds = max(
        MINIMUM_TRAINING_SECONDS,
        hours_to_complete * 3600 - SHELL_RESERVE_SECONDS,
    )
    return now + timedelta(seconds=training_seconds)


def format_training_deadline(deadline: datetime) -> str:
    """Format a deadline for the existing trainer request schema."""
    return deadline.astimezone(timezone.utc).strftime(DEADLINE_FORMAT)


def finalization_reserve_minutes(
    base_minutes: float,
    evaluation_runtime_seconds: float,
    evaluation_count: int = 1,
) -> float:
    """Calculate a conservative reserve from observed finalization work."""
    base_minutes = max(3.0, float(base_minutes))
    try:
        evaluation_runtime_seconds = float(evaluation_runtime_seconds)
    except (TypeError, ValueError):
        return base_minutes
    if evaluation_runtime_seconds <= 0:
        return base_minutes

    evaluation_count = max(1, int(evaluation_count))
    measured_minutes = evaluation_runtime_seconds * evaluation_count * 1.5 / 60
    return base_minutes + measured_minutes


class DevPassDeadlineGuard:
    """Decide whether an optional dev pass can still finish before timeout.

    The first few micro-batches measure the real dev-training cost. After that,
    every next micro-batch is allowed only if the projected remaining epoch plus
    checkpoint/process cleanup fits before the shared shell deadline.
    """

    def __init__(
        self,
        deadline_epoch: Optional[int],
        completion_reserve_seconds: float = DEV_PASS_COMPLETION_RESERVE_SECONDS,
        runtime_margin: float = DEV_PASS_RUNTIME_MARGIN,
        min_timing_samples: int = DEV_PASS_MIN_TIMING_SAMPLES,
    ):
        self.deadline_epoch = deadline_epoch
        self.completion_reserve_seconds = max(
            0.0, float(completion_reserve_seconds)
        )
        self.runtime_margin = max(1.0, float(runtime_margin))
        self.min_timing_samples = max(1, int(min_timing_samples))
        self._runtime_total = 0.0
        self._runtime_max = 0.0
        self._runtime_samples = 0

    def record_step(self, runtime_seconds: float) -> None:
        runtime_seconds = max(0.0, float(runtime_seconds))
        self._runtime_total += runtime_seconds
        self._runtime_max = max(self._runtime_max, runtime_seconds)
        self._runtime_samples += 1

    def can_finish(
        self,
        remaining_steps: int,
        *,
        now_epoch: Optional[float] = None,
    ) -> tuple[bool, Optional[float], Optional[float]]:
        """Return ``(allowed, projected_work, available_work_window)``."""
        if self.deadline_epoch is None:
            return True, None, None

        now_epoch = time.time() if now_epoch is None else float(now_epoch)
        available = (
            float(self.deadline_epoch)
            - now_epoch
            - self.completion_reserve_seconds
        )
        if available <= 0:
            return False, None, available

        if self._runtime_samples < self.min_timing_samples:
            return True, None, available

        average_runtime = self._runtime_total / self._runtime_samples
        conservative_runtime = max(
            self._runtime_max,
            average_runtime * self.runtime_margin,
        )
        projected = max(0, int(remaining_steps)) * conservative_runtime
        return projected < available, projected, available


def check_remaining_time_less_than_minutes(end_time: str, minutes: float) -> bool:
    end = datetime.strptime(end_time, DEADLINE_FORMAT).replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    time_diff = end - now
    result = time_diff.total_seconds() < minutes * 60
    if result:
        print(f"agora={now} fim={end} diff={time_diff}", flush=True)
    return result


class WhenToEvalHandler:
    """Schedule evaluations while protecting the final wall-clock save."""

    def __init__(
        self,
        end_time: str,
        save_before_remaining_time: float = 3,
        periodic_save_steps: int = -1,
        steps_per_epoch: int = -1,
        max_steps: int = -1,
        finalization_eval_count: int = 1,
    ):
        # Three minutes is the hard minimum between the final eval/save trigger
        # and the outer timeout. Configurations may request a larger reserve.
        self.base_save_before_remaining_time = max(
            3.0, float(save_before_remaining_time)
        )
        self.save_before_remaining_time = self.base_save_before_remaining_time
        self.run_eval = False
        self.end_time = end_time
        self.periodic_save_steps = periodic_save_steps
        self.steps_per_epoch = steps_per_epoch
        self.max_steps = max_steps
        self.finalization_eval_count = max(1, int(finalization_eval_count))

    def ensure_reserve_minutes(self, minutes: float, reason: str) -> bool:
        """Increase the finalization reserve monotonically."""
        minutes = max(self.base_save_before_remaining_time, float(minutes))
        if minutes <= self.save_before_remaining_time:
            return False
        self.save_before_remaining_time = minutes
        print(
            f"reserva final ajustada para {minutes:.1f}min ({reason})",
            flush=True,
        )
        return True

    def record_evaluation_runtime(self, runtime_seconds: float) -> bool:
        """Budget measured eval work plus safety margin before final timeout.

        Disk averaging performs a second evaluation at train end, so callers
        select two expected evaluations for that mode. The base reserve remains
        available for checkpoint writes/consolidation and process teardown.
        """
        if self.run_eval:
            return False
        try:
            runtime_seconds = float(runtime_seconds)
        except (TypeError, ValueError):
            return False
        if runtime_seconds <= 0:
            return False
        return self.ensure_reserve_minutes(
            finalization_reserve_minutes(
                self.base_save_before_remaining_time,
                runtime_seconds,
                self.finalization_eval_count,
            ),
            reason=(
                f"eval={runtime_seconds:.1f}s x "
                f"{self.finalization_eval_count} com margem"
            ),
        )

    def __call__(self, global_step: int) -> dict:
        # The deadline must win over coincident epoch/periodic evaluations:
        # only the end_time reason makes the callback stop training after save.
        if self.save_before_remaining_time > 0 and not self.run_eval:
            if check_remaining_time_less_than_minutes(
                self.end_time, self.save_before_remaining_time
            ):
                print("tempo acabando, avaliando e salvando", flush=True)
                self.run_eval = True
                return {"eval": True, "reason": "end_time"}

        if (
            self.steps_per_epoch > 0
            and global_step % self.steps_per_epoch == 0
            and global_step > 1
        ):
            return {"eval": True, "reason": "epoch"}

        if (
            self.periodic_save_steps > 0
            and global_step % self.periodic_save_steps == 0
            and global_step > 1
        ):
            return {"eval": True, "reason": "periodic"}

        if self.max_steps != -1 and global_step == self.max_steps:
            print(f"teto atingido: {self.max_steps} passos", flush=True)
            return {"eval": True, "reason": "max_step"}

        return {"eval": False, "reason": "none"}
