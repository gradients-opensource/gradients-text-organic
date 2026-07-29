from datetime import datetime, timedelta, timezone

from deadline_utils import (
    finalization_reserve_minutes,
    format_training_deadline,
    resolve_training_deadline,
)


def test_absolute_deadline_is_not_rebased_by_python_startup():
    shell_start = datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc)
    deadline_epoch = int((shell_start + timedelta(minutes=55)).timestamp())
    python_start = shell_start + timedelta(minutes=4)

    deadline = resolve_training_deadline(
        1,
        deadline_epoch,
        now=python_start,
    )

    assert int(deadline.timestamp()) == deadline_epoch
    assert deadline - python_start == timedelta(minutes=51)
    assert format_training_deadline(deadline) == "2026-07-29 12:55:00"


def test_direct_invocation_matches_shell_five_minute_reserve():
    now = datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc)

    deadline = resolve_training_deadline(1, now=now)

    assert deadline - now == timedelta(minutes=55)


def test_expired_absolute_deadline_is_rejected():
    now = datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc)

    try:
        resolve_training_deadline(1, int(now.timestamp()), now=now)
    except ValueError as exc:
        assert "future" in str(exc)
    else:
        raise AssertionError("expired deadline was accepted")


def test_disk_finalization_reserve_includes_two_measured_evaluations():
    assert finalization_reserve_minutes(3, 80, evaluation_count=2) == 7


if __name__ == "__main__":
    test_absolute_deadline_is_not_rebased_by_python_startup()
    test_direct_invocation_matches_shell_five_minute_reserve()
    test_expired_absolute_deadline_is_rejected()
    test_disk_finalization_reserve_includes_two_measured_evaluations()
