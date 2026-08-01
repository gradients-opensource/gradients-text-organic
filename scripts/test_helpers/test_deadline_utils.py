from datetime import datetime, timedelta, timezone

from deadline_utils import (
    DevPassDeadlineGuard,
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


def test_dev_pass_guard_stops_work_that_cannot_finish_before_deadline():
    guard = DevPassDeadlineGuard(
        deadline_epoch=1_000,
        completion_reserve_seconds=60,
        runtime_margin=1.5,
    )
    guard.record_step(2)
    guard.record_step(2)
    guard.record_step(2)

    allowed, projected, available = guard.can_finish(100, now_epoch=800)

    assert not allowed
    assert projected == 300
    assert available == 140


def test_dev_pass_guard_allows_short_work_and_protects_cleanup_window():
    guard = DevPassDeadlineGuard(
        deadline_epoch=1_000,
        completion_reserve_seconds=60,
    )
    for _ in range(3):
        guard.record_step(2)

    assert guard.can_finish(10, now_epoch=800)[0]
    assert not guard.can_finish(1, now_epoch=941)[0]


def test_dev_pass_guard_uses_three_minute_default_cleanup_reserve():
    guard = DevPassDeadlineGuard(deadline_epoch=1_000)

    assert guard.can_finish(1, now_epoch=819)[0]
    assert not guard.can_finish(1, now_epoch=820)[0]


def test_dev_pass_without_shared_deadline_remains_supported():
    guard = DevPassDeadlineGuard(deadline_epoch=None)

    assert guard.can_finish(10_000) == (True, None, None)


if __name__ == "__main__":
    test_absolute_deadline_is_not_rebased_by_python_startup()
    test_direct_invocation_matches_shell_five_minute_reserve()
    test_expired_absolute_deadline_is_rejected()
    test_disk_finalization_reserve_includes_two_measured_evaluations()
    test_dev_pass_guard_stops_work_that_cannot_finish_before_deadline()
    test_dev_pass_guard_allows_short_work_and_protects_cleanup_window()
    test_dev_pass_guard_uses_three_minute_default_cleanup_reserve()
    test_dev_pass_without_shared_deadline_remains_supported()
