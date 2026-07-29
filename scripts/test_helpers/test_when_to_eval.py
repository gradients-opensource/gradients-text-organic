"""Regression tests for short smoke-run evaluation scheduling."""

from unittest.mock import patch

from deadline_utils import WhenToEvalHandler


def test_zero_steps_per_epoch_does_not_divide_by_zero():
    handler = WhenToEvalHandler(
        end_time="2999-01-01 00:00:00",
        steps_per_epoch=0,
        periodic_save_steps=0,
        max_steps=2,
    )

    assert handler(1) == {"eval": False, "reason": "none"}
    assert handler(2) == {"eval": True, "reason": "max_step"}


def test_finalization_reserve_never_drops_below_three_minutes():
    handler = WhenToEvalHandler(
        end_time="2999-01-01 00:00:00",
        save_before_remaining_time=1,
    )

    assert handler.save_before_remaining_time == 3


def test_measured_eval_runtime_expands_disk_finalization_reserve():
    handler = WhenToEvalHandler(
        end_time="2999-01-01 00:00:00",
        save_before_remaining_time=3,
        finalization_eval_count=2,
    )

    assert handler.record_evaluation_runtime(80)
    assert handler.save_before_remaining_time == 7
    assert not handler.record_evaluation_runtime(40)
    assert handler.save_before_remaining_time == 7


def test_deadline_trigger_wins_over_periodic_and_epoch_triggers():
    handler = WhenToEvalHandler(
        end_time="2999-01-01 00:00:00",
        periodic_save_steps=2,
        steps_per_epoch=2,
    )

    with patch(
        "deadline_utils.check_remaining_time_less_than_minutes",
        return_value=True,
    ):
        assert handler(2) == {"eval": True, "reason": "end_time"}


if __name__ == "__main__":
    test_zero_steps_per_epoch_does_not_divide_by_zero()
    test_finalization_reserve_never_drops_below_three_minutes()
    test_measured_eval_runtime_expands_disk_finalization_reserve()
    test_deadline_trigger_wins_over_periodic_and_epoch_triggers()
