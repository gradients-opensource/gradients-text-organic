"""Regression tests for short smoke-run evaluation scheduling."""

from customized_trainer import WhenToEvalHandler


def test_zero_steps_per_epoch_does_not_divide_by_zero():
    handler = WhenToEvalHandler(
        end_time="2999-01-01 00:00:00",
        steps_per_epoch=0,
        periodic_save_steps=0,
        max_steps=2,
    )

    assert handler(1) == {"eval": False, "reason": "none"}
    assert handler(2) == {"eval": True, "reason": "max_step"}


if __name__ == "__main__":
    test_zero_steps_per_epoch_does_not_divide_by_zero()
