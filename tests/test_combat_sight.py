from runtime.combat_sight_stock import UNIT, bottom_comparison, top_comparison


def test_negative_upper_bound_uses_truncated_quotient():
    denominator = 3 * UNIT // 4
    assert top_comparison(-2, denominator, -2) < 0
    assert top_comparison(-3, denominator, -2) >= 0


def test_signed_aperture_can_tighten_across_zero():
    denominator = 3 * UNIT // 4
    assert top_comparison(-1, denominator, 0) >= 0
    assert bottom_comparison(0, denominator, -1) >= 0
    assert bottom_comparison(-1, denominator, -1) < 0
