import surface.backends.hardware.touch_check as touch_check


def test_hover_offset_and_spread():
    touch_check._self_check()


def test_field_and_extrinsics_default_to_v4_october():
    args = touch_check.build_parser().parse_args(["--dry-run"])
    assert args.field == touch_check.FIELD
    assert args.extrinsics == touch_check.OCTOBER
    assert "stringer_v4_fixb" in str(args.field)
    assert args.extrinsics.name == "layup_workcell_extrinsics.yaml"
