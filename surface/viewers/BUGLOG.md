# Viewer bugs

## Save nudged extrinsics overwrote blue_eye

Symptom. "Save nudged extrinsics" wrote
`layup_workcell_extrinsics_20261202_blue_eye.yaml` next to the loaded
extrinsics. It refused only when that path was the file already open.
Loading any other yaml and saving replaced blue_eye.

Cause. `mold_calib_viser.py` set the destination to that fixed name.
`PROTECTED_EXTRINSICS_NAMES` did not include it. `write_extrinsics_yaml`
opens the path with `"w"`.

Fix. The button writes
`layup_workcell_extrinsics_YYYYMMDD_HHMMSS.yaml` beside the loaded file.
An existing destination is refused. The blue_eye name is protected, so
it is not a legal target. The old file is unchanged.

Result. Not clicked in the viewer.
