"""Calibration viewer. Port 8083.

Modes record, verify, manual, and ICP. Does not command the robot.
The three mold_calib viewers stay on their old ports.
"""

from __future__ import annotations

PORT = 8083


def record(server) -> None:
    server.add_markdown(
        "Record touches on the gray surface. Stay off the orange edges and off the flanges. "
        "Click Record touch while the tool is in contact. This does not move the arm."
    )
    server.add_markdown("Waiting for TCP.")
    server.add_button("Record touch")
    server.add_button("Undo last")
    server.add_frame("/fixture")
    server.add_mesh_trimesh("/mold")
    server.add_line_segments("/edge")
    server.add_frame("/tcp")
    server.add_icosphere("/foot")
    server.add_icosphere("/touches/{i}")


def verify(server) -> None:
    server.add_checkbox("Show rigid translation arrow", initial_value=False)
    server.add_markdown("Waiting for TCP.")
    server.add_slider("fixture x mm", min=-100.0, max=100.0, step=0.5, initial_value=0.0)
    server.add_slider("fixture y mm", min=-100.0, max=100.0, step=0.5, initial_value=0.0)
    server.add_slider("fixture z mm", min=-100.0, max=100.0, step=0.5, initial_value=0.0)
    server.add_slider("fixture yaw deg", min=-45.0, max=45.0, step=0.5, initial_value=0.0)
    server.add_button("Save nudged extrinsics")
    server.add_markdown("Recorded touches: none loaded.")
    server.add_frame("/fixture")
    server.add_mesh_trimesh("/mold")
    server.add_frame("/tcp")
    server.add_frame("/left_tcp")
    server.add_icosphere("/foot")
    server.add_line_segments("/normal")
    server.add_line_segments("/to_target")
    server.add_point_cloud("/tcp_trail")
    server.add_line_segments("/target_normals")
    server.add_icosphere("/next")
    server.add_icosphere("/recorded/{i}")
    server.add_label("/recorded/{i}/label")
    server.add_icosphere("/touches/{i}")
    server.add_label("/touches/{i}/label")


def manual(server) -> None:
    server.add_markdown(
        "Sliders move the scan mesh against recorded touches: x/y/z mm and roll/pitch/yaw. "
        "This does not move the arm."
    )
    server.add_slider("x mm", min=-60.0, max=60.0, step=0.5, initial_value=0.0)
    server.add_slider("y mm", min=-60.0, max=60.0, step=0.5, initial_value=0.0)
    server.add_slider("z mm", min=-60.0, max=60.0, step=0.5, initial_value=0.0)
    server.add_slider("roll deg", min=-15.0, max=15.0, step=0.1, initial_value=0.0)
    server.add_slider("pitch deg", min=-15.0, max=15.0, step=0.1, initial_value=0.0)
    server.add_slider("yaw deg", min=-15.0, max=15.0, step=0.1, initial_value=0.0)
    server.add_markdown("RMS")
    server.add_button("Save manual yaml")
    server.add_frame("/fixture")
    server.add_mesh_trimesh("/mesh")
    server.add_icosphere("/touch/{i}")
    server.add_label("/touch/{i}/label")


def icp(server) -> None:
    server.add_mesh_trimesh("/mesh")
    server.add_icosphere("/touch/{i}")
    server.add_label("/touch/{i}/label")
    server.add_frame("/fixture")


def main() -> None:
    import viser

    server = viser.ViserServer(host="127.0.0.1", port=PORT)
    record(server)
    verify(server)
    manual(server)
    icp(server)
    print(f"calibration viewer http://127.0.0.1:{PORT}")
    while True:
        pass


if __name__ == "__main__":
    main()
