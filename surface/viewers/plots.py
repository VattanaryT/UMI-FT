"""Offline figures. Not a server.

The old plot scripts stay. These functions are the consolidated layouts.
"""

from __future__ import annotations


def open_loop_vs_expert_3d():
    import plotly.graph_objects as go

    fig = go.Figure()
    for name in (
        "expert nominal",
        "policy nominal",
        "expert virtual",
        "policy virtual",
        "query starts",
        "action arrows (nominal)",
        "action arrows (virtual)",
    ):
        fig.add_trace(go.Scatter3d(name=name))
    for name in ("expert nominal tip", "policy nominal tip", "expert virtual tip", "policy virtual tip"):
        fig.add_trace(go.Scatter3d(name=name))
        fig.add_trace(go.Scatter3d(name=name))
        fig.add_trace(go.Scatter3d(name=name))
    fig.update_layout(scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)"))
    return fig


def mold_aware_overlay_3d():
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(name="mold", mode="markers"))
    fig.add_trace(go.Scatter3d(name="{run} {args.target}"))
    fig.add_trace(go.Scatter3d(name="expert tool (fb)"))
    fig.add_trace(go.Scatter3d(name="expert {args.target}"))
    fig.update_layout(scene=dict(xaxis_title="x [mm]", yaxis_title="y [mm]", zaxis_title="z [mm]"))
    return fig


def scanner_fixb_posttrain():
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    plt.subplots(3, 4)
    curv = plt.figure().add_subplot(1, 1, 1)
    curv.set_xlabel("|curvature| (1/m), mean(|k1|,|k2|)")
    curv.set_ylabel("SD err first step (mm)")
    curv.set_title("r3: SD error vs local curvature")
    curv.scatter()
    curv.plot(label="binned mean")
    loss = plt.figure().add_subplot(1, 1, 1)
    loss.set_xlabel("epoch")
    loss.set_ylabel("loss")
    loss.plot(label="train")
    loss.plot(label="val")
    fig = make_subplots(
        rows=1,
        cols=1,
        specs=[[{"type": "scatter3d"}]],
        subplot_titles=["episode: predicted vs expert"],
    )
    for name in ("expert", "r1_world_world", "r2_world_fixb", "r3_surface_fixb", "r4_world_fixb_tilt", "mold"):
        fig.add_trace(go.Scatter3d(name=name), row=1, col=1)
    return fig


def r4_delta_r():
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    scene = go.Figure()
    scene.add_trace(go.Scatter3d(name="mold"))
    scene.add_trace(go.Scatter3d(name="path"))
    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}] for _ in range(3)],
        subplot_titles=["path", "tilt / twist", "path", "tilt / twist", "path", "tilt / twist"],
        horizontal_spacing=0.06,
        vertical_spacing=0.06,
    )
    fig.update_xaxes(title_text="time (s)", row=1, col=1)
    fig.update_yaxes(title_text="deg", row=1, col=1)
    for name in ("path", "field jump", "masked ΔR", "tilt", "twist", "jump"):
        fig.add_trace(go.Scatter(name=name), row=1, col=1)
    full = plt.figure().add_subplot(2, 2, 1, projection="3d")
    full.set_title("full path, color = tilt vs −n")
    zoom = plt.figure().add_subplot(2, 2, 2, projection="3d")
    zoom.set_title(
        "zoom, triads every 10 steps\nfield t1/t2/n = red/green/blue; tool = orange/purple/black"
    )
    series = plt.figure().add_subplot(2, 1, 2)
    series.set_xlabel("time (s)")
    series.set_ylabel("deg")
    series.plot(label="tilt vs −n (deg)")
    series.plot(label="twist about n (deg)")
    series.scatter(label="field jump")
    return fig


def inference_episode():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=4,
        shared_xaxes=False,
        vertical_spacing=0.1,
        horizontal_spacing=0.035,
        column_widths=[0.17, 0.17, 0.17, 0.49],
        row_heights=[0.46, 0.54],
        specs=[
            [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}, {"type": "scene"}],
            [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
        ],
        subplot_titles=[
            "Policy RGB",
            "Policy depth",
            "Center camera",
            "3D trajectory",
            "Pose (m)",
            "Force (N)",
            "Stiffness (N/m)",
            "Torque (Nm)",
        ],
    )
    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    fig.update_yaxes(title_text="m", row=2, col=1)
    fig.update_yaxes(title_text="N", row=2, col=2)
    fig.update_yaxes(title_text="N/m", row=2, col=3)
    fig.update_yaxes(title_text="Nm", row=2, col=4)
    for name in ("rgb", "depth", "center", "nominal 3d", "virtual 3d", "feedback 3d"):
        fig.add_trace(go.Scatter(name=name), row=1, col=1)
    return fig


def rollout_quick():
    import matplotlib.pyplot as plt

    fig = plt.figure()
    force = fig.add_subplot(2, 2, 1)
    force.set_xlabel("time s")
    force.set_ylabel("force N")
    force.plot()
    dn = fig.add_subplot(2, 2, 2)
    dn.set_xlabel("time s")
    dn.set_ylabel("commanded δn mm")
    dn.plot()
    speed = fig.add_subplot(2, 2, 3)
    speed.set_xlabel("time s")
    speed.set_ylabel("m/s")
    speed.plot(label="v1")
    speed.plot(label="v2")
    foot = fig.add_subplot(2, 2, 4, projection="3d")
    foot.set_title("foot")
    foot.scatter()
    foot.plot()
    return fig
