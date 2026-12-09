"""Dataset viewer. Port 8770.

Modes r1rel, r4, r4vt, smooth, track, dof, track-clean, episode, and scrub.
The old pages stay in place. view_smooth_frame is not imported.
"""

from __future__ import annotations

PORT = 8770

page = """<!doctype html>
<html><body>
<button>r1rel</button><button>r4</button><button>r4vt</button>
<button>smooth</button><button>track</button><button>dof</button><button>track-clean</button>
<button>episode</button><button>scrub</button>
<button>side</button><button>top</button><button>end</button>
<button>virtual target</button><button>t265</button><button>t265 fixed</button>
<img id="wrist">
<div id="view3d"></div>
<div id="plots"></div>
<img id="center">
<div id="readout"></div>
<input id="time" type="range">
<figcaption>wrist D405</figcaption>
<figcaption>center</figcaption>
<figcaption>tool xyz (m)</figcaption>
<figcaption>path colored by speed</figcaption>
<figcaption>speed (m/s)</figcaption>
<figcaption>signed distance (m)</figcaption>
<figcaption>wrist force norm (N)</figcaption>
<figcaption>tag visible (1) vs T265 fill (0)</figcaption>
<div id="note"></div>
<div id="bar"></div>
<div id="bar2"></div>
<div id="wrap"></div>
<div id="scene"></div>
<div id="side"></div>
<div id="bottom"></div>
<div id="cell_r1"></div>
<div id="lab_r1"></div>
<div id="cell_fixb"></div>
<div id="lab_fixb_path"></div>
<div id="lab_fixb_vel"></div>
<div id="cell_tl"></div>
<div id="timeline"></div>
<div id="cell_st"></div>
<div id="strokes"></div>
<div id="cell_co"></div>
<div id="corr"></div>
<button>&lt;</button><button>&gt;</button><button>play</button>
<button>prev</button><button>next</button>
<button>stroke A</button><button>stroke B</button>
<select>
<option>0.5x</option><option>1x</option><option>2x</option><option>4x</option>
<option>right_base (viser)</option><option>fixture (dataset)</option>
<option>±75 mm</option><option>±150 mm</option><option>±300 mm</option><option>±600 mm</option>
</select>
<figcaption>r1 path</figcaption>
<figcaption>r2 path</figcaption>
<figcaption>r2 rates</figcaption>
<figcaption>timeline</figcaption>
<figcaption>two strokes</figcaption>
<figcaption>label vs n_z</figcaption>
<script>
function axisLock(name) {}
axisLock("x");
axisLock("y");
axisLock("z");
const yOct = ["v1, v2 (m/s)", "step in current TCP (m)"];
const nOct = ["n (m)", "step rotation (deg)"];
const layout = {
  yaxis: {title: yOct, domain: [0.70, 1]},
  yaxis2: {title: "N", domain: [0.36, 0.64]},
  yaxis3: {title: nOct, domain: [0, 0.30]},
  xaxis: {title: "x [mm]"},
  yaxis: {title: "y [mm]"},
  zaxis: {title: "z [mm]"},
  xaxis: {title: "k"},
  yaxis: {title: "mm"},
  yaxis: {title: "mm/s"},
  yaxis2: {title: "mm"},
  xaxis: {title: "t [s]"},
  yaxis2: {title: "psi"},
  xaxis: {title: "normalized stroke time"},
  xaxis: {title: "n_z"},
  yaxis: {title: "r1 Δz [mm]"},
  yaxis2: {title: "r2 v_t1 [mm/s]"}
};
</script>
</body></html>
"""


def episode_figure():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "scene"}], [{"type": "xy"}, {"type": "xy"}], [{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=[
            "tool xyz (m)",
            "path colored by speed",
            "speed (m/s)",
            "signed distance (m)",
            "wrist force norm (N)",
            "tag visible (1) vs T265 fill (0)",
        ],
        vertical_spacing=0.08,
        horizontal_spacing=0.08,
    )
    fig.add_trace(go.Scatter(name="x"), row=1, col=1)
    fig.add_trace(go.Scatter(name="y"), row=1, col=1)
    fig.add_trace(go.Scatter(name="z"), row=1, col=1)
    fig.add_trace(go.Scatter3d(name="speed", mode="markers"), row=1, col=2)
    fig.add_trace(go.Scatter3d(name="tag visible", mode="markers"), row=1, col=2)
    fig.add_trace(go.Scatter(name="speed"), row=2, col=1)
    fig.add_trace(go.Scatter(name="signed distance"), row=2, col=2)
    fig.add_trace(go.Scatter(name="force"), row=3, col=1)
    fig.add_trace(go.Scatter(name="tag", mode="markers"), row=3, col=2)
    fig.add_trace(go.Scatter(name="T265 fill", mode="markers"), row=3, col=2)
    return fig


def main() -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    episode_figure()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"dataset viewer http://127.0.0.1:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
