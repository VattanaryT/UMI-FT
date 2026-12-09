"""Eval viewer. One port, 8771.

Source is open-loop, hardware rollout, or sim. Old viewers stay in place.
"""

from __future__ import annotations

PORT = 8771

page = """<!doctype html>
<html><body>
<select id="source">
<option>open-loop</option>
<option>hardware rollout</option>
<option>sim</option>
</select>
<button>6 steps</button><button>full chunk</button>
<button>all</button><button>crown</button><button>fillet</button><button>wall</button>
<button>foot + δn</button><button>virtual target</button><button>only selected</button>
<button>1</button><button>6</button><button>64</button>
<button>Play</button>
<select id="speed"><option>0.5x</option><option>1x</option><option>2x</option></select>
<button>rollout</button><button>play</button><button>scrub</button>
<button>demo</button><button>policy</button>
<button>force-colored path</button><button>tool normal</button>
<button>Run</button><button>Reload traces</button>
<input id="time" type="range">
<div id="ckptpath"></div>
<div id="view3d"></div>
<div id="plots"></div>
<div id="headingBar"></div>
<div id="headingPlots"></div>
<table id="summary"></table>
<div id="events"></div>
<figure id="view"></figure>
<figure id="foot"></figure>
<figure id="twist"></figure>
<figure id="dn"></figure>
<figure id="force"></figure>
<figure id="pipe"></figure>
<figure id="pipe3"></figure>
<img id="wrist">
<img id="center">
<figure id="path"></figure>
<figure id="gap"></figure>
<figure id="depth"></figure>
<figure id="stiff"></figure>
<figure id="angle"></figure>
<figure id="cmp-force"></figure>
<figure id="cmp-path"></figure>
<div id="c"></div>
<video></video>
<div id="v"></div>
<div id="scene-fixb" data-path="/mold/fixb"></div>
<div id="scene-thin" data-path="/mold/thin"></div>
<div id="chamfer" data-path="/chamfer"></div>
<div id="table" data-path="/table"></div>
<div id="arm" data-path="/arm/{i}"></div>
<div id="path-policy" data-path="/path/policy"></div>
<div id="path-demo" data-path="/path/demo"></div>
<div id="tool-normal" data-path="/tool_normal"></div>
<div id="closedloop-mold" data-path="/closedloop/mold"></div>
<div id="closedloop-demo" data-path="/closedloop/demo"></div>
<div id="closedloop-rollout" data-path="/closedloop/rollout"></div>
<div id="closedloop-tool" data-path="/closedloop/tool"></div>
<div id="closedloop-vt" data-path="/closedloop/virtual_target"></div>
<div id="closedloop-force" data-path="/closedloop/force"></div>
<figcaption>δn mm</figcaption>
<figcaption>clearance mm</figcaption>
<figcaption>|F·n| N</figcaption>
<script>
function axisLock(name) {}
axisLock("x");
axisLock("y");
axisLock("z");
const yOpen = ["", "r1rel"];
const layout = {
  xaxis: {title: "s"},
  yaxis: {title: "frame deg"},
  yaxis: {title: "ψ deg"},
  yaxis2: {title: "tilt deg"},
  yaxis3: {title: "geodesic deg"},
  yaxis: {title: yOpen},
  yaxis2: {title: "N"},
  yaxis3: {title: yOpen},
  yaxis4: {title: yOpen},
  yaxis5: {title: "stiff"},
  xaxis: {title: "x"},
  yaxis: {title: "y"},
  zaxis: {title: "z"},
  yaxis2: {title: "normalized"},
  xaxis: {title: "t (s)"}
};
</script>
</body></html>
"""


def lift_release():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=["δn mm", "clearance mm", "|F·n| N"],
    )
    fig.update_xaxes(title_text="t (s)", row=3, col=1)
    fig.add_trace(go.Scatter(name="δn mm"), row=1, col=1)
    fig.add_trace(go.Scatter(name="clearance mm"), row=2, col=1)
    fig.add_trace(go.Scatter(name="|F·n| N"), row=3, col=1)
    return fig


def main() -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    lift_release()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"eval viewer http://127.0.0.1:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
