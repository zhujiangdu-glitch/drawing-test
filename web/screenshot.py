"""Headless-Chrome screenshots of the UI via CDP.  usage: python web/screenshot.py <job_id> <step_index> <out_prefix>"""
import base64, json, subprocess, sys, time, urllib.request
import websocket

job, step, prefix = sys.argv[1], int(sys.argv[2]), sys.argv[3]
port = 9333
proc = subprocess.Popen(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                         f"--remote-debugging-port={port}", "--window-size=1600,1100", "about:blank"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(50):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
            page = [t for t in tabs if t["type"] == "page"][0]
            break
        except Exception:
            time.sleep(0.2)
    ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=30)
    n = [0]
    def call(method, **params):
        n[0] += 1
        ws.send(json.dumps(dict(id=n[0], method=method, params=params)))
        while True:
            m = json.loads(ws.recv())
            if m.get("id") == n[0]:
                return m.get("result", {})
    def ev(expr):
        return call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True).get("result", {}).get("value")
    def shot(path):
        r = call("Page.captureScreenshot", format="png")
        open(path, "wb").write(base64.b64decode(r["data"]))
    call("Page.enable")
    call("Runtime.enable")
    call("Page.addScriptToEvaluateOnNewDocument", source="window.__errs=[];window.addEventListener('error',e=>window.__errs.push(String(e.message)));")
    call("Emulation.setDeviceMetricsOverride", width=1600, height=1100, deviceScaleFactor=1, mobile=False)
    call("Page.navigate", url=f"http://127.0.0.1:8000/#{job}")
    time.sleep(4)
    ev(f"showStep({step}); document.querySelector('#stepCard').scrollIntoView();")
    time.sleep(1.5)
    shot(f"{prefix}_step.png")
    ev("(() => { const b = document.querySelectorAll('.vbox:not(.geom)')[0]; if (b) b.click(); })()")
    time.sleep(1.5)
    shot(f"{prefix}_views.png")
    print("steps:", ev("document.querySelectorAll('.step').length"),
          "| views:", ev("document.querySelectorAll('.view').length"), "| highlighted:", ev("document.querySelectorAll('.view.hl').length"),
          "| js errors:", ev("JSON.stringify(window.__errs)"))
finally:
    proc.terminate()
