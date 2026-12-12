#!/usr/bin/env python3
"""Two buttons. A press sets the joint position command to that pose immediately."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import rclpy
from a_l1_msgs.msg import Al1JointCommand
from rclpy.node import Node

POSES = {
    "remembered": [
        0.01201629638671875,
        0.5693902969360352,
        -0.7696266174316406,
        -0.03855323791503906,
        0.0811335563659668,
        -0.0027619361877441405,
    ],
    "current": [-0.0437, 1.2873, -1.3537, -0.0006, 0.0036, 0.0002],
}
LABELS = {"remembered": "记住的构型", "current": "当前位置"}
KP = [60.0, 60.0, 60.0, 2.5, 2.5, 2.5]
KD = [2.2, 2.2, 2.2, 0.45, 0.45, 0.45]
HOST = "127.0.0.1"
PORT = 31001

PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>双构型切换</title>
<style>
  body { margin: 0; min-height: 100vh; display: flex; background: #101412; color: #e7f2ec;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", sans-serif; }
  button { flex: 1; border: 0; color: inherit; font: inherit; cursor: pointer; }
  button + button { border-left: 2px solid #101412; }
  #remembered { background: #3a2a14; }
  #current { background: #14283a; }
  button.active { outline: 8px solid #3ddc97; outline-offset: -16px; }
  .name { display: block; font-size: 42px; font-weight: 650; }
  .pose { display: block; margin-top: 16px; font-size: 14px; opacity: 0.75; }
</style>
</head>
<body>
<button id="remembered" type="button">
  <span class="name">记住的构型</span>
  <span class="pose"></span>
</button>
<button id="current" type="button">
  <span class="name">当前位置</span>
  <span class="pose"></span>
</button>
<script>
const poses = %s;
for (const name of Object.keys(poses)) {
  document.querySelector("#" + name + " .pose").textContent = poses[name].map(
    (value) => value.toFixed(3)).join("  ");
  document.getElementById(name).onclick = () => fetch("/pose/" + name, {method: "POST"});
}
async function refresh() {
  const status = await (await fetch("/status")).json();
  for (const name of Object.keys(poses)) {
    document.getElementById(name).classList.toggle("active", status.active === name);
  }
}
setInterval(refresh, 200);
refresh();
</script>
</body>
</html>
""" % json.dumps(POSES)


class PoseSwitch(Node):
    def __init__(self):
        super().__init__("instant_two_pose_switch")
        self.publisher = self.create_publisher(Al1JointCommand, "/a_l1/joint_command", 10)
        self._lock = threading.Lock()
        self.selected = None
        self.create_timer(0.01, self.publish_command)

    def select(self, name):
        with self._lock:
            self.selected = name
        return self.status()

    def status(self):
        with self._lock:
            name = self.selected
        if name is None:
            return {"active": None, "label": None, "q_des": None}
        return {"active": name, "label": LABELS[name], "q_des": POSES[name]}

    def publish_command(self):
        with self._lock:
            name = self.selected
        if name is None:
            return
        target = POSES[name]
        command = Al1JointCommand()
        command.header.stamp = self.get_clock().now().to_msg()
        for joint in range(6):
            command.q_des[joint] = target[joint]
            command.dq_des[joint] = 0.0
            command.kp[joint] = KP[joint]
            command.kd[joint] = KD[joint]
            command.tau_ff[joint] = 0.0
        self.publisher.publish(command)


class Handler(BaseHTTPRequestHandler):
    node = None

    def log_message(self, fmt, *args):
        print(f"HTTP {fmt % args}", flush=True)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif path == "/status":
            self._send(200, json.dumps(self.node.status()), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        name = urlparse(self.path).path.removeprefix("/pose/")
        if name in POSES:
            self._send(200, json.dumps(self.node.select(name)), "application/json")
            return
        self._send(404, "not found", "text/plain")

    def _send(self, code, body, content_type):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def main():
    rclpy.init()
    node = PoseSwitch()
    Handler.node = node
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"PAGE_URL http://{HOST}:{PORT}/", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
