"""MuJoCo body for the speaker.

A small cylindrical speaker with:
  * a 16-LED ring whose colour/animation follows the conversation state,
  * a woofer cone on a slide joint, driven by the reply's loudness envelope,
  * a top plate on a hinge that tilts toward the user when it starts listening
    and settles back when idle (a physical "I heard you").

It subscribes to /ws/body on the speaker server. Run:

    uv run --extra sim mjpython -m sim.speaker_body          # macOS (viewer needs mjpython)
    uv run --extra sim python -m sim.speaker_body            # Linux
    uv run --extra sim python -m sim.speaker_body --headless # no window: logs state + joint positions
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import threading
import time

import mujoco
import numpy as np

N_LEDS = 16
COLORS = {
    "idle": (0.25, 0.28, 0.35), "listening": (0.3, 0.65, 1.0), "thinking": (0.65, 0.45, 1.0),
    "tool": (1.0, 0.75, 0.25), "speaking": (0.35, 0.86, 0.6), "offline": (1.0, 0.27, 0.27),
}


def build_xml() -> str:
    leds = []
    for i in range(N_LEDS):
        a = 2 * math.pi * i / N_LEDS
        leds.append(f'<geom name="led{i}" type="sphere" size="0.006" pos="{0.062*math.cos(a):.4f} {0.062*math.sin(a):.4f} 0.004" '
                    f'rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0"/>')
    return f"""
<mujoco model="duplex_speaker">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6"/><global offwidth="960" offheight="720"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.12 0.13 0.16" rgb2="0.16 0.17 0.2" width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
    <material name="fabric" rgba="0.17 0.18 0.22 1" specular="0.05"/>
    <material name="metal" rgba="0.55 0.57 0.62 1" specular="0.6" shininess="0.6"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 0.8" dir="-0.3 0.4 -0.8"/>
    <geom type="plane" size="1 1 0.01" material="floor"/>
    <body name="speaker" pos="0 0 0.09">
      <geom name="shell" type="cylinder" size="0.075 0.09" material="fabric" mass="0.8"/>
      <body name="cone" pos="0.0 -0.074 0.0" euler="90 0 0">
        <joint name="cone_slide" type="slide" axis="0 0 1" range="-0.006 0.006" damping="0.6" stiffness="40"/>
        <geom type="cylinder" size="0.035 0.004" rgba="0.08 0.08 0.09 1" mass="0.02" contype="0" conaffinity="0"/>
        <geom type="sphere" size="0.012" pos="0 0 0.004" material="metal" mass="0.005" contype="0" conaffinity="0"/>
      </body>
      <body name="top" pos="0 0 0.09">
        <joint name="top_tilt" type="hinge" axis="1 0 0" range="-12 12" damping="0.3" stiffness="0.5"/>
        <geom type="cylinder" size="0.074 0.006" pos="0 0 0.006" material="metal" mass="0.1" contype="0" conaffinity="0"/>
        <body name="ring" pos="0 0 0.012">
          {''.join(leds)}
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="cone_act" joint="cone_slide" kp="80" ctrlrange="-0.006 0.006"/>
    <position name="tilt_act" joint="top_tilt" kp="25" ctrlrange="-0.21 0.21"/>
  </actuator>
</mujoco>"""


class BodyState:
    """Shared between the websocket thread and the physics loop."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = "offline"
        self.state_since = time.time()
        self.envelope: list[float] = []
        self.env_t0 = 0.0
        self.hop = 0.05

    def apply(self, msg: dict):
        with self.lock:
            if msg["type"] == "state":
                if msg["state"] != self.state:
                    self.state, self.state_since = msg["state"], time.time()
            elif msg["type"] == "speak":
                now = time.time()
                # queue after whatever is still playing
                left = max(0.0, self.env_t0 + len(self.envelope) * self.hop - now)
                if left > 0:
                    self.envelope = self.envelope[int((now - self.env_t0) / self.hop):] + msg["envelope"]
                else:
                    self.envelope = list(msg["envelope"])
                self.env_t0, self.hop = now, msg.get("hop_ms", 50) / 1000
            elif msg["type"] == "stop":
                self.envelope = []

    def level(self, now) -> float:
        with self.lock:
            i = int((now - self.env_t0) / self.hop)
            return self.envelope[i] if 0 <= i < len(self.envelope) else 0.0


def ws_thread(url: str, bs: BodyState):
    import websockets

    async def loop():
        while True:
            try:
                async with websockets.connect(url) as ws:
                    async for raw in ws:
                        bs.apply(json.loads(raw))
            except Exception:
                bs.apply({"type": "state", "state": "offline"})
                await asyncio.sleep(1.0)

    asyncio.run(loop())


def update(model, data, bs: BodyState, led_ids, t):
    with bs.lock:
        state, since = bs.state, bs.state_since
    lvl = bs.level(t)
    r, g, b = COLORS.get(state, COLORS["idle"])
    for i, gid in enumerate(led_ids):
        if state == "listening":
            k = 0.9
        elif state in ("thinking", "tool"):
            speed = 6 if state == "thinking" else 3
            k = 0.15 + 0.85 * max(0.0, math.cos(2 * math.pi * i / N_LEDS - t * speed))
        elif state == "speaking":
            k = 0.35 + 0.65 * min(1.0, lvl * 1.5)
        elif state == "offline":
            k = 0.9 if int(t * 2) % 2 == 0 else 0.15
        else:
            k = 0.25
        model.geom_rgba[gid] = (r * k, g * k, b * k, 1.0)
    # woofer follows the speech envelope (plus a little 120 Hz-ish jitter so it reads as sound)
    data.ctrl[0] = 0.004 * lvl * math.sin(t * 2 * math.pi * 9) if state == "speaking" else 0.0
    # top plate leans toward the user while listening, small nod when a reply starts
    if state == "listening":
        data.ctrl[1] = 0.15
    elif state == "speaking" and t - since < 0.4:
        data.ctrl[1] = -0.08
    else:
        data.ctrl[1] = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="ws://127.0.0.1:8765/ws/body")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=0, help="headless: stop after N seconds (0 = forever)")
    a = ap.parse_args()

    model = mujoco.MjModel.from_xml_string(build_xml())
    data = mujoco.MjData(model)
    led_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"led{i}") for i in range(N_LEDS)]
    bs = BodyState()
    threading.Thread(target=ws_thread, args=(a.server, bs), daemon=True).start()

    if a.headless:
        t0 = last = time.time()
        while not a.seconds or time.time() - t0 < a.seconds:
            now = time.time()
            update(model, data, bs, led_ids, now)
            mujoco.mj_step(model, data)
            if now - last > 0.5:
                last = now
                print(f"state={bs.state:9s} level={bs.level(now):.2f} cone={data.qpos[0]*1000:+.2f}mm "
                      f"tilt={math.degrees(data.qpos[1]):+.1f}deg", flush=True)
            time.sleep(max(0, model.opt.timestep - (time.time() - now)))
        return

    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 0.55, -22, 120
        v.cam.lookat[:] = (0, 0, 0.12)
        while v.is_running():
            step_start = time.time()
            update(model, data, bs, led_ids, step_start)
            mujoco.mj_step(model, data)
            v.sync()
            time.sleep(max(0, model.opt.timestep - (time.time() - step_start)))


if __name__ == "__main__":
    main()
