#!/usr/bin/env python3
"""
Joint motion demo for Meca500 + suction tool in MuJoCo.

This script reuses the URDF->MJCF converter and drives revolute joints
with smooth sinusoidal targets so you can visually validate robot motion.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from test_mujoco_meca_suction import build_mjcf_from_urdf


def get_hinge_joint_info(model: mujoco.MjModel) -> list[dict]:
    infos: list[dict] = []
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        qadr = model.jnt_qposadr[jid]
        low, high = model.jnt_range[jid]
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low, high = -math.pi, math.pi
        infos.append(
            {
                "jid": jid,
                "name": name,
                "qadr": qadr,
                "low": float(low),
                "high": float(high),
            }
        )
    return infos


def make_targets(t: float, infos: list[dict], mode: str, speed: float, amp_scale: float) -> np.ndarray:
    targets = np.zeros(len(infos), dtype=np.float64)
    for i, info in enumerate(infos):
        low = info["low"]
        high = info["high"]
        center = 0.5 * (low + high)
        half = 0.5 * (high - low)
        amp = amp_scale * half

        if mode == "sweep":
            # One-joint-at-a-time sweep.
            phase = speed * t - i * math.pi / 2.0
            wave = math.sin(phase)
            active = math.cos(speed * t - i * math.pi / 2.0) > 0.2
            targets[i] = center + (amp * wave if active else 0.0)
        else:
            # Smooth multi-joint wave.
            freq = speed * (0.25 + 0.10 * i)
            phase = i * (math.pi / 5.0)
            targets[i] = center + amp * math.sin(2.0 * math.pi * freq * t + phase)
    return targets


def run_demo(
    urdf_path: Path,
    mesh_source: str,
    mode: str,
    speed: float,
    amp_scale: float,
    duration: float,
    headless: bool,
    save_xml: Path,
) -> int:
    xml = build_mjcf_from_urdf(urdf_path, mesh_source=mesh_source)
    save_xml.parent.mkdir(parents=True, exist_ok=True)
    save_xml.write_text(xml, encoding="utf-8")
    print(f"Generated MJCF: {save_xml}")

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    infos = get_hinge_joint_info(model)
    if not infos:
        raise RuntimeError("No revolute joints found in model.")

    print("Controlling joints:")
    for info in infos:
        print(f"- {info['name']}: range [{info['low']:.3f}, {info['high']:.3f}] rad")

    if model.nu < len(infos):
        raise RuntimeError(
            f"Actuator count too small (nu={model.nu}, joints={len(infos)})."
        )

    # Initialize near center of each joint range.
    for info in infos:
        data.qpos[info["qadr"]] = 0.5 * (info["low"] + info["high"])
    mujoco.mj_forward(model, data)

    if headless:
        steps = int(max(1.0, duration / model.opt.timestep))
        for k in range(steps):
            t = k * model.opt.timestep
            data.ctrl[: len(infos)] = make_targets(t, infos, mode, speed, amp_scale)
            mujoco.mj_step(model, data)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "suction_tcp")
        if tcp_id >= 0:
            tcp = data.site_xpos[tcp_id]
            print(f"suction_tcp world xyz: {tcp[0]:.6f} {tcp[1]:.6f} {tcp[2]:.6f}")
        print("Headless motion demo complete.")
        return 0

    try:
        import mujoco.viewer as viewer
    except Exception as e:
        raise RuntimeError(f"MuJoCo viewer unavailable: {e}") from e

    start = time.time()
    with viewer.launch_passive(model, data) as v:
        while v.is_running():
            t = time.time() - start
            if t > duration:
                break
            data.ctrl[: len(infos)] = make_targets(t, infos, mode, speed, amp_scale)
            mujoco.mj_step(model, data)
            v.sync()
            time.sleep(model.opt.timestep)

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "suction_tcp")
    if tcp_id >= 0:
        tcp = data.site_xpos[tcp_id]
        print(f"suction_tcp world xyz: {tcp[0]:.6f} {tcp[1]:.6f} {tcp[2]:.6f}")
    print("Viewer motion demo complete.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MuJoCo joint motion demo for Meca500 + suction tool.")
    parser.add_argument(
        "--urdf",
        default=r".\assets\robot_model\meca_suction_mujoco_visual.urdf",
        help="Input URDF path.",
    )
    parser.add_argument(
        "--mesh-source",
        choices=("visual", "collision"),
        default="visual",
        help="Prefer which URDF mesh source to render.",
    )
    parser.add_argument(
        "--mode",
        choices=("wave", "sweep"),
        default="wave",
        help="Motion style.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.6,
        help="Motion speed factor.",
    )
    parser.add_argument(
        "--amp-scale",
        type=float,
        default=0.35,
        help="Amplitude fraction of each joint half-range (0~1).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Demo duration in seconds.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument(
        "--save-xml",
        default=r".\assets\robot_model\_debug_meca_suction_motion.xml",
        help="Where to save generated MJCF XML.",
    )
    args = parser.parse_args()

    urdf_path = Path(args.urdf).resolve()
    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")

    return run_demo(
        urdf_path=urdf_path,
        mesh_source=args.mesh_source,
        mode=args.mode,
        speed=args.speed,
        amp_scale=args.amp_scale,
        duration=args.duration,
        headless=args.headless,
        save_xml=Path(args.save_xml).resolve(),
    )


if __name__ == "__main__":
    raise SystemExit(main())

