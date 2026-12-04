#!/usr/bin/env python3
"""Replay the Capra policy against live RGB-D observations in Habitat-Sim."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import resource
import select
import subprocess
from time import perf_counter

import numpy as np


WIDTH = 720
HEIGHT = 640
HFOV = 110
CAMERA_HEIGHT = 0.88
FORWARD_METERS = 0.25
TURN_DEGREES = 15
WAYPOINT_STEPS = 10
TURN_STEPS = 12
ARROW_ACTIONS = {"↑": "move_forward", "←": "turn_left", "→": "turn_right"}


def unproject_depth(depth, u, v):
    """Map a Z-depth sample to Habitat camera coordinates, with -Z forward."""
    if depth.shape != (HEIGHT, WIDTH) or not (0 <= u < WIDTH and 0 <= v < HEIGHT):
        raise ValueError("waypoint falls outside the 720×640 depth sensor")
    z = float(depth[v, u])
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError("waypoint has no valid depth sample")
    focal = WIDTH / (2 * math.tan(math.radians(HFOV / 2)))
    return np.array([(u + 0.5 - WIDTH / 2) * z / focal,
                     (HEIGHT / 2 - v - 0.5) * z / focal, -z])


def simulator_config(habitat, scene, seed, gpu_device=-1):
    import magnum

    config = habitat.SimulatorConfiguration()
    config.scene_id = str(scene)
    config.random_seed = seed
    config.gpu_device_id = gpu_device
    agent = habitat.agent.AgentConfiguration()
    specs = []
    for name in ("color", "depth"):
        spec = habitat.CameraSensorSpec()
        spec.uuid = name
        spec.sensor_type = getattr(habitat.SensorType, name.upper())
        spec.resolution = [HEIGHT, WIDTH]
        spec.position = magnum.Vector3(0, CAMERA_HEIGHT, 0)
        spec.hfov = magnum.Deg(HFOV)
        specs.append(spec)
    agent.sensor_specifications = specs
    agent.action_space = {
        name: habitat.agent.ActionSpec(name, habitat.agent.ActuationSpec(amount=amount))
        for name, amount in (("move_forward", FORWARD_METERS),
                             ("turn_left", TURN_DEGREES), ("turn_right", TURN_DEGREES))
    }
    return habitat.Configuration(config, [agent])


def turn_steps(current, desired):
    """Return discrete actions along the shortest signed heading change."""
    delta = (desired - current + 180) % 360 - 180
    count = min(TURN_STEPS, int(math.floor(abs(delta) / TURN_DEGREES + 0.5)))
    return ["turn_left" if delta > 0 else "turn_right"] * count


def heading_degrees(rotation):
    from habitat_sim.utils.common import quat_rotate_vector

    x, _, z = quat_rotate_vector(rotation, np.array([0.0, 0.0, -1.0]))
    return math.degrees(math.atan2(-x, -z))


def execute(habitat, sim, agent, action, obs):
    import magnum
    from habitat_sim.utils.common import quat_rotate_vector

    steps = []

    def step(name):
        agent.act(name)
        steps.append(name)

    if action["kind"] == "turn":
        for arrow in action["steps"][:TURN_STEPS]:
            step(ARROW_ACTIONS[arrow])
        return steps, None
    if action["kind"] != "waypoint":
        raise ValueError("expected a waypoint or discrete action")
    local = unproject_depth(obs["depth"], action["u"], action["v"])
    initial = agent.get_state()
    camera = initial.sensor_states["depth"]
    desired_heading = heading_degrees(initial.rotation) + action["yaw_left_degrees"]
    world = np.asarray(list(camera.position)) + quat_rotate_vector(camera.rotation, local)
    target = sim.pathfinder.snap_point(magnum.Vector3(*world))
    if not np.isfinite(target).all():
        raise ValueError("the predicted waypoint could not be snapped to the navmesh")
    follower = habitat.GreedyGeodesicFollower(
        sim.pathfinder, agent, goal_radius=FORWARD_METERS, forward_key="move_forward",
        left_key="turn_left", right_key="turn_right",
    )
    for _ in range(WAYPOINT_STEPS):
        name = follower.next_action_along(target)
        if name is None:
            break
        step(name)
    for name in turn_steps(heading_degrees(agent.get_state().rotation), desired_heading):
        step(name)
    return steps, [float(value) for value in target]


def policy_command(args):
    script = Path(__file__).with_name("certify_capra_navigation_v8.py")
    command = [str(args.policy_python), str(script), "--goal", args.goal, "--threads", str(args.threads)]
    for field in ("checkpoint", "encoder", "history_encoder", "decoder"):
        command.extend(("--" + field.replace("_", "-"), str(getattr(args, field))))
    if args.native_only:
        command.append("--native-only")
    return command


def invoke_policy(args, current, history, output):
    command = policy_command(args)
    command.extend(["--frame", str(current), "--output", str(output), "--history", *map(str, history)])
    with output.with_suffix(".log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240)
    if not output.is_file():
        raise RuntimeError(f"policy failed to produce {output}; see {output.with_suffix('.log')}")
    return result.returncode == 0, json.loads(output.read_text())


@contextmanager
def policy_runner(args):
    if args.cold_policy:
        yield lambda current, history, output: invoke_policy(args, current, history, output)
        return

    log_path = args.output / "policy-worker.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen([*policy_command(args), "--worker"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=log)

        def invoke(current, history, output):
            request = {"frame": str(current), "history": list(map(str, history)), "output": str(output)}
            try:
                process.stdin.write((json.dumps(request) + "\n").encode())
                process.stdin.flush()
            except BrokenPipeError as exc:
                raise RuntimeError(f"policy worker exited; see {log_path}") from exc
            if not select.select([process.stdout], [], [], 240)[0]:
                raise TimeoutError(f"policy worker did not respond; see {log_path}")
            reply = process.stdout.read(1)
            if reply not in {b"0", b"1"} or not output.is_file():
                raise RuntimeError(f"policy worker did not produce {output}; see {log_path}")
            return reply == b"1", json.loads(output.read_text())

        try:
            yield invoke
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()


def pose(agent):
    from habitat_sim.utils.common import quat_to_coeffs

    state = agent.get_state()
    return {"position": [float(value) for value in state.position], "rotation_xyzw": quat_to_coeffs(state.rotation).tolist()}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as raw:
        for chunk in iter(lambda: raw.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def goal_distance(habitat, sim, position, goal):
    path = habitat.ShortestPath()
    path.requested_start = position
    path.requested_end = goal
    if not sim.pathfinder.find_path(path):
        return None
    return float(path.geodesic_distance)


def rollout(args):
    import habitat_sim as habitat
    import magnum
    from habitat_sim.utils.common import quat_from_angle_axis
    from PIL import Image

    started_rollout = perf_counter()
    args.output.mkdir()
    sim = habitat.Simulator(simulator_config(habitat, args.scene, args.seed, args.gpu_device))
    try:
        start = magnum.Vector3(*args.position)
        if not sim.pathfinder.is_loaded or not sim.pathfinder.is_navigable(start):
            raise ValueError("start position must be on the loaded scene navmesh")
        target_position = None if args.goal_position is None else magnum.Vector3(*args.goal_position)
        if target_position is not None and not sim.pathfinder.is_navigable(target_position):
            raise ValueError("goal position must be on the loaded scene navmesh")
        distance_before = (
            None if target_position is None else goal_distance(habitat, sim, start, target_position)
        )
        agent = sim.initialize_agent(0)
        state = habitat.AgentState()
        state.position = start
        state.rotation = quat_from_angle_axis(math.radians(args.yaw), np.array([0, 1, 0]))
        agent.set_state(state)
        obs = sim.get_sensor_observations()
        episode = []
        history = []
        reason = "query_budget"
        changed_between_queries = False
        previous_rgb = None
        with policy_runner(args) as invoke:
            for index in range(args.queries):
                current = args.output / f"rgb-{index:02d}.png"
                Image.fromarray(obs["color"][..., :3]).save(current)
                rgb_hash = sha256_file(current)
                rendered_from_action = previous_rgb is not None and bool(episode[-1].get("actions"))
                changed_between_queries |= rendered_from_action and rgb_hash != previous_rgb
                previous_rgb = rgb_hash
                started = perf_counter()
                ok, report = invoke(current, history, args.output / f"policy-{index:02d}.json")
                policy_seconds = perf_counter() - started
                if report["frame_sha256"] != rgb_hash:
                    raise ValueError("policy did not evaluate the rendered observation")
                record = {"rgb_sha256": rgb_hash, "pose_before": pose(agent),
                          "prediction": report["cke"], "history_frames": len(report["history"]),
                          "history_cache_hits": report["history_cache_hits"],
                          "policy_wall_seconds": policy_seconds}
                if not args.native_only:
                    record.update(exact_generation=report["exact_generation"],
                                  prefill_pass=report["prefill_pass"],
                                  prefill_logit_max_abs=report["prefill_logit_max_abs"])
                episode.append(record)
                if not ok:
                    reason = "policy_failed" if args.native_only else "policy_parity_failed"
                    break
                action = report["cke"]["action"]
                if action["kind"] == "stop":
                    reason = "policy_stop"
                    break
                try:
                    steps, target = execute(habitat, sim, agent, action, obs)
                    if steps:
                        obs = sim.get_sensor_observations()
                except (ValueError, habitat.errors.GreedyFollowerError) as err:
                    reason = "controller_rejected"
                    record["controller_error"] = str(err)
                    break
                record.update(actions=steps, snapped_target=target, pose_after=pose(agent))
                history.append(current)
        passed = changed_between_queries and reason in {"query_budget", "policy_stop"}
        distance_after = (
            None if target_position is None else
            goal_distance(habitat, sim, agent.get_state().position, target_position)
        )
        navmesh = args.scene.with_suffix(".navmesh")
        return {
            "kind": "closed_loop_simulator_smoke",
            "pytorch_comparison": "NOT_RUN" if args.native_only else "PER_QUERY",
            "policy_process": "per_query" if args.cold_policy else "persistent",
            "scene": args.scene.name, "scene_sha256": sha256_file(args.scene),
            "navmesh_sha256": sha256_file(navmesh) if navmesh.is_file() else None,
            "habitat_version": habitat.__version__, "seed": args.seed, "goal": args.goal,
            "goal_position": args.goal_position, "final_pose": pose(agent),
            "goal_geodesic_meters_before": distance_before, "goal_geodesic_meters_after": distance_after,
            "start_position": args.position, "start_yaw_left_degrees": args.yaw,
            "queries": episode, "rgb_changed_between_queries": changed_between_queries,
            "rollout_wall_seconds": perf_counter() - started_rollout,
            "policy_peak_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "end_reason": reason, "status": "PASS" if passed else "FAIL",
        }
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("policy-python", "checkpoint", "encoder", "history-encoder", "decoder", "scene", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--position", nargs=3, type=float, required=True)
    parser.add_argument("--yaw", type=float, default=0.0, help="start heading in degrees, positive left")
    parser.add_argument("--goal", required=True)
    parser.add_argument("--goal-position", nargs=3, type=float, help="optional navmesh point for measuring goal distance")
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--native-only", action="store_true", help="step the simulator with generated CKE inference alone")
    parser.add_argument("--cold-policy", action="store_true", help="start a fresh policy process per query for comparison")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-device", type=int, default=-1, help="Habitat CUDA device, or -1 for default EGL device")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.queries < 2 or args.threads < 1:
        parser.error("need at least two queries and one policy thread")
    report = rollout(args)
    data = json.dumps(report, indent=2) + "\n"
    (args.output / "rollout.json").write_text(data)
    print(data, end="")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
