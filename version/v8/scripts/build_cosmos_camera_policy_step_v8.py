"""Connect the generated camera encoder and one joint Cosmos model evaluation."""

from version.v8.scripts.build_cosmos_action_velocity_v8 import build_circuit as joint_velocity
from version.v8.scripts.build_cosmos_camera_observation_v8 import build_circuit as camera_observation
from version.v8.scripts.build_cosmos_und_prefix_v8 import build_circuit as prefix_loop


def build_circuit(layers, action_rows, noisy_rows, *, height, width, model_width=2048,
                  camera_frames=1, base_channels=160, latent_channels=48, patch=2, **geometry):
    camera, camera_config, camera_schema = camera_observation(
        camera_frames, height, width, base_channels=base_channels, latent_channels=latent_channels,
        model_width=model_width, patch=patch,
    )
    clean_rows, _ = camera["activation_buffers"]["vision_prefix"]["shape"]
    joint, config, schema = joint_velocity(
        layers, action_rows, width=model_width, vision=(clean_rows, noisy_rows, latent_channels * patch * patch),
        **geometry,
    )

    return bind_camera(camera, camera_config, camera_schema, joint, config, schema, "cosmos_camera_policy_step")


def build_policy_loop(layers, action_rows, noisy_rows, steps, shift, *, observation_rows, vocabulary,
                      height, width, model_width=2048, camera_frames=1, base_channels=160,
                      latent_channels=48, patch=2, **geometry):
    """Run a bounded policy replay with caller-supplied text IDs, geometry and initial noise."""
    camera, camera_config, camera_schema = camera_observation(
        camera_frames, height, width, base_channels=base_channels, latent_channels=latent_channels,
        model_width=model_width, patch=patch,
    )
    clean_rows, _ = camera["activation_buffers"]["vision_prefix"]["shape"]
    joint, config, schema, times = prefix_loop(
        layers, observation_rows, action_rows, steps, shift, width=model_width, vocabulary=vocabulary,
        vision=(clean_rows, noisy_rows, latent_channels * patch * patch), **geometry,
    )
    bound = bind_camera(camera, camera_config, camera_schema, joint, config, schema, "cosmos_camera_policy_loop")
    return (*bound, times)


def bind_camera(camera, camera_config, camera_schema, joint, config, schema, entry):
    def scoped(ref):
        if ref.startswith("external:"):
            return "external:camera." + ref.removeprefix("external:")
        return "camera." + ref

    for name, declaration in camera_schema.items():
        if name in schema and declaration != schema[name]:
            raise ValueError(f"camera and joint velocity disagree on {name}")
        schema[name] = declaration
    buffers = joint["activation_buffers"]
    dtypes = config["activation_buffer_dtypes"]
    del buffers["clean_vision"], dtypes["clean_vision"]
    for name, spec in camera["activation_buffers"].items():
        buffers[scoped(name)] = spec
        dtypes[scoped(name)] = camera_config["activation_buffer_dtypes"][name]
    camera_ops = camera["block_types"]["block"]["body"]["ops"]
    for op in camera_ops:
        op["id"] = scoped(op["id"])
        slots = op["graph_slots"]
        for role in ("inputs", "outputs"):
            slots[role] = {port: scoped(ref) for port, ref in slots[role].items()}
    body = joint["block_types"]["block"]["body"]
    for op in body["ops"]:
        inputs = op["graph_slots"]["inputs"]
        for port, ref in inputs.items():
            if ref == "external:clean_vision":
                inputs[port] = "camera.vision_prefix"
    body["ops"][:0] = camera_ops
    joint["activation_bindings"] = {name: name for name in buffers}
    joint["name"] = entry
    joint["native_entry"]["function"] = "ck_" + entry
    return joint, config, schema
