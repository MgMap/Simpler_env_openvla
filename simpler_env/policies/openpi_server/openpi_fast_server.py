import numpy as np
from typing import Optional, Sequence
from transforms3d.euler import euler2axangle
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# import tensorflow as tf
from urllib.parse import urlparse
from openpi_client import websocket_client_policy as Web_socket_ClientPolicy
from PIL import Image
from openpi.models import model as openpi_model
class OpenPIServerInference:
    def __init__(
        self,
        server_url: str = "ws://localhost:8000",
        policy_setup: str = "widowx_bridge",
        image_size: int = 256,
        action_scale: float = 1.0,
    ):
        parsed_url = urlparse(server_url)
        host = parsed_url.hostname or "localhost"
        port = parsed_url.port or 8000
        self.policy = Web_socket_ClientPolicy.WebsocketClientPolicy(host=host, port=port)

        self.image_size = image_size
        self.action_scale = action_scale
        self.policy_setup = policy_setup

        self.task_description = None
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None
        self.sticky_gripper_num_repeat = 1 if policy_setup == "widowx_bridge" else 15

    

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        img = Image.fromarray(image)
        img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        return np.array(img, dtype=np.uint8)


    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

    def step(
        self, image: np.ndarray, task_description: Optional[str] = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        if task_description is not None and task_description != self.task_description:
            self.reset(task_description)

        assert image.dtype == np.uint8
        image = self._resize_image(image)
        import jax.numpy as jnp
        import jax
        obs = {
            "prompt": self.task_description,
            "observation/joint_position": np.zeros((7,), dtype=np.float32),
            "observation/gripper_position": np.zeros((1,), dtype=np.float32),
            "observation/exterior_image_1_left": image[None],
            "observation/wrist_image_left": image[None],
            'image_masks': {
                'base_0_rgb': jax.ShapeDtypeStruct((1,), jnp.bool_),
                'base_1_rgb': jax.ShapeDtypeStruct((1,), jnp.bool_),
                'wrist_0_rgb': jax.ShapeDtypeStruct((1,), jnp.bool_)
            }
        }
        obs_obj = openpi_model.Observation.from_dict(obs)
        obs_obj = openpi_model.preprocess_observation(None, obs_obj)
        response = self.policy.infer(obs_obj)

        raw_action = response["actions"]

        raw_action_dict = {
            "world_vector": np.array(raw_action[0, :3]),
            "rotation_delta": np.array(raw_action[0, 3:6]),
            "open_gripper": np.array(raw_action[0, 6:7]),
        }

        action = {}
        action["world_vector"] = raw_action_dict["world_vector"] * self.action_scale
        roll, pitch, yaw = raw_action_dict["rotation_delta"]
        axis, angle = euler2axangle(roll, pitch, yaw)
        action["rot_axangle"] = axis * angle * self.action_scale

        if self.policy_setup == "google_robot":
            current_gripper = raw_action_dict["open_gripper"]
            if self.previous_gripper_action is None:
                delta = np.array([0])
            else:
                delta = self.previous_gripper_action - current_gripper
            self.previous_gripper_action = current_gripper

            if abs(delta) > 0.5 and not self.sticky_action_is_on:
                self.sticky_action_is_on = True
                self.sticky_gripper_action = delta

            if self.sticky_action_is_on:
                self.gripper_action_repeat += 1
                delta = self.sticky_gripper_action

            if self.gripper_action_repeat >= self.sticky_gripper_num_repeat:
                self.sticky_action_is_on = False
                self.gripper_action_repeat = 0
                self.sticky_gripper_action = 0.0

            action["gripper"] = delta
        elif self.policy_setup == "widowx_bridge":
            action["gripper"] = 2.0 * (raw_action_dict["open_gripper"] > 0.5) - 1.0

        action["terminate_episode"] = np.array([0.0])
        return raw_action_dict, action

    def visualize_epoch(
        self, predicted_raw_actions: Sequence[np.ndarray], images: Sequence[np.ndarray], save_path: str
    ) -> None:
        import matplotlib.pyplot as plt

        ACTION_DIM_LABELS = ["x", "y", "z", "roll", "pitch", "yaw", "grasp"]
        images = [self._resize_image(img) for img in images]
        img_strip = np.concatenate(np.array(images[::3]), axis=1)

        layout = [["image"] * len(ACTION_DIM_LABELS), ACTION_DIM_LABELS]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(layout)
        fig.set_size_inches([45, 10])

        pred_actions = np.array([
            np.concatenate([a["world_vector"], a["rotation_delta"], a["open_gripper"]], axis=-1)
            for a in predicted_raw_actions
        ])
        for i, label in enumerate(ACTION_DIM_LABELS):
            axs[label].plot(pred_actions[:, i])
            axs[label].set_title(label)
            axs[label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time (subsampled)")
        plt.legend()
        plt.savefig(save_path)
