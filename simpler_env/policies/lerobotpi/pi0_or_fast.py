from typing import Optional, Sequence, List
import os
import matplotlib.pyplot as plt
import numpy as np
from transforms3d.euler import euler2axangle
from collections import deque
from PIL import Image
import torch
import cv2 as cv
from simpler_env.utils.action.action_ensemble import ActionEnsembler
from .geometry import quat2mat, mat2euler
import numpy as np
import torch
from lerobot.common.policies.pi0fast.modeling_pi0fast import PI0FASTPolicy

class LerobotPiFastInference:
    def __init__(
        self,
        saved_model_path: str = "pretrained/pi0",
        unnorm_key: Optional[str] = None,
        policy_setup: str = "widowx_bridge",
        exec_horizon: int = 4,
        image_size: list[int] = [224, 224],
        action_scale: float = 1.0,
        action_ensemble_temp: float = -0.8,
    ) -> None:
        # Force CUDA environment setup BEFORE any checks
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = str(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
        
        # Force reload torch CUDA context if needed
        import torch
        if hasattr(torch.cuda, '_initialized') and torch.cuda._initialized:
            torch.cuda._initialized = False
            torch.cuda.init()
        
        print("=== DEBUGGING DEVICE DETECTION ===")
        print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}")
        
        # Check PyTorch CUDA first
        print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
        print(f"PyTorch CUDA device count: {torch.cuda.device_count()}")
        
        # Set device and force PyTorch to use it
        if torch.cuda.is_available():
            gpu_idx = int(os.environ.get("GPU_IDX", 0))
            self.device = f"cuda:{gpu_idx}"
            
            # Force PyTorch to use this device
            torch.cuda.set_device(gpu_idx)
            
            print(f"Using GPU: {self.device}")
            print(f"Current CUDA device: {torch.cuda.current_device()}")
            
            # Test CUDA works before loading model
            test_tensor = torch.randn(10, 10, device=self.device)
            print(f"Test tensor created on: {test_tensor.device}")
            
        else:
            self.device = "cpu"
            print("CUDA not available, using CPU")
        
        if policy_setup == "widowx_bridge":
            unnorm_key = "bridge_orig/1.0.0" if unnorm_key is None else unnorm_key
            action_ensemble = True
            self.sticky_gripper_num_repeat = 1
            # EE pose in Bridge data was relative to a top-down pose, instead of robot base
            self.default_rot = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])  # https://github.com/rail-berkeley/bridge_data_robot/blob/b841131ecd512bafb303075bd8f8b677e0bf9f1f/widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py#L203
        elif policy_setup == "google_robot":
            unnorm_key = (
                "fractal20220817_data/0.1.0" if unnorm_key is None else unnorm_key
            )
            action_ensemble = True
            self.sticky_gripper_num_repeat = 10
        else:
            raise NotImplementedError(
                f"Policy setup {policy_setup} not supported for octo models. The other datasets can be found in the huggingface config.json file."
            )
        self.policy_setup = policy_setup
        self.unnorm_key = unnorm_key

        print(f"*** policy_setup: {policy_setup}, unnorm_key: {unnorm_key} ***")

        # Load PI0 model with explicit device handling
        try:
            print(f"Loading PI0 model from: {saved_model_path}")
            
            # Suppress LeRobot warnings temporarily
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                # Try loading with explicit device configuration
                if torch.cuda.is_available():
                    # Method 1: Try with device_map parameter
                    try:
                        self.vla = PI0FASTPolicy.from_pretrained(
                            saved_model_path,
                            device_map="auto",
                            torch_dtype=torch.float16,
                        )
                        print("Model loaded with device_map=auto")
                    except Exception as e:
                        print(f"device_map failed: {e}")
                        # Method 2: Load normally then move
                        self.vla = PI0FASTPolicy.from_pretrained(saved_model_path)
                        print("Model loaded normally, moving to GPU...")
                else:
                    self.vla = PI0FASTPolicy.from_pretrained(saved_model_path)
            
            # Explicitly move model to GPU after loading
            if torch.cuda.is_available():
                print(f"Moving model to {self.device}")
                self.vla = self.vla.to(self.device)
                
                # Verify model is actually on GPU
                model_device = None
                for name, param in self.vla.named_parameters():
                    model_device = param.device
                    print(f"Model parameter '{name}' is on device: {param.device}")
                    break
                
                if model_device and model_device.type == 'cuda':
                    print(f"✅ Model successfully on GPU: {model_device}")
                else:
                    print(f"❌ Model NOT on GPU: {model_device}")
            
            # Apply normalization statistics to fix infinity issue
            try:
                print("📊 Applying Bridge dataset normalization statistics...")
                if self._create_default_bridge_stats():
                    print("✅ Successfully applied normalization statistics")
                else:
                    print("❌ Failed to apply normalization statistics")
                
                # Verify normalization is working
                if not self._verify_normalization_stats():
                    print("⚠️  Normalization verification failed, but continuing...")
                    
            except Exception as e:
                print(f"❌ Error applying normalization stats: {e}")
                print("Continuing with default model stats...")
            
            self.vla.eval()
            print("✅ PI0 model loaded and ready for inference")
            
        except Exception as e:
            print(f"Failed to load PI0 model: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        print("=== MODEL INITIALIZATION COMPLETE ===")

        self.image_size = image_size
        self.action_scale = action_scale
        self.obs_horizon = 1
        self.obs_interval = 1
        self.pred_action_horizon = 5
        self.image_history = deque(maxlen=self.obs_horizon)
        self.exec_horizon = exec_horizon

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.action_ensemble = action_ensemble
        self.action_ensemble_temp = action_ensemble_temp

        if self.action_ensemble:
            self.action_ensembler = ActionEnsembler(
                self.pred_action_horizon, self.action_ensemble_temp
            )
        else:
            self.action_ensembler = None

        self.task = None
        self.task_description = None

    def reset(self, task_description: str) -> None:
        self.image_history.clear()
        if self.action_ensemble:
            self.action_ensembler.reset()
        self.task_description = task_description
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None
        self.action_plan = deque()

    def preprocess_widowx_proprio(self, eef_pos) -> np.array:
        """convert ee rotation to the frame of top-down
        https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/src/agent/env_adapter/simpler.py#L167
        """
        # Add safety check
        if eef_pos is None:
            print("WARNING: eef_pos is None in preprocess_widowx_proprio")
            eef_pos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5])
        
        if len(eef_pos) < 8:
            print(f"WARNING: eef_pos has unexpected length {len(eef_pos)}, expected 8")
            # Pad with zeros if too short
            eef_pos = np.pad(eef_pos, (0, max(0, 8 - len(eef_pos))), mode='constant')
    
        # StateEncoding.POS_EULER: xyz + rpy + pad + gripper(openness)
        proprio = eef_pos
        rm_bridge = quat2mat(proprio[3:7])
        rpy_bridge_converted = mat2euler(rm_bridge @ self.default_rot.T)
        gripper_openness = proprio[7] # from simpler, 0 for close, 1 for open
        raw_proprio = np.concatenate(
            [
                proprio[:3],
                rpy_bridge_converted,
                np.zeros(1),
                [gripper_openness],
            ]
        )
        return raw_proprio

    def preprocess_google_robot_proprio(self, eef_pos) -> np.array:
        """convert wxyz quat from simpler to xyzw used in fractal
        https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/src/agent/env_adapter/simpler.py#L204
        """
        # StateEncoding.POS_QUAT: xyz + q_xyzw + gripper(closeness)
        quat_xyzw = np.roll(eef_pos[3:7], -1)
        gripper_width = eef_pos[
            7
        ]  # from simpler, 0 for close, 1 for open
        # need invert as the training data comes from closeness
        gripper_closedness = (
            1 - gripper_width
        )  # TODO(allenzren): change fractal data processing in training so also use gripper openness in proprio (as in bridge) instead of closedness
        raw_proprio = np.concatenate(
            (
                eef_pos[:3],
                quat_xyzw,
                [gripper_closedness],
            )
        )
        return raw_proprio

    def step(
        self, image: np.ndarray, task_description: Optional[str] = None, *args, **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Input:
            image: np.ndarray of shape (H, W, 3), uint8
            task_description: Optional[str], task description; if different from previous task description, policy state is reset
        Output:
            raw_action: dict; raw policy action output
            action: dict; processed action to be sent to the maniskill2 environment, with the following keys:
                - 'world_vector': np.ndarray of shape (3,), xyz translation of robot end-effector
                - 'rot_axangle': np.ndarray of shape (3,), axis-angle representation of end-effector rotation
                - 'gripper': np.ndarray of shape (1,), gripper action
                - 'terminate_episode': np.ndarray of shape (1,), 1 if episode should be terminated, 0 otherwise
        """
        if task_description is not None:
            if task_description != self.task_description:
                self.reset(task_description)

        assert image.dtype == np.uint8
        image = self._resize_image(image)
        self._add_image_to_history(image)
        images: List[Image.Image] = self._obtain_image_history()

        eef_pos = kwargs.get("eef_pos", None)
        
        # Add error checking for eef_pos
        if eef_pos is None:
            print("ERROR: eef_pos is None! Check if robot state is being passed correctly.")
            print(f"Available kwargs: {list(kwargs.keys())}")
            # Use a default eef_pos as fallback
            eef_pos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5])  # Default: pos + quat + gripper
            print(f"Using default eef_pos: {eef_pos}")
        
        if self.policy_setup == "widowx_bridge":
            state = self.preprocess_widowx_proprio(eef_pos)
            image_key = "observation.images.image_0"
        elif self.policy_setup == "google_robot":
            state = self.preprocess_google_robot_proprio(eef_pos)
            image_key = "observation.images.image"
        print("Available image feature keys:", self.vla.config.image_features)
        # if self.action_ensemble:
        #     raw_actions = self.action_ensembler.ensemble_action(raw_actions)[None]

        if not self.action_plan:
            img = images[0]
            if isinstance(img, Image.Image):
                img = np.array(img)
            # Ensure image is float32 and normalized to [0, 1]
            if img.dtype != np.float32:
                img = img.astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)  # (1, 3, H, W)
            observation = {
                "observation.state": torch.from_numpy(state).unsqueeze(0).to(self.device).float(),
                image_key: img_tensor,
                "task": [task_description], 
            }
            print("observation keys:", observation.keys(), "img_tensor dtype:", img_tensor.dtype, "shape:", img_tensor.shape)
            # model output gripper action, +1 = open, 0 = close
            action_chunk = self.vla.select_action(observation)[0][:self.pred_action_horizon].cpu().numpy()
            self.action_plan.extend(action_chunk[: self.exec_horizon])

        raw_actions = self.action_plan.popleft()

        raw_action = {
            "world_vector": np.array(raw_actions[:3]),
            "rotation_delta": np.array(raw_actions[3:6]),
            "open_gripper": np.array(
                raw_actions[6:7]
            ),  # range [0, 1]; 1 = open; 0 = close
        }

        # process raw_action to obtain the action to be sent to the maniskill2 environment
        action = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale
        action_rotation_delta = np.asarray(
            raw_action["rotation_delta"], dtype=np.float64
        )
        roll, pitch, yaw = action_rotation_delta
        action_rotation_ax, action_rotation_angle = euler2axangle(roll, pitch, yaw)
        action_rotation_axangle = action_rotation_ax * action_rotation_angle
        action["rot_axangle"] = action_rotation_axangle * self.action_scale

        if self.policy_setup == "google_robot":
            action["gripper"] = 0
            current_gripper_action = raw_action["open_gripper"]
            if self.previous_gripper_action is None:
                relative_gripper_action = np.array([0])
                self.previous_gripper_action = current_gripper_action
            else:
                relative_gripper_action = self.previous_gripper_action - current_gripper_action
            
            # fix a bug in the SIMPLER code here
            # self.previous_gripper_action = current_gripper_action

            if np.abs(relative_gripper_action) > 0.5 and (not self.sticky_action_is_on):
                self.sticky_action_is_on = True
                self.sticky_gripper_action = relative_gripper_action
                self.previous_gripper_action = current_gripper_action

            if self.sticky_action_is_on:
                self.gripper_action_repeat += 1
                relative_gripper_action = self.sticky_gripper_action

            if self.gripper_action_repeat == self.sticky_gripper_num_repeat:
                self.sticky_action_is_on = False
                self.gripper_action_repeat = 0
                self.sticky_gripper_action = 0.0

            action["gripper"] = relative_gripper_action

        elif self.policy_setup == "widowx_bridge":
            action["gripper"] = 2.0 * (raw_action["open_gripper"] > 0.5) - 1.0
        
        action["terminate_episode"] = np.array([0.0])
        return raw_action, action

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = cv.resize(image, tuple(self.image_size), interpolation=cv.INTER_AREA)
        return image

    def _add_image_to_history(self, image: np.ndarray) -> None:
        if len(self.image_history) == 0:
            self.image_history.extend([image] * self.obs_horizon)
        else:
            self.image_history.append(image)

    def _obtain_image_history(self) -> List[Image.Image]:
        image_history = list(self.image_history)
        images = image_history[:: self.obs_interval]
        # images = [Image.fromarray(image).convert("RGB") for image in images]
        return images

    def visualize_epoch(
        self,
        predicted_raw_actions: Sequence[np.ndarray],
        images: Sequence[np.ndarray],
        save_path: str,
    ) -> None:
        images = [self._resize_image(image) for image in images]
        ACTION_DIM_LABELS = ["x", "y", "z", "roll", "pitch", "yaw", "grasp"]

        img_strip = np.concatenate(np.array(images[::3]), axis=1)

        # set up plt figure
        figure_layout = [["image"] * len(ACTION_DIM_LABELS), ACTION_DIM_LABELS]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(figure_layout)
        fig.set_size_inches([45, 10])

        # plot actions
        pred_actions = np.array(
            [
                np.concatenate(
                    [a["world_vector"], a["rotation_delta"], a["open_gripper"]], axis=-1
                )
                for a in predicted_raw_actions
            ]
        )
        for action_dim, action_label in enumerate(ACTION_DIM_LABELS):
            # actions have batch, horizon, dim, in this example we just take the first action for simplicity
            axs[action_label].plot(
                pred_actions[:, action_dim], label="predicted action"
            )
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)

    import json

    def _load_norm_stats_from_json(self, norm_stats_data: dict) -> dict:
        """Convert the provided norm stats to LeRobot format"""
        try:
            # Extract the norm_stats from the nested structure
            if "norm_stats" in norm_stats_data:
                norm_stats = norm_stats_data["norm_stats"]
            else:
                norm_stats = norm_stats_data
            
            print("✅ Loaded norm stats from provided JSON")
            
            # Convert to tensors
            processed_stats = {}
            for key, stats in norm_stats.items():
                processed_stats[key] = {}
                for stat_name, values in stats.items():
                    if isinstance(values, (list, tuple)):
                        processed_stats[key][stat_name] = torch.tensor(values, dtype=torch.float32)
                    else:
                        processed_stats[key][stat_name] = torch.tensor([values], dtype=torch.float32)
            
            return processed_stats
            
        except Exception as e:
            print(f"❌ Failed to process norm stats: {e}")
            return None

    def _apply_norm_stats_to_model(self, norm_stats: dict):
        """Apply normalization statistics to the LeRobot model"""
        if not norm_stats:
            return
        
        print("🔧 Applying normalization statistics to LeRobot PI0FAST model...")
        
        # LeRobot models store normalization in normalize_inputs module
        if hasattr(self.vla, 'normalize_inputs'):
            normalize_module = self.vla.normalize_inputs
            
            for key, stats in norm_stats.items():
                # Map keys to LeRobot format
                if key == "state":
                    buffer_key = "observation.state"
                elif key == "actions":
                    buffer_key = "action"
                else:
                    buffer_key = key
                
                # Convert to buffer name format
                buffer_name = f"buffer_{buffer_key.replace('.', '_')}"
                
                if hasattr(normalize_module, buffer_name):
                    buffer = getattr(normalize_module, buffer_name)
                    
                    # Apply statistics based on what's available
                    for stat_name, values in stats.items():
                        if stat_name in ["mean", "std"] and stat_name in buffer:
                            # Move to correct device and update buffer
                            values_tensor = values.to(self.device)
                            buffer[stat_name].data = values_tensor
                            print(f"✅ Set {buffer_name}.{stat_name} with shape {values_tensor.shape}")
                        elif stat_name in ["q01", "q99"] and "min" in buffer and "max" in buffer:
                            # Handle quantile normalization for PI0FAST (use q01 as min, q99 as max)
                            if stat_name == "q01":
                                values_tensor = values.to(self.device)
                                buffer["min"].data = values_tensor
                                print(f"✅ Set {buffer_name}.min from q01 with shape {values_tensor.shape}")
                            elif stat_name == "q99":
                                values_tensor = values.to(self.device)
                                buffer["max"].data = values_tensor
                                print(f"✅ Set {buffer_name}.max from q99 with shape {values_tensor.shape}")
                else:
                    print(f"⚠️  Buffer {buffer_name} not found in normalize_inputs")
        else:
            print("⚠️  Model doesn't have normalize_inputs module")

    def _create_default_bridge_stats(self):
        """Create default normalization statistics for Bridge dataset"""
        norm_stats_data = {
            "norm_stats": {
                "state": {
                    "mean": [-0.04617275670170784, 0.034034404903650284, 0.7647115588188171, 2.971421480178833, -0.2198116034269333, -0.1260652393102646, 0.02694438025355339, -0.0272101741284132],
                    "std": [0.1049584373831749, 0.15187117457389832, 0.3785041272640228, 0.3451951742172241, 0.910057544708252, 0.3253032863140106, 0.014151589013636112, 0.014038060791790485],
                    "q01": [-0.4003246918797493, -0.268838057410717, 0.03963126605004072, 1.5141939243793487, -2.7199491125106814, -1.0708919448852539, 0.0017206525699933989, -0.04004273633235134],
                    "q99": [0.1335429027736188, 0.3378903574764729, 1.2657122139371932, 3.2784227243721484, 2.4147262454509733, 0.5962245464324951, 0.04029089962062426, -0.001789628425752747]
                },
                "actions": {
                    "mean": [0.09960393607616425, 0.05434439703822136, -0.8505327105522156, -2.9710888862609863, 0.22472408413887024, 0.12019301950931549, -0.048917606472969055],
                    "std": [0.3697606027126312, 0.40663859248161316, 0.6232097148895264, 0.3504689335823059, 0.9123981595039368, 0.3443802297115326, 0.9988027811050415],
                    "q01": [-0.7153564183235168, -0.859891767501831, -2.0688400456905365, -3.3026932096242905, -2.433066334724426, -0.6154143490791322, -1.0],
                    "q99": [1.0782696393966673, 0.9694345806121825, 0.7886464785933498, -1.4875774545550349, 2.723180548477173, 1.1368106113910672, 0.9996]
                }
            }
        }
        
        processed_stats = self._load_norm_stats_from_json(norm_stats_data)
        if processed_stats:
            self._apply_norm_stats_to_model(processed_stats)
            return True
        return False

    def _verify_normalization_stats(self):
        """Verify that normalization statistics are properly loaded"""
        print("🔍 Verifying normalization statistics...")
        
        if hasattr(self.vla, 'normalize_inputs'):
            for name, module in self.vla.normalize_inputs.named_modules():
                if hasattr(module, 'named_buffers'):
                    for buffer_name, buffer in module.named_buffers():
                        if any(stat in buffer_name for stat in ['mean', 'std', 'min', 'max']):
                            if torch.isinf(buffer).any():
                                print(f"❌ {buffer_name} contains infinity values!")
                                return False
                            else:
                                print(f"✅ {buffer_name}: shape={buffer.shape}, range=[{buffer.min():.3f}, {buffer.max():.3f}]")
        
        print("✅ Normalization statistics verification complete")
        return True