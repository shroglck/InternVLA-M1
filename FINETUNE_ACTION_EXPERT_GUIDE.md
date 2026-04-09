# Fine-tuning InternVLA-M1: Adding New VLM/Reasoning Data & Training the Action Expert Only

This guide describes how to integrate a new VLM (Vision-Language Model) or reasoning dataset into the InternVLA-M1 training pipeline, and how to co-train the model while fine-tuning **only the action expert** (keeping the vision and language backbones frozen).

---

## 1. Prepare and Format Your New VLM Dataset

InternVLA-M1 uses the QwenVL Conversations JSON Data Structure for multi-modal VLM data. Your new dataset must adhere to this format.

### Required Format
Each data instance must be a JSON object containing an `image` path and a `conversations` list with `human` and `gpt` turns.

```json
[
    {
        "image": "path/to/your/images/001.jpg",
        "conversations": [
            {
                "from": "human",
                "value": "<image>\nWhat action should the robot take to grasp the cup?"
            },
            {
                "from": "gpt",
                "value": "The robot should move its end effector towards the handle of the cup and close its gripper."
            }
        ]
    }
]
```

Save this JSON file (e.g., `my_new_reasoning_data.json`) and note the directory where your images are stored.

---

## 2. Register the New Dataset

You need to register your new dataset in the data configuration file.

1. Open `InternVLA/dataloader/qwenvl_llavajson/qwen_data_config.py`.
2. Define the paths to your JSON file and image root directory.
3. Add it to the `data_dict`.

```python
# Add this to InternVLA/dataloader/qwenvl_llavajson/qwen_data_config.py

# Define your dataset paths
MY_NEW_REASONING_DATA = {
    "annotation_path": "/path/to/your/my_new_reasoning_data.json",
    "data_path": "/path/to/your/images/",
}

data_dict = {
    # ... existing datasets ...
    "my_new_reasoning_data": MY_NEW_REASONING_DATA, # This key is what you will use in your config
}
```

---

## 3. Update the Training Configuration

Create or modify your training configuration YAML file (e.g., `InternVLA/config/training/internvla_cotrain_custom.yaml`) to include your new dataset and configure the model to freeze the non-action components.

### 3.1. Add the Dataset to the Config
Update the `datasets.vlm_data.dataset_use` field to include the name you registered in Step 2. You can also mix it with existing datasets by comma-separating them.

```yaml
datasets:
  vlm_data:
    dataset_py: vlm_datasets
    dataformat: llava_json
    dataset_use: my_new_reasoning_data # The name from data_dict
    # ... other vlm_data settings ...
```

### 3.2. Freeze the Non-Action Components
To fine-tune **only the action expert**, you must freeze the vision, language, and other projector backbones. In InternVLA-M1, the key modules are:
- `qwen_vl_interface`: The main Vision-Language Model backbone (Qwen2.5-VL).
- `dino_encoder`: The DINOv2 vision encoder.
- `layer_qformer`: The Q-Former layer connecting vision and language.
- `dino_pro`: The DINO projector.

Set the `freeze_modules` parameter in the `trainer` section of your YAML config to freeze these modules, leaving only `action_model` trainable.

```yaml
trainer:
  # ... other trainer settings ...

  # Freeze all major non-action modules by specifying their relative paths
  freeze_modules: "qwen_vl_interface,dino_encoder,layer_qformer,dino_pro"
```

Alternatively, you can pass this as an argument directly in your launch script.

---

## 4. Run the Co-Training Script

Use the `accelerate launch` command to run the co-training script (`train_internvla_cotrain.py`).

Here is an example bash script (similar to `scripts/run_scripts/run_lerobot_datasets_cotrainvl.sh`) to start the training process. Notice how we pass the `--trainer.freeze_modules` argument directly if it wasn't hardcoded in the YAML:

```bash
#!/bin/bash

export NCCL_SOCKET_IFNAME=bond0
# Configure NCCL variables as needed for your cluster
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1

Framework_name=InternVLA-M1
base_vlm=InternRobotics/InternVLA-M1 # Use the pretrained model
vlm_dataset="my_new_reasoning_data"  # Use your newly registered dataset
vla_data_root=playground/Datasets/OXE_LEROBOT_DATASET # Path to your robotics data

run_root_dir=./playground/Checkpoints
run_id=finetune_action_expert_only

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}

# Define the modules to freeze (fine-tuning action expert only)
freeze_module_list="qwen_vl_interface,dino_encoder,layer_qformer,dino_pro"

accelerate launch \
  --config_file InternVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 8 \
  InternVLA/training/train_internvla_cotrain.py \
  --config_yaml ./InternVLA/config/training/internvla_cotrain_oxe.yaml \
  --framework.framework_py ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --datasets.vlm_data.dataset_use ${vlm_dataset} \
  --datasets.vla_data.data_root_dir ${vla_data_root} \
  --trainer.freeze_modules "${freeze_module_list}" \
  --trainer.max_train_steps 100000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id}
```

By specifying `freeze_modules="qwen_vl_interface,dino_encoder,layer_qformer,dino_pro"`, the `freeze_backbones` utility in `InternVLA/training/trainer_utils/metrics.py` will automatically freeze those submodules. The `action_model` remains active and its weights will be updated based on the multi-modal and robotics data.