---
tags:
- 3d
- hand-pose
- grasping
- soma77
- numpy
datasets:
- matbee/ardy-hand-lab-data
- kelvin34501/OakInk-v2
---

# ARDY Hand Lab

Predict the 15 finger rotations of a SOMA77 right hand from a 3D surface and wrist transform. Explore how the hand responds as you move the surface in a local WebGL demo.

[Download the standalone demo](https://github.com/matbeedotcom/ardy-hand-lab/releases/download/v1.0.0/ARDY.html) Â· [Source](https://github.com/matbeedotcom/ardy-hand-lab) Â· [Model weights](https://huggingface.co/matbee/ardy-hand-lab)

![Hand Lab fitting the side of a carton](preview.png)

## Try it

Open the downloaded HTML in a WebGL browser. It contains the model, 12 objects and a skinned hand. No server or network connection is needed after download.

Drag the carton or use **Slide along object**. Try the three rotation modes. Drag the background to orbit. **Surface fit** adjusts the fingers against the nearby mesh. Switch it off to inspect the neural output with the approach blend. A close fit is an estimate, not a measured load-bearing grip.

## Python inference

Use Python 3.10 or later. From the standalone repository run

```sh
python -m pip install -r requirements.txt
python hand_lab.py
python -m unittest
python build_demo.py
```

The first script prints local rotation vectors for the included apple. The last script builds ARDY.html. To use a different mesh, supply surface points in metres. Sample faces as well as vertices.

```python
import numpy as np
from hand_lab import FingerHead

model = FingerHead()
rng = np.random.default_rng(7)
points = rng.normal(size=(8000, 3))
points /= np.linalg.norm(points, axis=1, keepdims=True)
points = points * 0.037 + [-0.092, -0.086, 0.027]
fingers = model.matrices(points, wrist_R=np.eye(3), wrist_t=np.zeros(3))
if fingers is not None:
    print(model.joints, fingers.shape)  # 15 local 3x3 rotations
```

The default wrist frame is the identity at the origin. For world-space points, supply the wrist-to-world rotation and translation. Internally the conversion uses (points - wrist_t) @ wrist_R. The predict method returns a 15 by 3 array of axis-angle vectors in radians. Both methods return None when the nearest sample is over 21 cm from the wrist. Joint order is index, middle, ring, little finger, thumb with three joints per digit. See config.json for indices.

## Model and solver

- model.safetensors contains a 576 to 384 to 256 to 45 multilayer perceptron with SiLU hidden activations, an output mean and a wrist-local probe grid. It runs on CPU. It predicts fingers for a supplied wrist pose.
- web/surface.js fits the fingers at runtime. It uses the current relative transform, local distances, a shared bank of pose seeds, separation penalties and joint search. It can reuse a fitted pose when its surface profile matches. The solver is code and requires the geometry package.
- web/geometry.json contains the hand, demo meshes, precomputed distance fields, sampled points and pose seeds. The browser accepts these bundled objects. Arbitrary point clouds are supported through Python for raw inference.
- The hand is fixed during translation. There is no automatic wrist planning, body generation, force simulation or guarantee of stable contact. This is an animation research prototype.

## Convert MANO rotations to SOMA77

Use [mano_to_soma.py](mano_to_soma.py) with **right-hand joint rotations**. It uses the fixed [training calibration](training/mano_to_soma.json). The released dataset already contains converted labels. No MANO or SMPL-X model files are required.

```python
import numpy as np
from mano_to_soma import convert

# Two frames of identity quaternions in scalar-first order.
pose = np.zeros((2, 16, 4))
pose[..., 0] = 1
out = convert(pose, translation=np.zeros((2, 3)))
print(out["fingers"].shape, out["y"].shape)  # (2, 15, 3, 3) (2, 45)
```

For the command line, save a numeric NPZ with a required `pose` array and optional `translation`. Run `python mano_to_soma.py input.npz converted.npz`. The destination must be new. Pickle inputs and shape or PCA coefficients are unsupported.

- Each frame starts with a global wrist rotation, followed by three local rotations per digit in MANO order (index, middle, little, ring, thumb). Supply scalar-first quaternions (16, 4), rotation vectors in radians (16, 3), or proper matrices (16, 3, 3). Leading batch or time dimensions are preserved.
- For OakInk2 numeric annotations, stack the per-frame rh__pose_coeffs[0] and rh__tsl[0] from raw_mano as pose and translation. Use metres in the same coordinate system as the global wrist. Do not apply a second hand mean.
- The converter changes wrist and digit bases, reorders the ring and little fingers, and applies calibrated bends to the last two thumb joints. Output keys include wrist_R, optional wrist_t, 15 SOMA local matrices in fingers, the SOMA slots and 45 float32 label values in y. wrist_R is a global rotation. Convert it into the parent frame before assigning a local wrist rotation to joint 42.
- This covers the calibrated hand mapping. It does not reconstruct mesh shape, solve arm IK, or reproduce the full motion selection and object registration pipeline.

**Parity check.** We recovered the input rotations from intermediate motion tracks for all 11,604 archive rows and separately tested 12 frames directly from one OakInk2 annotation. Maximum absolute finger-label error in each check was 1.2e-7 radians. The public unit tests use synthetic inputs. The original recordings remain upstream.

## Train the finger predictor

Clone [the source repository](https://github.com/matbeedotcom/ardy-hand-lab) or download the full model repository. The [CC BY-SA 4.0 training dataset](https://huggingface.co/datasets/matbee/ardy-hand-lab-data) provides the exact NPZ archive and separate Parquet splits.

```sh
python -m pip install -r requirements-train.txt
curl -fL https://huggingface.co/datasets/matbee/ardy-hand-lab-data/resolve/v1.1.0/train.npz -o train.npz
python train.py train.npz --evaluate model.safetensors
python train.py train.npz --device cpu --output runs/hand
python train.py train.npz --evaluate runs/hand/model.safetensors
```

On Windows use curl.exe. Use --device cuda for a CUDA-enabled PyTorch installation. Use a fresh output directory each time. The script checks the archive hash, trains for 500 steps, and saves the best model.safetensors, config.json and loss.json. Use FingerHead("runs/hand") for inference. No pretrained weights are loaded for training. The published archive starts after motion retargeting and feature extraction.

For optional Parquet export, install pyarrow (tested with 19.0.1) and run `python export_dataset.py train.npz runs/data-copy`. This checks every exported value against the original archive.

## Training and evaluation

The neural head was trained on OakInk2 motion retargeted to SOMA77. The cache contained 10,535 training examples and 1,069 validation examples split by object. Inputs were sampled near thumb and finger contact. Training used AdamW, smooth L1 loss and batch size 192. The exported checkpoint is step 350. Seed 126, learning rate 0.0015, Gaussian feature noise of 0.012 and a loss transition at 0.14 reproduce the original recipe. Only the neural head is trained. Surface fitting is a runtime procedure.

Mean fingertip error compares five forward-kinematic endpoints against validation targets in the wrist frame. The [published checkpoint](training/reference_loss.json) scored 16.74 mm. A [CPU rerun](training/cpu_loss.json) using PyTorch 2.9.1 selected step 350 at 16.73 mm. Numerical results can vary across devices and versions. These errors measure pose accuracy, not grasp success.

The integrated demo passed static checks at 12 of 12 reference placements and 24 of 32 sideways carton placements across four angles. All eight sampled slide positions passed at the default side angle. These are development checks with fitted seeds, not a blind generalization benchmark. The separate upright carton translation sweep passed only the original position out of seven. Moving the mesh through a fixed palm cannot be resolved by curling fingers. Other failures include crossing digits and inadequate opposing contact.

The native offline screen required opposing contacts, no flagged finger crossing, at most 3 mm sampled penetration and an additional surface-normal check. [Saved results](validation/static.json) include failures. The browser does not run this full evaluator. The reported counts apply to the combined system, not the neural weights alone.

## Attribution

Read [NOTICE.md](NOTICE.md) for the modified ARDY skin, OakInk2 provenance and applicable upstream terms. This is an independent project.
