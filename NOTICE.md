# Source and attribution

ARDY Hand Lab is an independent experiment. No affiliation with or endorsement by NVIDIA or the OakInk authors is implied.

## Hand geometry

The right-hand geometry, skeleton offsets, resting transforms and skinning data in web/geometry.json are modified extracts from NVIDIA ARDY, revision 693f74d13b3d04a0a22ce127ee79c929dd89756b. The mesh was clipped at the forearm and converted to sparse weights and wrist-local coordinates. The demo reflects that same modified skin to display the left hand. The left finger predictions come from a separately trained model. The full ARDY checkpoint is excluded.

- [ARDY source](https://github.com/nv-tlabs/ardy/tree/693f74d13b3d04a0a22ce127ee79c929dd89756b)
- Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- [Upstream license and attribution](notices/ARDY-LICENSE)

## Training provenance

The two predictors learned independently from right- and left-hand motion and geometry derived from OakInk2, retargeted to SOMA and sampled as wrist-local distance features and joint rotation vectors. The left head uses recorded left actions restored from a common canonical frame, with left SOMA77 joint indices and a reflected sampling grid. This distribution excludes source recordings, source object meshes from the training dataset and parametric body model files. The twelve demo props are separate household scene assets.

- [OakInk2 project and authors](https://oakink.net/v2)
- [OakInk2 paper](https://arxiv.org/abs/2403.19417)
- [Dataset distribution](https://huggingface.co/datasets/kelvin34501/OakInk-v2) lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Those terms apply to covered material and adaptations.

This release preserves the source terms above. No additional blanket license is granted for other material.
