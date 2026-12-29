# OpenArm V1 mesh attribution

[返回比赛仓库](../../README.md) · [Apache License 2.0](LICENSE.txt)

The arm visual meshes in this folder are derived from the [OpenArm description](https://github.com/enactic/openarm_description/tree/1717c4fa8948cb8156fb1eea48307f5634a269e2) by Enactic, Inc. Copyright Enactic, Inc. Distributed under Apache-2.0. The upstream license is included unmodified in [LICENSE.txt](LICENSE.txt).

| Converted OBJ stem | Source DAE file |
| --- | --- |
| `link0` through `link6` | [Arm V1.0 visual meshes](https://github.com/enactic/openarm_description/tree/1717c4fa8948cb8156fb1eea48307f5634a269e2/assets/arm/openarm_v1.0/meshes/visual), corresponding link number |
| `link7`, `hand`, `finger` | [Parallel gripper visual meshes](https://github.com/enactic/openarm_description/tree/1717c4fa8948cb8156fb1eea48307f5634a269e2/assets/end_effector/parallel_link/meshes/visual), corresponding filename |

Changes for this repository include regrouping and recoloring surfaces, simplifying triangle counts, converting from millimetres to metres and writing OBJ geometry. The MJCF mirrors selected components for the left arm, adds approximate contact shapes and mounts the arms on the Omega carriage. The rendered overview and static GLB preview show this adapted geometry. The simulation parameters and mounting layout are project-specific.

双臂视觉网格来自以上公开文件。原版 DAE、夹爪以及装配方式可参阅 [官方 V1 URDF 示例](https://github.com/enactic/openarm_description/blob/1717c4fa8948cb8156fb1eea48307f5634a269e2/assets/robot/openarm_v1.0/urdf/example/v1.urdf)。保留本目录的许可与来源说明。Ranger Air 外壳、立柱和相机为比赛仿真重新建模，不包含厂商原始 CAD。
