# 用 Omega-Robot 的整机轮廓规划巡检路线

[仓库首页](../README.md) · [平台与姿态](robot.md) · [导航任务 B](roles.md)

先用两张教学地图回答一个问题，给定巡检姿态和障碍分布，车体中心能否依次到达所有观察位？赛题 3 的商圈和赛题 4 的滨江均用合成点位练习。实际点位和通行规则以赛场为准。

## 第一次运行

在仓库根目录用 Python 3.10 或更新版本执行。脚本只用标准库，无需 ROS、仿真器或机器人。

```sh
python3 tools/plan.py mall --out build/mall.csv
python3 tools/plan.py river --out build/river.csv
```

| 场景 | 默认路线长度 | 采样点数（不含表头） |
| --- | ---: | ---: |
| [商圈](../examples/mall/) | 45.65 m | 1827 |
| [滨江](../examples/river/) | 24.60 m | 985 |

两条路线均从 S 出发，依次到 P1、P2、P3、P4，最后到 F。CSV 的 `sample` 从 0 开始，`x_m,y_m` 是地图坐标系下的规划中心位置，单位为米。`target` 标明该段的目标点，首行标为 S。检查每个目标连续出现的**最后一行**，坐标应与 `waypoints.json` 中的对应点相同。不能把每行都算作一次到达。

## 做两次占道实验

`--block 'x,y'` 把地图坐标所在的一个 0.20 m × 0.20 m 栅格临时标为障碍，可重复指定。原地图保持不变。

```sh
python3 tools/plan.py mall --block '1.3,4.1' --out build/mall-detour.csv
python3 tools/plan.py river --block '3.7,2.1' --out build/river-blocked.csv
```

1. 商圈仍能到齐所有点。路线增至 45.80 m，共 1833 个采样点。对照两份商圈 CSV 找出变化的路段。
2. 滨江的 P1 被占用，预期报错 `P1 is blocked after inflation`，退出码为 2。规划失败时不写 CSV，若路径上有旧文件会保留。调用方应先检查退出码，避免误读旧路线。

## 规划假设与使用边界

[规划脚本](../tools/plan.py) 读取随附的 `map.yaml`、`map.pgm` 和 `waypoints.json`。地图原点在左下角，PGM 行从上往下读取。只将灰度值 254 视为可通行，其余格子均按障碍处理。

默认用半径 0.56 m 的保守圆形区域为底盘、双臂、夹爪和转弯预留空间。它包含额外余量，并非量取的车体外接半径。`--radius` 可调整这个假设，单位为米。换姿态或上实物前，需重新量取双臂、夹爪等最外沿，另行评估定位和跟踪误差。

脚本将每格每边细分为 8 份，剔除离障碍方格或地图边界过近的中心位置，再用四邻域 A* 逐段搜索。相邻样本相距 0.025 m。商圈部分近路宽度不足 1.12 m，因此从 P4 回 F 需要绕行。

**CSV 只表示静态几何路线。** 它没有朝向、速度或时间戳。B 岗还需验证定位、障碍变化后的等待与续巡、按事件返回观察位。D 岗需要处理转弯、限速、停车和跟踪误差。实际到点应以定位反馈和停稳记录验收。离线规划成功无法证明动态避障、越障或实车安全运行能力。

## 把整机放回路线

装好首页列出的 MuJoCo 依赖后，执行以下命令。

```sh
python tools/omega.py mall --path build/mall.csv
python tools/omega.py river --path build/river.csv
```

省略 `--path` 会使用仓库附带的路线。脚本将整机和地图装配成 `build/mall_omega.xml` 与 `build/river_omega.xml`，仍需保留同一仓库里的 `models/openarm/`。轨迹表 `build/*_trace.csv` 包含车体平面位姿、胸前 D435 光心三维位置（`chest_x_m`、`chest_y_m`、`chest_z_m`）以及碰撞几何与场地障碍的接触数。直线每隔最多 2.5 cm 取样，原地转向间隔最多 5°。脚本不模拟电机跟踪或连续碰撞检测。`--block` 只用于规划，临时障碍不会自动写入原始场景。
