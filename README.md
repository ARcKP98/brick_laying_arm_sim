# Brick laying arm simulation

This project simulates a robotic arm autonomously laying bricks
using PyBullet. It explores robotic kinematics, linear algebra,
coordinate transformations, and pick-and-place manipulation
to construct a wall from predefined brick poses.


### Reachable Workspace

The workspace of a two-link planar robotic arm was evaluated
using 10,000 sampled joint configurations.

With link lengths of 1.0 m and 0.6 m, the theoretical minimum
and maximum reach are 0.4 m and 1.6 m respectively, assuming
unrestricted joint rotation.

![Reachable workspace](results/figure_1.png)