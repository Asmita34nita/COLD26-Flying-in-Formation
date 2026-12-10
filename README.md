✈️ COLD'26 — Flying in Formation

Winter School · Distributed Intelligence & Robotics (DIRo) Lab, IIT Madras 10 – 15 December 2026

🚁 Where is formation control used?
Cooperative transport — several drones carrying one heavy load together on cables
Search and rescue — a team spreads out in a pattern to cover a disaster area quickly
Drone light shows — hundreds of drones holding shapes in the sky
Mapping and surveillance — drones flying in a line or grid to survey fields, forests or infrastructure
Precision agriculture — drones spraying or monitoring crops in coordinated rows
Vehicle platooning — trucks driving close together at fixed spacing to save fuel
Satellite formations — spacecraft keeping precise relative positions for imaging and science missions
🧭 Overview

A team of robots is often asked to move as a group: to hold a shape, keep fixed spacing, or carry a pattern across a room. In many systems no robot knows where every other robot is — each one sees only a few neighbours and must decide its own motion from their relative positions.

The problem

Four drones start at random positions. They must come together into a square formation and then fly from point A to point B while keeping that square.

We work with 4 Crazyflie 2.1 drones in a netted 4 × 4 m cage, in three stages:

Random start — the drones are scattered, and each one knows only the relative positions of its neighbours in a communication graph.
Form the square — each drone is assigned a corner, and a local control law brings all four into a square without any collisions.
Carry it from A to B — the square moves along a path from A to B and keeps its shape the whole way.

The goal is to predict how fast the swarm forms the square and when it becomes unstable, and then test those predictions first in simulation and then on real drones.

🎯 Learning outcomes

By the end of the week you will be able to:

Networks & graph theory — describe who-talks-to-whom as a graph, build its Laplacian, and use its eigenvalues to predict how the team behaves.
Formation control law — design a local rule that brings drones into a shape, and find the largest gain that keeps it stable.
Collision avoidance — keep drones a safe distance apart and resolve deadlocks when paths conflict.
Trajectory tracking — move the whole formation along a path while it keeps its shape.
Hardware exposure — take a controller from simulation to real Crazyflies and compare predicted and measured behaviour.

COLD'26 · Flying in Formation · DIRo Lab, IIT Madras
