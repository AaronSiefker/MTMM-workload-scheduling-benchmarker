# MTMM Workload Scheduling Framework
*Multi-Task Multi-Model (MTMM)* workloads appear for example in the context of *Mixed Reality* applications and devices ([XRBench](https://proceedings.mlsys.org/paper_files/paper/2023/hash/07b7c2f8a6978e376f9656d69619bfbb-Abstract-mlsys2023.html), [DREAM](https://dl.acm.org/doi/abs/10.1145/3623278.3624753)).
Scheduling such workloads is difficult, since they come with real-time requirements, dynamic runtime behavior and dependencies between tasks.

My Master's Thesis investigates the potential of *Model Scaling* - the ability to dynamically trade output quality for reduced execution time - for the scheduling of such workloads.
To do so, I created the framework contained in this repository to benchmark and evaluate various scheduling strategies I created, as well as a reimplementation of [*EMERALD*](https://ieeexplore.ieee.org/abstract/document/10817905/) as a state-of-the-art comparison.

This repository along with the *docker run* command is primarily designed for an NVIDIA Orin Jetson Nano Developer Kit.
