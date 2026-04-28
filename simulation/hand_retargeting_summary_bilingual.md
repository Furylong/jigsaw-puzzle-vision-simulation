# 手部重定向算法总结（AnyTeleop / TO / SPIDER-lite + HaMeR Integration） / Hand Retargeting Algorithms Summary (AnyTeleop / TO / SPIDER-lite + HaMeR Integration)

---

# 1. 系统整体结构 / Overall System Architecture

video → (MediaPipe / HaMeR) → hand representation → retargeting → robot hand

分为两类：  
Can be divided into two parts:

- 前端感知：MediaPipe / HaMeR  
  Front-end perception: MediaPipe / HaMeR
- 后端算法：AnyTeleop / TO / SPIDER-lite  
  Back-end algorithms: AnyTeleop / TO / SPIDER-lite

---

# 2. 三种基础算法（MediaPipe 输入） / Three Basic Methods (MediaPipe Input)

## 2.1 AnyTeleop（几何映射） / AnyTeleop (Geometric Mapping)

### 思路 / Core Idea

基于几何关系，将人手 keypoints 映射到机器人手关节空间。  
Maps human-hand keypoints into the robot hand joint space based on geometric relationships.

### 数学形式 / Mathematical Formulation

$$
\min_q \Sigma || f(q) - x ||^2
$$

### 特点 / Features

- 无需训练 / No training required
- 速度快 / Fast
- 不考虑接触 / Does not model contact

---

## 2.2 Trajectory Optimization (TO)

### 思路 / Core Idea

将 retargeting 转化为时间序列优化问题。  
Formulates retargeting as a temporal sequence optimization problem.

Trajectory Optimization（基于 keypoints + optimization）不需要训练，可以直接替换 AnyTeleop 的 retargeting 模块，也非常适合做多算法对比。  
Trajectory Optimization, based on keypoints plus optimization, requires no training, can directly replace the retargeting module in AnyTeleop, and is well suited for comparing multiple methods.

```text
给定 / Given: human keypoints sequence
求 / Solve for: robot joint sequence q_1...q_T
使得 / Such that:
1. robot fingertip / keypoint 跟 human 尽量对齐 / robot fingertips or keypoints align with the human hand as closely as possible
2. 相邻帧尽量平滑 / adjacent frames remain smooth
3. 满足 joint limit / joint limits are respected
```

本质上就是：  
In essence:

```text
loss = keypoint matching
     + smoothness
     + joint limit penalty
```

### 数学形式 / Mathematical Formulation

$$
\min \Sigma (||f(q_t)-x_t||^2 + \lambda ||q_t - q_{t-1}||^2)
$$

### 特点 / Features

- 轨迹平滑 / Smooth trajectories
- 时间一致性 / Temporal consistency

---

## 2.3 SPIDER-lite（接触增强优化） / SPIDER-lite (Contact-Enhanced Optimization)

### 思路 / Core Idea

在 TO 基础上加入接触约束。  
Adds contact constraints on top of TO.

严格的 SPIDER 一定需要 object；但如果现在只有手的数据，可以做一个“弱化版 contact-aware retargeting”，本质上是 TO 的升级版，而不是完整 SPIDER。因此，这里的 SPIDER-lite 是在论文思路基础上改进得到的简化版本。  
Strict SPIDER requires object information. If only hand data is available, a weaker contact-aware retargeting variant can still be built. In essence, it is an upgraded version of TO rather than full SPIDER. Therefore, the SPIDER-lite here is a simplified method adapted from the paper's core idea.

SPIDER-lite 相比 TO 的提升在于“结构合理性和抓取语义”，但相比完整 SPIDER 仍缺乏真实接触与物理一致性，是从 geometry → interaction-aware 的中间层方法。  
Compared with TO, SPIDER-lite improves structural plausibility and grasp semantics. Compared with full SPIDER, it still lacks real contact and full physical consistency, making it an intermediate method from geometry to interaction-aware retargeting.

### 数学形式 / Mathematical Formulation

$$
\min_q   L_{pose} + \lambda_1 L_{smooth} + \lambda_2 L_{contact}
$$

---

# 3. HaMeR 引入后的算法 / Methods After Introducing HaMeR

本来是想使用 Arctic 数据集进行实验，但发现 ARCTIC 提供的是：  
The original plan was to use the ARCTIC dataset, but ARCTIC mainly provides:

- 数据集（双手 + 物体） / A dataset (two hands + objects)
- baseline（ArcticNet / InterField） / Baselines (ArcticNet / InterField)
- evaluation pipeline / An evaluation pipeline

它并不是一个适用于任意视频的手部重建方案，所以只有其数据集中的视频才能直接用于对应流程。因此这里不能直接使用 Arctic，于是改用 HaMeR。HaMeR 是一篇 2023 年的工作，优点是：  
It is not a generic hand-reconstruction solution for arbitrary videos, so only videos from its own dataset can directly fit that pipeline. Because of this limitation, Arctic is not used here and HaMeR is adopted instead. HaMeR is a 2023 method with the following advantages:

- 输入：任意图像 / 视频 / Input: arbitrary images or videos
- 输出：MANO 参数 + joints / Output: MANO parameters + joints
- 有 pretrained model / Comes with a pretrained model
- inference ready / Ready for inference

因此，在更换这个前端模块之后，上面的三种算法都可以基于 HaMeR 的输出进行优化和比较。  
Therefore, after replacing the front-end module, the three methods above can all be built on top of HaMeR outputs for optimization and comparison.

## 3.1 HaMeR + AnyTeleop

video → HaMeR → joints → AnyTeleop

## 3.2 HaMeR + TO

video → HaMeR → joints → TO

## 3.3 HaMeR + SPIDER-lite

video → HaMeR → joints → SPIDER-lite

---

# 4. 方法对比 / Method Comparison

| 方法 Method | 精度 Accuracy | 平滑性 Smoothness | 物理合理性 Physical Plausibility |
|------|------|--------|------------|
| AnyTeleop | 低 / Low | 低 / Low | 低 / Low |
| TO | 中 / Medium | 高 / High | 中 / Medium |
| SPIDER-lite | 高 / High | 高 / High | 高 / High |
| HaMeR + AnyTeleop | 中 / Medium | 中 / Medium | 低 / Low |
| HaMeR + TO | 高 / High | 高 / High | 中 / Medium |
| HaMeR + SPIDER-lite | 最高 / Highest | 高 / High | 最高 / Highest |

---

## 4.2 能力对比 / Capability Comparison

| 方法 Method | 精度 Accuracy | 平滑性 Smoothness | 物理合理性 Physical Plausibility | 复杂度 Complexity |
| ------------------- | ----- | ------ | ---------- | ------ |
| AnyTeleop | ⭐⭐ | ⭐ | ⭐ | ⭐ |
| TO | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐ |
| SPIDER-lite | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| HaMeR + AnyTeleop | ⭐⭐⭐ | ⭐⭐ | ⭐ | ⭐ |
| HaMeR + TO | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐ |
| HaMeR + SPIDER-lite | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |

# 5. 本质总结 / Core Takeaways

## 5.1 三层结构 / Three-Layer Structure

Perception（输入） → Optimization（映射） → Physics（增强）  
Perception (input) → Optimization (mapping) → Physics (enhancement)

对应关系：  
Correspondence:

- HaMeR：Perception / HaMeR: Perception
- TO：Optimization / TO: Optimization
- SPIDER：Physics / SPIDER: Physics

## 5.2 核心区别 / Key Differences

- AnyTeleop：几何映射 / AnyTeleop: geometric mapping
- TO：优化 / TO: optimization
- SPIDER：优化 + 物理 / SPIDER: optimization + physics

# 6. 后续学习型模型的应用 / Learning-Based Directions for Follow-up Work

后续可以学习一个“共享表征空间”（latent / interface），把不同机器人和动作统一起来，再从这个空间生成具体动作；但不同方法学习到的内容并不完全一样。  
A possible next step is to learn a shared representation space (latent / interface) that unifies different robots and actions, and then generate concrete actions from that space. However, different methods learn different kinds of representations.

已阅读的其他文献显示，研究趋势正在从显式 retargeting 转向学习共享表征空间。不同方法关注的重点不同：  
Other literature suggests a shift from explicit retargeting toward learning a shared representation space. Different methods focus on different aspects:

- CEI 学习共享表征用于策略学习。 / CEI learns a shared representation for policy learning.
- 基于扩散的方法在 latent space 中建模动作分布。 / Diffusion-based methods model the distribution of actions in a latent space.
- 几何感知方法（如 UniMorphGrasp）将结构与接触信息纳入学习到的表征。 / Geometry-aware methods (e.g., UniMorphGrasp) incorporate structural and contact information into the learned representation.

这体现了一个转变：从显式求解 retargeting，转向从统一 latent space 中生成动作。  
This reflects a shift from explicitly solving retargeting to generating actions from a unified latent space.

# 7. 一句话总结 / One-Sentence Summary

HaMeR 提供更好的输入，TO 提供优化，SPIDER 提供物理一致性，三者组合构成完整系统。  
HaMeR provides better input, TO provides optimization, and SPIDER provides physical consistency; together they form a complete system.
