# MuJoCo-First Simulation Plan: Jigsaw Vision-to-Robot Pipeline

## 1. Scope and Objective

This project is simulation-first. The immediate priority is to run a stable, complete pipeline in simulation and finish the task without relying on real robot experiments.

Supported end-effectors:

- Parallel gripper
- Vacuum suction

Target outcome:

1. Puzzle layout output is converted into executable robotic actions.
2. Pieces are picked and placed in simulation until puzzle completion.
3. The pipeline is robust enough for repeated experiments and quantitative evaluation.

## 2. Technical Direction

Use MuJoCo as the main simulation backend, and reuse your existing puzzle-solving stack.

Your existing code already provides:

1. Piece contour/corner detection
2. Edge matching scores
3. Global assembly output (`piece_id`, `rotation`, `confidence`)

New work in `simulation` focuses on execution:

1. Scene and world modeling in MuJoCo
2. Grasp planning (gripper/suction)
3. Motion execution logic
4. Placement verification and correction
5. Experiment logging and evaluation

## 3. System Architecture

### 3.1 Puzzle Input Adapter

Input:

- Existing global assembly JSON output (from your current pipeline)

Output:

- Task list per piece:
  - `piece_id`
  - target slot `(row, col)`
  - target orientation
  - target world pose

### 3.2 World Builder (MuJoCo)

Build a simulation scene including:

1. Robot model
2. Table and assembly board
3. Staging area for loose pieces
4. Puzzle piece objects
5. Collision boundaries / keep-out zones

### 3.3 State Estimation Layer

Two-phase strategy:

1. Phase A: use simulation ground-truth pose directly for fast pipeline bring-up.
2. Phase B: add virtual camera + vision estimation to evaluate perception robustness.

State table per piece:

- current pose `(x, y, yaw)`
- visibility/confidence
- placement status

### 3.4 Grasp Planner

For each piece, generate two candidates:

1. Gripper grasp candidate
2. Suction grasp candidate

Score candidates by:

- geometric feasibility
- approach collision risk
- grasp stability proxy

Choose higher-scoring candidate. If both are below threshold, postpone and retry later.

### 3.5 Motion Planner

Use standard motion primitives:

1. `hover_pick`
2. `descend_pick`
3. `grasp_on`
4. `lift`
5. `transfer_hover`
6. `descend_place`
7. `release`
8. `retreat`

### 3.6 Executor (FSM)

Recommended state machine:

`INIT -> LOAD_TASKS -> PICK_PLAN -> PICK_EXEC -> TRANSFER_EXEC -> PLACE_EXEC -> VERIFY -> NEXT/RECOVER -> DONE`

Recovery handling:

1. grasp failure
2. piece slip/drop
3. collision or invalid motion
4. placement error beyond threshold

### 3.7 Verifier and Corrector

After each placement:

1. Measure pose error `(dx, dy, dyaw)` from target.
2. If error exceeds tolerance, execute local correction move.
3. Re-check and finalize piece status.

## 4. End-Effector Modeling Strategy

Keep the simulation model pragmatic and stable:

1. Suction: binary attach/detach based on contact and quality threshold.
2. Gripper: close-on-contact + attach proxy, no heavy deformable/contact fidelity.
3. Do not model detailed pneumatic fluid dynamics at this stage.

This gives fast iteration and enough realism for algorithm/system validation.

## 5. Assembly Policy

Recommended placement order:

1. Corner pieces
2. Border pieces
3. Interior pieces

Reason:

- improves global frame stability
- reduces accumulation of placement drift
- simplifies correction logic early in execution

## 6. Execution Loop

For each pending piece:

1. Read current pose from state estimator.
2. Generate grasp candidates (gripper and suction).
3. Select and execute pick sequence.
4. Execute transfer and place sequence.
5. Verify placement error.
6. Apply correction if needed.
7. Mark completed and continue.

Stop conditions:

1. all pieces placed
2. unrecoverable failure threshold reached

## 7. Project Structure (Simulation Module)

Recommended folders:

1. `simulation/assets` - robot/piece/scene assets
2. `simulation/config` - thresholds and experiment configs
3. `simulation/io` - layout JSON adapter and task generation
4. `simulation/scene` - MuJoCo world construction
5. `simulation/state` - state estimation and piece registry
6. `simulation/grasp` - candidate generation and scoring
7. `simulation/motion` - primitives and trajectory helpers
8. `simulation/executor` - FSM and recovery
9. `simulation/verify` - placement error and correction
10. `simulation/experiments` - batch-run scripts
11. `simulation/reports` - metrics summaries and plots

## 8. Four-Week Plan (Starting March 7, 2026)

### Week 1 (Mar 7 - Mar 13)

1. Build MuJoCo scene and object initialization.
2. Implement primitive motion sequence for one piece.
3. Achieve single-piece pick-and-place closed loop.

Minimum deliverable:

- one-piece loop runs repeatedly without crash.

### Week 2 (Mar 14 - Mar 20)

1. Integrate dual grasp planner (gripper + suction).
2. Add placement verification and correction.
3. Run 4-9 piece puzzle closed-loop experiments.

Minimum deliverable:

- stable multi-piece completion for small puzzle.

### Week 3 (Mar 21 - Mar 27)

1. Scale to medium puzzle subsets.
2. Add structured recovery policies.
3. Run repeated batches and collect logs.

Minimum deliverable:

- repeatable runs with failure-type statistics.

### Week 4 (Mar 28 - Apr 3)

1. Final full-pipeline experiment runs.
2. Perform ablations and metric comparisons.
3. Prepare final figures/tables for thesis reporting.

Minimum deliverable:

- complete simulation results package.

## 9. Acceptance Criteria

Recommended quantitative targets:

1. Single-piece grasp success rate >= 98%
2. Placement median error: position <= 2 mm, angle <= 3 deg
3. Small puzzle (4-9 pieces) completion rate >= 90%
4. Medium-scale scenarios run in batch with stable logs

## 10. Risk Control

Primary risks and mitigations:

1. Over-modeling physics too early -> keep attach/detach abstraction first.
2. Coupled debugging of perception + control -> use GT pose first, then add vision noise.
3. Grasp instability across piece shapes -> dual-strategy scoring + postpone/retry policy.

## 11. Immediate Next Step

Set up the minimum executable baseline:

1. Load one puzzle piece in MuJoCo.
2. Run one complete pick-place primitive sequence.
3. Validate end-of-cycle state and log outputs.

Once this baseline is stable, expand to multi-piece and dual-end-effector execution.
