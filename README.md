# BiCycle: Group-wise Recursive Transformer Based on ASR Mechanism

**\[[Paper](https://underline.io/lecture/142524-bicycle-group-wise-recursive-transformer-based-on-asr-mechanism)\]** | AAAI 2026

<p align="center">
  <img src="BiCycle_pic.png" alt="BiCycle Architecture" width="700"/>
</p>

This repository contains the official implementation of **BiCycle**, a parameter-efficient method that increases the effective depth of Transformer-based ASR encoders by recycling layers in a group-wise manner.

## Overview

BiCycle proposes a two-stage approach to build a compact yet deep ASR encoder:

**Stage 1** consists of three steps:
1. **Attention-aware Layer Grouping** — Using Cumulative Attention Diagonality (CAD) analysis on a pre-trained ASR model, layers are divided into a **Phonetic Group** (lower layers with lower CAD, capturing acoustic/phonetic features) and a **Linguistic Group** (upper layers with high CAD, capturing linguistic features).
2. **Step-wise Initialization** — Layers are selected from the pre-trained model in a stepwise manner to initialize the BiCycle model with fewer physical layers.
3. **Group-wise Independent Recursion** — Each group independently recycles its shared layers, increasing the effective depth without adding parameters.

**Stage 2** applies **Group-wise Knowledge Distillation (KD)**, where the pre-trained model serves as the Teacher and the BiCycle model as the Student. KD is applied separately per group (Phonetic Group and Linguistic Group) to transfer group-specific knowledge.

## Architecture

With `N=8` physical layers and `bicycle_group_boundary=4`:

```
 Physical layers:  L0  L1  L2  L3 │ L4  L5  L6  L7
                   ───────────────┼────────────────
                   Phonetic Group │ Linguistic Group
```

**Group-wise Independent Recursion (num_cycles=2):**

```
Phonetic Group                       Linguistic Group
─────────────────────────            ─────────────────────────
Cycle 0: L0 → L1 → L2 → L3         Cycle 0: L4 → L5 → L6
                                                      ↓
Cycle 1:      L1 → L2 → L3         Cycle 1: L4 → L5 → L6 → L7
              (L0 skipped)                            (L7 added)
```

**Full forward pass order:**

```
L0 → L1 → L2 → L3 → L1 → L2 → L3 → L4 → L5 → L6 → L4 → L5 → L6 → L7
├─ Phonetic, Cycle 0 ─┤  ├ Phonetic, Cycle 1 ┤  ├ Linguistic, Cycle 0 ┤  ├ Linguistic, Cycle 1 ┤
```

This yields **2N − 2 = 14** effective layer executions from only **8** physical layers — a ~1.75× depth multiplier with zero extra parameters.

## Layer Reuse Implementation

The core of BiCycle is the `_build_bicycle_schedule()` method in `conformer_encoder.py`, which generates the layer execution schedule as a list of `(layer_index, cycle_number)` tuples:

```python
def _build_bicycle_schedule(self):
    schedule = []
    gb = self.bicycle_group_boundary  # where Linguistic Group starts
    n = len(self.layers)
    cp = self.num_cycles_phonetic
    cl = self.num_cycles_linguistic

    # Phonetic Group: first layer runs once, shared layers cycle
    for cycle in range(cp):
        for lth in range(gb):
            if cycle > 0 and lth == 0:
                continue
            schedule.append((lth, cycle))

    # Linguistic Group: shared layers cycle, last layer runs once at the end
    for cycle in range(cl):
        for lth in range(gb, n):
            if cycle < cl - 1 and lth == n - 1:
                continue
            schedule.append((lth, cycle))

    return schedule
```

The forward pass iterates over this schedule in a single loop, passing `cycle_num` and `layer_num` to each layer so that cycle-aware operations (e.g., layer normalization, attention) can differentiate between cycles.

## Configuration

BiCycle adds three parameters to the Conformer encoder:

| Parameter | Default | Description |
|---|---|---|
| `bicycle_group_boundary` | 4 | Layer index where the Linguistic Group begins. Layers `[0, boundary)` form the Phonetic Group, layers `[boundary, N)` form the Linguistic Group. |
| `num_cycles_phonetic` | 2 | Number of recursion cycles for the Phonetic Group. Setting to 1 disables recycling for this group. |
| `num_cycles_linguistic` | 2 | Number of recursion cycles for the Linguistic Group. Setting to 1 disables recycling for this group. |

## Computational Cost

BiCycle reuses existing layers, so **no additional parameters** are introduced. However, the effective depth increases due to Group-wise Independent Recursion, which proportionally increases the per-step computation (FLOPs) and training time.

For a BiCycle model with **N physical layers** and **num_cycles=2**:

| | Effective Depth | Parameters | FLOPs per step |
|---|---|---|---|
| N-layer baseline (no recycling) | N | N layers | 1× |
| **BiCycle (N layers, 2 cycles)** | **2N − 2** | **N layers** | **≈ (2N−2)/N ×** |
| Original teacher (2N layers) | 2N | 2N layers | ≈ 2× |

**Concrete example** — 18-layer pre-trained model → 9-layer BiCycle model:

| | Effective Depth | Parameters | FLOPs per step |
|---|---|---|---|
| 9-layer baseline | 9 | 9 layers (1×) | 1× |
| **BiCycle (9 layers)** | **16** | **9 layers (1×)** | **≈ 1.78×** |
| 18-layer teacher | 18 | 18 layers (2×) | ≈ 2× |

In summary, BiCycle with 9 physical layers achieves **16 effective depth** (close to the 18-layer teacher) while using only **50% of the parameters** and **≈89% of the teacher's FLOPs** (16/18). Compared to a same-sized 9-layer baseline without recycling, BiCycle increases per-step computation by approximately 78% but gains a 1.78× deeper network with the same parameter budget.

## Layer Initialization via Cumulative Attention Diagonality

Before applying Group-wise Independent Recursion, the BiCycle model's layers must be initialized from a pre-trained ASR model through **Attention-aware Layer Grouping** and **Step-wise Initialization**.

We use **Cumulative Attention Diagonality (CAD)** analysis to identify which layers belong to the Phonetic Group vs. the Linguistic Group, and to determine which layers from the pre-trained model should be selected for step-wise initialization. CAD is a visualization method proposed in:

> Shim, Kyuhong, Jungwook Choi, and Wonyong Sung. *"Understanding the role of self attention for efficient speech recognition."* International Conference on Learning Representations. 2022.

The CAD analysis code is **not included** in this repository. Please refer to the original paper above for implementation details.

**The recommended pipeline is:**

1. Train or obtain a full-sized pre-trained Conformer model (e.g., 18 layers).
2. Run CAD analysis on the pre-trained model to perform Attention-aware Layer Grouping (Phonetic Group vs. Linguistic Group).
3. Perform Step-wise Initialization: select layers from the pre-trained model to initialize the BiCycle model (e.g., 9 physical layers from 18).
4. Apply Group-wise Independent Recursion so that the input passes through an effectively deeper network (e.g., 9 physical layers → 16 effective layers).
5. Optionally, apply Group-wise KD using the pre-trained model as Teacher and the BiCycle model as Student.

## Installation

This implementation is built on [NVIDIA NeMo](https://github.com/NVIDIA/NeMo). To use BiCycle, you need to clone NeMo and replace its source code with the files provided in this repository.

1. Clone the NeMo toolkit and install it in editable mode:

    ```bash
    git clone https://github.com/NVIDIA/NeMo
    cd NeMo
    pip install -e .
    ```

2. Initialize the BiCycle model's layers from a pre-trained Conformer using CAD analysis (see [Layer Initialization via Cumulative Attention Diagonality](#layer-initialization-via-cumulative-attention-diagonality)).

3. Replace the original Conformer encoder source file with the BiCycle version provided in this repository:

    ```bash
    cp /path/to/BiCycle_official/conformer_encoder.py \
       NeMo/nemo/collections/asr/parts/submodules/conformer_encoder.py
    ```

4. Configure the BiCycle parameters in `ConformerEncoder.__init__` to match your setup:
    - `bicycle_group_boundary`: the layer index where the Linguistic Group begins (default: 4)
    - `num_cycles_phonetic`: number of recursion cycles for the Phonetic Group (default: 2)
    - `num_cycles_linguistic`: number of recursion cycles for the Linguistic Group (default: 2)

5. Run your training or inference script as usual through NeMo.

## Code Structure

```
BiCycle_official/
├── conformer_encoder.py   # BiCycle Conformer encoder with Group-wise Independent Recursion
├── BiCycle_pic.png        # Architecture overview figure
└── README.md
```

