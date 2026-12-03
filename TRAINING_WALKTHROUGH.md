# FlowPlanner Training Walkthrough

A complete trace of what happens from the moment you run the training command to
when the first checkpoint is saved. No guessing - every detail is sourced from the
actual code.

---

## 0. The Command

```bash
bash flow_planner/run_script/launch_train.sh
```

That script does two things:

**1. Sets environment variables** (you fill these in before running):

| Variable | What it is |
|---|---|
| `CUDA_VISIBLE_DEVICES` | Which GPUs to use (default: 0–7, i.e. 8 GPUs) |
| `PROJECT_ROOT` | Path to this repo root |
| `SAVE_DIR` | Where checkpoints and logs are written |
| `TENSORBOARD_LOG_PATH` | Where TensorBoard event files go |
| `TRAINING_DATA` | Directory containing `.npz` data files |
| `TRAINING_JSON` | Path to a JSON file listing which `.npz` files to use |
| `WANDB_API_KEY` | Set to `null` by default (W&B disabled) |

**2. Launches the training process across 8 GPUs:**

```bash
python -m torch.distributed.run \
    --nnodes 1 \
    --nproc-per-node 8 \
    --standalone \
    ../trainer.py \
    --config-name flow_planner_standard
```

`torch.distributed.run` starts 8 identical Python processes (one per GPU). Each
process gets different environment variables automatically:
- `RANK` (global rank: 0–7)
- `LOCAL_RANK` (GPU index: 0–7, same as RANK here since it's single node)
- `WORLD_SIZE` = 8

All 8 processes run `trainer.py` in parallel with these env vars set.

---

## 1. Config Loading (Hydra)

`trainer.py` has the decorator:
```python
@hydra.main(version_base=None, config_path="script")
def trainer(cfg: DictConfig):
```

Hydra reads `flow_planner/script/flow_planner_standard.yaml` as the root config.
That file has a `defaults:` section which tells Hydra to pull in sub-configs and
merge them together:

```
flow_planner_standard.yaml
  └── model:              flow_planner/script/model/flow_planner.yaml
  └── core:               flow_planner/script/core/flow_matching.yaml
  └── data/dataset:       flow_planner/script/data/dataset/nuplan_data.yaml
  └── data/input_aug:     flow_planner/script/data/input_aug/input_aug.yaml
  └── normalization_stats: flow_planner/script/normalization_stats/waypoints_norm_stats.yaml
  └── recorder:           flow_planner/script/recorder/tensorboard.yaml
  └── optimizer:          flow_planner/script/optimizer/adamw.yaml
  └── scheduler:          flow_planner/script/scheduler/warmup_const.yaml
  └── ema:                flow_planner/script/ema/ema.yaml
```

The result is one big merged `cfg` object. Key values:

```
cfg.train.batch_size   = 2048
cfg.train.epoch        = 400
cfg.train.save_utd     = 20       ← save every 20 epochs
cfg.device             = "cuda"
cfg.seed               = 3402
cfg.num_workers        = 4
cfg.resume_path        = null     ← fresh run (no resume)
cfg.pretrained_checkpoint = null  ← no pretrained weights
```

Hydra also sets `cfg.save_dir` using the `SAVE_DIR` env var:
```
$SAVE_DIR/outputs/FlowPlannerTraining/flow_planner_standard/YYYY-MM-DD_HH-MM-SS/
```
This is where everything for this run gets saved.

---

## 2. trainer.py - Initialization Sequence

All 8 processes enter `trainer()`. Here is the order of operations:

### Step 1 - Set random seed
```python
set_seed(3402)
```
Sets `random`, `numpy`, and `torch` seeds identically on all 8 processes so weight
initialization is the same everywhere.

### Step 2 - DDP setup
```python
global_rank, local_rank, world_size = ddp_setup_universal(cfg=cfg)
```
Each process reads its own `RANK`, `LOCAL_RANK`, `WORLD_SIZE` env vars.
`init_process_group(backend='nccl')` is called - this establishes the GPU-to-GPU
communication ring (NCCL = NVIDIA's fast multi-GPU backend).
A `barrier()` ensures all 8 processes wait here until every one has connected.

After this:
- `global_rank` = 0–7 (which GPU this process owns)
- `local_rank`  = 0–7 (same on single node)
- `world_size`  = 8

Rank 0 is the "master" process - only it prints logs, saves models, etc.

### Step 3 - Build model
```python
model = instantiate(cfg.model)
```
Hydra reads `cfg.model` (which came from `flow_planner.yaml`) and constructs the
`FlowPlanner` object with all its sub-components:
- `FlowPlannerEncoder` (scene encoder)
- `FlowPlannerDecoder` (DiT decoder)
- `FlowODE` (flow matching sampler)
- `ModelInputProcessor` (data pre/post processor)
- `ObservationNormalizer`, `StateNormalizer`

All weights are randomly initialized (same on all GPUs due to the fixed seed).

Then:
```python
model = model.to(local_rank)          # move to this GPU
model = DDP(model, device_ids=[local_rank])  # wrap in DistributedDataParallel
```

`DDP` makes every GPU hold a full copy of the model. After each backward pass,
gradients are automatically averaged across all 8 GPUs before the weights are
updated - so all GPUs stay in sync.

### Step 4 - Build dataset and dataloader
```python
trainset = instantiate(cfg.data.dataset.train)
```
Creates a `NuPlanDataset`. It reads the JSON file at `$TRAINING_JSON` to get a
list of `.npz` filenames, and will load them from `$TRAINING_DATA/`.

```python
trainsampler = DistributedSampler(trainset, num_replicas=8, rank=global_rank)
trainloader  = DataLoader(trainset, sampler=trainsampler,
                          batch_size=2048 // 8,   # = 256 per GPU
                          num_workers=4,
                          collate_fn=collect_batch)
```

The `DistributedSampler` divides the dataset into 8 non-overlapping slices - GPU 0
sees slice 0, GPU 1 sees slice 1, etc. So the effective batch size across all GPUs
is `256 × 8 = 2048`.

### Step 5 - Build optimizer
```python
optimizer = AdamW(model.get_optimizer_params(), lr=1e-4)
```
`get_optimizer_params()` returns the encoder and decoder parameters separately so
they can have different learning rates if needed (currently both use `1e-4`).

### Step 6 - Build LR scheduler
```python
scheduler = CosineAnnealingWarmUpRestarts(epoch=400, warm_up_epoch=5)
```
For the first 5 epochs: lr ramps up linearly from 0 to `1e-4`.
After epoch 5: lr follows a cosine annealing curve, decaying to ~0 by epoch 400.

### Step 7 - Build EMA
```python
ema = instantiate(cfg.ema, model=model)
```
EMA (Exponential Moving Average) maintains a shadow copy of the model weights
that changes slowly. After training, the EMA weights generalize better than
the raw weights.

The EMA update rule applied after each batch:
```
ema_weight = decay * ema_weight + (1 - decay) * current_weight
```
At inference (simulation), the EMA weights are loaded - not the raw model weights.

### Step 8 - Build core
```python
core = instantiate(cfg.core)
```
Creates `FlowMatchingCore` with:
- `input_aug`: `NuPlanAugment` (data augmentation, 50% probability)
- `loss_weights`: `{ego_planning_loss: 1.0, consistency_loss: 0.5}`

### Step 9 - Build recorder
```python
recorder_dict['tensorboard'] = TensorboardRecorder(save_path=TENSORBOARD_LOG_PATH)
```
Opens a TensorBoard `SummaryWriter`. Only rank 0 writes anything.

---

## 3. The Training Loop

```
for epoch in range(0, 400):
    for batch in trainloader:
        [one training step]
    [end of epoch]
```

### trainsampler.set_epoch(epoch)

Called once per epoch. This changes the random shuffling so each epoch sees the
data in a different order. Without this, every epoch would shuffle identically.

### Per-batch step (inside the inner loop)

#### a) Load a batch

`__getitem__` in `NuPlanDataset` is called for each sample:

```python
data = np.load("$TRAINING_DATA/some_file.npz")
```

The `.npz` file contains pre-processed arrays saved during dataset preprocessing.
Each field:

| Field | Shape | Contents |
|---|---|---|
| `ego_agent_past` | `(21, 14)` | Ego vehicle: 21 past timesteps × 14 features |
| `ego_current_state` | `(16,)` | Current ego state (16 features) |
| `ego_agent_future` | `(80, 3)` | Ground-truth future: 80 steps × (x, y, heading) |
| `neighbor_agents_past` | `(32, 21, 11)` | Up to 32 agents × 21 past steps × 11 features |
| `neighbor_agents_future` | `(0, 80, 3)` | Neighbor future (0 = not predicting neighbors) |
| `lanes` | `(70, 20, 12)` | 70 lane polylines × 20 points × 12 features |
| `lanes_speed_limit` | `(70, 1)` | Speed limit per lane |
| `lanes_has_speed_limit` | `(70, 1)` | Whether speed limit is valid |
| `route_lanes` | `(25, 20, 12)` | Ego's route lanes |
| `static_objects` | `(5, 10)` | Static obstacles |

These are wrapped into a `NuPlanDataSample` dataclass (unbatched, `batched=False`).

`collect_batch` then stacks 256 samples into one batched `NuPlanDataSample`
(all tensors get a batch dimension prepended).

```python
data = data.to(cfg.device)   # move all tensors to this GPU
```

#### b) Data augmentation (inside core.train_step)

```python
data = self.input_aug(data)
```

`NuPlanAugment` applies `StatePerturbation` with 50% probability. It randomly
rotates and translates the scene so the model doesn't overfit to a specific
ego-centric coordinate frame.

#### c) Model forward pass (train mode)

```python
prediction, loss_dict = model(data, mode='train')
```

This calls `FlowPlanner.forward_train(data)`. Full trace:

**i) Generate CFG flags**
```python
roll_dice = torch.rand((B, 1))   # B = 256
cfg_flags = (roll_dice > 0.3).int()
# 70% of samples: cfg_flags=1 (conditioned, neighbors are visible)
# 30% of samples: cfg_flags=0 (unconditioned, neighbors are masked)
```
This is classifier-free guidance (CFG) training. By randomly masking out
neighboring agents 30% of the time, the model learns both a conditioned and
unconditioned distribution. At inference this enables guidance.

**ii) Prepare model input**
```python
model_inputs, gt = self.data_processor.sample_to_model_input(data, ...)
```
`ModelInputProcessor` does:
1. Normalizes observations (`ObservationNormalizer` - zero-means the agent positions)
2. Normalizes future states (`StateNormalizer`)
3. Converts heading from angle to `(cos, sin)` → state becomes 4D: `(x, y, cos_h, sin_h)`
4. Builds `gt` (ground truth) tensor: current state prepended to future states
   - Shape: `(B, 1, 81, 4)` - batch × 1 agent × (1 current + 80 future steps) × 4 dims

For CFG-masked samples, neighbor trajectories are zeroed out.

**iii) Encode the scene**
```python
encoder_outputs = self.encoder(neighbors, lanes, static, routes, ...)
```
`FlowPlannerEncoder` processes all scene elements:
- `AgentFusionEncoder`: runs a mixer over each agent's 21-step history → `(B, 32, 192)` tokens
- `StaticFusionEncoder`: encodes 5 static objects → `(B, 5, 192)` tokens
- `LaneFusionEncoder`: runs a mixer over each lane's 20 polyline points → `(B, 70, 192)` tokens
- `RouteEncoder`: encodes the 25 route lanes → `(B, 256)` single conditioning vector

Also computes `token_dist`: a `(B, 114, 114)` matrix of spatial distances
between all tokens, used for distance-weighted attention in the decoder.

Output is a dict: `{encodings, masks, routes_cond, token_dist}`.

**iv) Sample from the flow path (add noise)**
```python
noised_traj, target, t = self.flow_ode.sample(gt[:, :, 1:, :], 'x_start')
```

Flow matching adds noise to the ground-truth trajectory:

- `x_0` = random Gaussian noise (same shape as trajectory)
- `x_1` = clean ground-truth trajectory (normalized)
- `t` = random timestep sampled from Beta(1.0, 1.5) distribution (biased toward small t, i.e. noisy samples)
- `x_t = t * x_1 + (1 - t) * x_0`  ← the CondOT interpolation formula

The model is trained to predict `x_1` (the clean trajectory) given `x_t` and `t`.

Shape: `noised_traj` = `(B, 1, 80, 4)`, `target` = `(B, 1, 80, 4)`, `t` = `(B,)`

**v) Chunk the trajectory into action tokens**
```python
noised_traj_tokens = traj_chunking(noised_traj, action_len=20, action_overlap=10)
noised_traj_tokens = torch.cat(noised_traj_tokens, dim=1)
```
The 80-step trajectory is split into 7 overlapping chunks of 20 steps each:

```
chunk 0: steps  0–19
chunk 1: steps 10–29
chunk 2: steps 20–39
chunk 3: steps 30–49
chunk 4: steps 40–59
chunk 5: steps 50–69
chunk 6: steps 60–79
```

Result: `(B, 7, 20, 4)` - 7 action tokens, each covering 2 seconds.
The same chunking is applied to `target`.

**vi) Decoder forward pass**
```python
prediction = self.decoder(noised_traj_tokens, t, **encoder_outputs)
```
`FlowPlannerDecoder` runs:
1. Project action tokens: `(B, 7, 80)` → `(B, 7, 256)` via MLP
2. Run `FlowPlannerDiT`: joint attention over 3 modalities in each of 4 blocks
   - Modality 1: agents+static tokens `(B, 37, 192)`
   - Modality 2: lane tokens `(B, 70, 192)`
   - Modality 3: ego action tokens `(B, 7, 256)`
   - Conditioning via AdaptiveLayerNorm: `time_emb + route_emb [+ action_pe + cfg_emb]`
3. `PostFusion`: ego tokens cross-attend to agent+lane tokens
4. `FinalLayer`: project back to `(B, 7, 20, 4)` action predictions

Output: `prediction` = `(B, 7, 20, 4)` - predicted clean trajectory tokens.

#### d) Loss computation

```python
# MSE between prediction and target (both are chunked clean trajectories)
batch_loss = MSELoss(prediction, target_tokens)   # (B, 7, 20, 4)

ego_planning_loss = batch_loss.sum(dim=-1).mean()  # scalar

# Consistency loss: penalizes discontinuities at chunk boundaries
# For each adjacent pair of chunks, the overlapping 10 steps should match
consistency_loss = mean over pairs of:
    MSE(prediction[i, -10:], prediction[i+1, :10])   # scalar
```

Back in `FlowMatchingCore.train_step`:
```python
total_loss = 1.0 * ego_planning_loss + 0.5 * consistency_loss
```

The `0.5` weight for consistency loss comes from `flow_matching.yaml`.

#### e) Backward pass

```python
optimizer.zero_grad()
total_loss.backward()
```

PyTorch computes gradients for all model parameters.
DDP automatically calls `all_reduce` across the 8 GPUs - each GPU's gradients are
summed and divided by 8 so every GPU gets the same average gradient.

```python
nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
```
Clips any gradient whose norm exceeds 5 to prevent exploding gradients.

#### f) Optimizer step

```python
optimizer.step()
```
AdamW updates every parameter using the averaged gradients.
All 8 GPUs now have identical weights.

#### g) EMA update

```python
ema.update(model)
```
The shadow EMA copy is updated:
```
ema_weight = decay * ema_weight + (1 - decay) * current_weight
```
EMA is maintained only on rank 0's copy; it's never used during training itself.

---

## 4. End of Epoch

After all 256-sample-per-GPU batches are processed:

### LR scheduler step
```python
scheduler.step()
```
Advances the cosine annealing curve by 1 epoch. The new LR takes effect on the
next epoch's optimizer.

### Loss averaging and syncing
```python
epoch_loss = average of all batch losses this epoch
reduce_and_average_losses(epoch_loss)   # all_reduce across 8 GPUs
```
Each GPU computed loss on its own data slice. This averages those losses across
GPUs so the logged loss reflects the true dataset loss.

### Logging (rank 0 only)
```python
recorder.record_loss(epoch_loss, epoch+1)   # writes to TensorBoard
recorder.record_loss(epoch_lr, epoch+1)     # logs current LR
```

### Checkpoint saving (rank 0 only, every 20 epochs)
```python
save_model(model, optimizer, scheduler, save_dir, epoch, loss, wandb_id, ema)
```

Two files are written:

**`latest.pth`** - always overwritten, used for resuming:
```python
{
    'epoch':          epoch + 1,
    'model':          model.state_dict(),       # raw DDP model weights
    'ema_state_dict': ema.state_dict(),         # EMA shadow weights ← used at inference
    'optimizer':      optimizer.state_dict(),
    'schedule':       scheduler.state_dict(),
    'loss':           train_loss,
    'wandb_id':       None
}
```

**`model_epoch_N_trainloss_X.pth`** - permanent snapshot, saved once
`epoch+1 >= save_every_since` (default: epoch 0, so every checkpoint gets a
permanent copy too).

---

## 5. Full Timeline Summary

```
bash launch_train.sh
    │
    ├─ set env vars (TRAINING_DATA, SAVE_DIR, etc.)
    │
    └─ torch.distributed.run spawns 8 processes
           │
           ├─ Hydra merges all YAML configs into cfg
           ├─ set_seed(3402) - same on all GPUs
           ├─ DDP setup - GPUs connect via NCCL
           ├─ build model    (FlowPlanner on each GPU)
           ├─ model → GPU, wrap in DDP
           ├─ build dataset  (NuPlanDataset, DistributedSampler)
           ├─ build optimizer (AdamW, lr=1e-4)
           ├─ build scheduler (cosine warmup, 5 epochs)
           ├─ build EMA
           ├─ build core     (FlowMatchingCore)
           └─ build recorder (TensorBoard)
                  │
    ┌─────────────▼──────────────────────────────────┐
    │  for epoch in 0..399:                          │
    │      trainsampler.set_epoch(epoch)             │
    │      model.train()                             │
    │                                                │
    │      for batch in trainloader:                 │
    │          data = load 256 npz samples per GPU   │
    │          data.to(cuda)                         │
    │          data = augment(data)        ← 50% aug │
    │          prediction, loss = model(data,'train')│
    │              ├─ cfg_flags (30% mask neighbors) │
    │              ├─ normalize observations         │
    │              ├─ encode scene (encoder)         │
    │              ├─ add noise (flow ODE sample)    │
    │              ├─ chunk trajectory (7 tokens)    │
    │              └─ decode (DiT forward)           │
    │          total_loss = 1.0*plan + 0.5*consist   │
    │          total_loss.backward()                 │
    │          DDP all_reduce gradients (8 GPUs)     │
    │          clip_grad_norm (max=5)                │
    │          optimizer.step()                      │
    │          ema.update()                          │
    │                                                │
    │      scheduler.step()                          │
    │      reduce_and_average_losses (8 GPUs)        │
    │      [rank 0] log to TensorBoard               │
    │      [rank 0, every 20 epochs] save checkpoint │
    └────────────────────────────────────────────────┘
           │
    Training finished → destroy process group
```

---

## 6. What Each Config File Does

| File | What it controls |
|---|---|
| `flow_planner_standard.yaml` | Top-level: batch size, epochs, save frequency, paths |
| `model/flow_planner.yaml` | Model architecture: dims, layers, action_len, CFG params |
| `core/flow_matching.yaml` | Loss weights, augmentation settings |
| `data/dataset/nuplan_data.yaml` | Which data to load, how many neighbors, future length |
| `optimizer/adamw.yaml` | Learning rate (`1e-4`) |
| `scheduler/warmup_const.yaml` | 5-epoch warmup + cosine annealing over 400 epochs |
| `ema/ema.yaml` | EMA decay rate |
| `recorder/tensorboard.yaml` | TensorBoard log path |
| `normalization_stats/waypoints_norm_stats.yaml` | Mean/std for trajectory normalization |

---

## 7. Hierarchical Call Trace (file:line reference)

The exact call chain from the shell command to the final checkpoint, with line
numbers from the source files.

---

### STARTUP

```
1.  launch_train.sh:11  →  python -m torch.distributed.run ... trainer.py
```
> Spawns 8 identical Python processes (one per GPU). PyTorch's launcher injects
> `RANK`, `LOCAL_RANK`, `WORLD_SIZE=8` as env vars for each process.
> All 8 enter the same `trainer.py` - they diverge only in which data slice they own.

```
    1.1  trainer.py:177  →  trainer()
```
> `@hydra.main` fires before the function body: reads
> `flow_planner_standard.yaml` and all sub-configs, merges into one `cfg` object.
> Everything configurable (batch size, LR, model dims) is now in `cfg`.

```
    1.2  trainer.py:33   →  set_seed(3402)
```
> Seeds `random`, `numpy`, `torch` identically on all 8 processes so all GPUs
> start with the same random weights.

```
    1.3  trainer.py:35   →  ddp_setup_universal()  [ddp.py:9]
         ddp.py:42       →  init_process_group(backend='nccl')
         ddp.py:43       →  torch.distributed.barrier()
```
> Each process reads its `RANK`/`LOCAL_RANK`/`WORLD_SIZE` env vars.
> NCCL opens a GPU-to-GPU communication ring.
> `barrier()` holds all 8 here until every one has connected.

```
    1.4  trainer.py:51   →  instantiate(cfg.model)  →  FlowPlanner.__init__()  [flow_planner.py:16]
```
> Builds the full model from the YAML: encoder, decoder, flow ODE,
> input processor. All weights are randomly initialized (same on all GPUs).
> Then:
> - `model.to(local_rank)` - moves tensors to this GPU's VRAM
> - `DDP(model)` - wraps so gradients are averaged after every backward pass

```
    1.5  trainer.py:64   →  instantiate(cfg.data.dataset.train)  →  NuPlanDataset.__init__()  [nuplan.py:194]
```
> Reads the JSON at `$TRAINING_JSON` - just a list of `.npz` filenames.
> Nothing is loaded from disk yet.

```
    1.6  trainer.py:66   →  DataLoader(collate_fn=collect_batch)  [collect.py:7]
```
> `DistributedSampler` gives each GPU a disjoint slice of the dataset.
> Per-GPU batch = `2048 ÷ 8 = 256`. `collect_batch` is the custom collate
> function that turns 256 individual `NuPlanDataSample` objects into one batched sample.

```
    1.7  trainer.py:70   →  AdamW.__init__()
```
> `get_optimizer_params()` returns encoder + decoder params as separate groups.
> Starting LR = `1e-4`.

```
    1.8  trainer.py:74   →  CosineAnnealingWarmUpRestarts.__init__()  [warmup_const.yaml → warm_up_epoch:5]
```
> Epochs 0–4: LR ramps linearly `0 → 1e-4` (warmup).
> Epoch 5 onward: LR follows cosine curve decaying to ~0 by epoch 400.

```
    1.9  trainer.py:78   →  EMA.__init__(model=model)
```
> Creates a shadow copy of all weights. Updates slowly after each batch:
> `ema = decay × ema + (1 - decay) × current`. Inference uses EMA weights.

```
    1.10 trainer.py:82   →  FlowMatchingCore.__init__()  [flow_matching_core.py:11]
```
> Stores the augmentation pipeline (`NuPlanAugment`) and loss weights
> (`ego_planning_loss: 1.0`, `consistency_loss: 0.5`).

---

### ── EPOCH LOOP ──

```
2.  trainer.py:114  →  trainsampler.set_epoch(epoch)
```
> Re-seeds the sampler shuffle so each epoch sees data in a different order.

---

### ── BATCH LOOP ──

```
3.  trainer.py:123  →  for data in trainloader:
```
> 4 DataLoader worker processes call `__getitem__` in parallel to pre-fetch
> the next batch while the GPU is busy with the current one.

```
    3.1  nuplan.py:233   →  NuPlanDataset.__getitem__()
         nuplan.py:244   →  np.load(data_path)
```
> Opens one `.npz` file - one pre-processed driving scenario. Loads all arrays
> and wraps them in an unbatched `NuPlanDataSample`:
>
> | Field | Shape | What |
> |---|---|---|
> | `ego_agent_past` | `(21, 14)` | Ego: 21 past steps × 14 features |
> | `ego_current_state` | `(16,)` | Current ego position/velocity/heading |
> | `ego_agent_future` | `(80, 3)` | GT future: 80 steps × (x, y, heading) |
> | `neighbor_agents_past` | `(32, 21, 11)` | Up to 32 agents × 21 past steps |
> | `lanes` | `(70, 20, 12)` | 70 lane polylines × 20 points each |
> | `route_lanes` | `(25, 20, 12)` | The ego's planned route lanes |
> | `static_objects` | `(5, 10)` | Parked cars, obstacles, crosswalks |

```
    3.2  collect.py:7    →  collect_batch()
         collect.py:26   →  torch.stack([...], dim=0)   # per field
         collect.py:31   →  NuPlanDataSample(**batch)
```
> Iterates every field in `NuPlanDataSample` and `stack`s 256 single-sample
> tensors into one batched tensor with `B=256` as the first dimension.

```
4.  trainer.py:124  →  NuPlanDataSample.to(device)  [nuplan.py:81]
```
> Moves every tensor field from CPU RAM to this GPU's VRAM.

---

### ── TRAIN STEP ──

```
5.  trainer.py:125  →  FlowMatchingCore.train_step()  [flow_matching_core.py:24]
```

```
    5.1  flow_matching_core.py:26  →  NuPlanAugment.__call__()  [nuplan_augmentation.py:11]
         nuplan_augmentation.py:14 →  StatePerturbation.__call__()  [state_aug.py:130]
```
> Data augmentation runs on-GPU (50% probability per sample):

```
        5.1.1  state_aug.py:131  →  StatePerturbation.augment()  [state_aug.py:150]
```
> Randomly perturbs ego's current position/heading within small bounds
> (e.g. ±0.75 m lateral, ±0.2 rad heading). Forces the model to correct
> from slightly off-center positions. Only runs when `|v| > 2 m/s`.

```
        5.1.2  state_aug.py:132  →  StatePerturbation.refine_future_trajectory()  [state_aug.py:302]
```
> After perturbing the current state the original GT future no longer starts
> smoothly. Replaces the first 20 future steps with a **quintic spline**
> that connects the perturbed state to the original future while matching
> position, velocity, and acceleration at both ends.

```
        5.1.3  state_aug.py:140  →  StatePerturbation.centric_transform()  [state_aug.py:236]
```
> Rotates and translates the entire scene so ego is at the origin facing +x.

```
            5.1.3.1  state_aug.py:242  →  get_transform_matrix_batch()  [state_aug.py:220]
```
> Builds a `(B, 2, 2)` rotation matrix from ego's `(cos_h, sin_h)`.

```
            5.1.3.2  state_aug.py:245–298  →  vector_transform()  [state_aug.py:20]
```
> Applied to every `(x, y)` pair in the scene: subtract ego position,
> then rotate by the matrix. Covers ego, neighbors, lanes, routes, static.

```
            5.1.3.3  state_aug.py:257,272  →  heading_transform()  [state_aug.py:34]
```
> Rotates heading angles for ego_future and neighbor_future by the same matrix.

---

```
    5.2  flow_matching_core.py:27  →  FlowPlanner.forward()  [flow_planner.py:115]
         flow_planner.py:117       →  FlowPlanner.forward_train()  [flow_planner.py:121]
```

```
        5.2.1  flow_planner.py:134–135  →  CFG flag generation
```
> ```python
> roll_dice  = torch.rand((B, 1))
> cfg_flags  = (roll_dice > 0.3).int()   # 1 = conditioned, 0 = masked
> ```
> 70% of samples keep neighbors visible; 30% have neighbors zeroed out.
> This is **classifier-free guidance** training - the model learns both a
> full-context and a "no context" distribution simultaneously.

```
        5.2.2  flow_planner.py:136  →  prepare_model_input()  [flow_planner.py:56]
               flow_planner.py:62–67    →  neighbor masking (cfg_flags=0 rows)
               input_preprocess.py:40–55→  ObservationNormalizer + build model_inputs dict
               input_preprocess.py:57–86→  heading → (cos, sin); gt shape (B,1,81,4); StateNormalizer
```
> Normalizes the scene, masks neighbors for unconditioned samples, converts
> heading to (cos, sin) so state is 4D: `(x, y, cos_h, sin_h)`.
> GT tensor: `(B, 1, 81, 4)` = batch × 1 ego × (1 current + 80 future) × 4.

```
        5.2.3  flow_planner.py:138  →  extract_encoder_inputs()  [flow_planner.py:92]
```
> Picks the 6 scene tensors the encoder needs from the flat model_inputs dict.

```
        5.2.4  flow_planner.py:139  →  FlowPlannerEncoder.forward()  [encoder.py:76]
```

```
            5.2.4.1  encoder.py:83  →  AgentFusionEncoder.forward()
```
> `neighbor_past (B,32,21,11)` → temporal MLP-Mixer over 21-step history
> → `(B, 32, 192)` - one 192-dim token per agent.

```
            5.2.4.2  encoder.py:84  →  StaticFusionEncoder.forward()
```
> `static (B,5,10)` → `(B, 5, 192)` static object tokens.

```
            5.2.4.3  encoder.py:85  →  LaneFusionEncoder.forward()
```
> `lanes (B,70,20,12)` → MLP-Mixer over 20 polyline points
> + speed limit + traffic signal embeddings → `(B, 70, 192)`.

```
            5.2.4.4  encoder.py:95–107  →  encoding_process()  ×3
```
> Adds 2D positional embeddings (projected to 192-dim) to each token so
> the model knows where in the scene each token lives.

```
            5.2.4.5  encoder.py:109  →  RouteEncoder.forward()
```
> `routes (B,25,20,12)` → encodes 25 route lanes and collapses to a single
> `(B, 256)` route conditioning vector - "where the car needs to go."

```
        5.2.5  flow_planner.py:141  →  extract_decoder_inputs()  [flow_planner.py:104]
```
> Packs encoder outputs + cfg_flags into `model_extra` dict for the decoder.

```
        5.2.6  flow_planner.py:144  →  FlowODE.sample()  [flow_ode.py:29]
```

```
            5.2.6.1  flow_ode.py:31  →  TimeSampler.sample(B)
```
> Samples `t ∈ (0,1)` per sample from Beta(1.0, 1.5) - biased toward
> small t (noisier inputs), focusing training on the hard denoising regime.

```
            5.2.6.2  flow_ode.py:32  →  torch.randn_like(x_data)   →  x_0
```
> Pure Gaussian noise, same shape as the clean trajectory `(B, 1, 80, 4)`.

```
            5.2.6.3  flow_ode.py:33  →  CondOT path.sample()
```
> Interpolates between noise and clean data:
> ```
> x_t = t * x_1 + (1 - t) * x_0
> ```
> `t=0` → pure noise; `t=1` → clean trajectory.
> Target = `x_1` (clean). Model learns to predict clean from noised.

```
        5.2.7  flow_planner.py:145  →  traj_chunking(noised_traj)  [traj_tool.py:3]
               flow_planner.py:147  →  traj_chunking(target)
```
> Splits 80-step trajectory into 7 overlapping 20-step chunks
> (`action_len=20, action_overlap=10`):
> ```
> chunks 0–6: steps 0–19, 10–29, 20–39, 30–49, 40–59, 50–69, 60–79
> ```
> After `torch.cat` → `(B, 7, 20, 4)` for both noised and target.

```
        5.2.8  flow_planner.py:150  →  FlowPlannerDecoder.forward()  [decoder.py:98]
```

```
            5.2.8.1  decoder.py:121–122  →  cfg_embedding()
```
> Learnable 256-dim embedding lookup for cfg_flags (0 or 1).
> Tells the DiT whether scene context was masked. Shape: `(B, 1, 256)`.

```
            5.2.8.2  decoder.py:126  →  preproj()
```
> MLP: flattens action tokens `(B, 7, 80)` → projects to `(B, 7, 256)`.
> (80 = action_len × state_dim = 20 × 4.)

```
            5.2.8.3  decoder.py:130  →  t_embedder()
```
> Sinusoidal time embedding: scalar `t ∈ (0,1)` → `(B, 1, 256)`.
> Tells the DiT how much noise is in the current input.

```
            5.2.8.4  decoder.py:134  →  y = time_cond + routes_cond + action_pe + cfg_embedding
```
> All 4 conditioning signals summed into one `(B, 7, 256)` vector.
> This vector modulates every DiT block via AdaptiveLayerNorm.

```
            5.2.8.5  decoder.py:136  →  FlowPlannerDiT.forward()  [decoder.py:251]
```
> Runs `depth=4` transformer blocks. Each block  - 
> `FlowPlannerDiTBlock.forward()` [decoder.py:202] - operates on
> 3 modalities simultaneously:
>
> | Modality | Shape | Dim |
> |---|---|---|
> | agents + static | `(B, 37, 192)` | 192 |
> | lanes | `(B, 70, 192)` | 192 |
> | ego trajectory | `(B, 7, 256)` | 256 |

```
                5.2.8.5.1  decoder.py:222  →  JointAttention.forward()
```
> All 3 modality sequences are concatenated and attend to each other in
> one attention operation. `token_dist` biases attention weights so
> spatially closer tokens attend more strongly.

```
                5.2.8.5.2  decoder.py:228  →  FeedForward.forward()  ×3
```
> Position-wise MLP applied independently to each modality's tokens.
> Both attention and FFN are gated by AdaptiveLayerNorm conditioned on `y`.

```
            5.2.8.6  decoder.py:154  →  PostFusion.forward()
```
> Ego trajectory tokens cross-attend to agent + lane tokens one final time
> after the DiT stack.

```
            5.2.8.7  decoder.py:156  →  FinalLayer.forward()
```
> Projects ego tokens `(B, 7, 256)` → `(B, 7, 80)`, reshapes to
> `(B, 7, 20, 4)` - the predicted clean trajectory.

---

### ── LOSS ──

```
6.1  flow_planner.py:153  →  nn.MSELoss(prediction, target_tokens)   →  (B, 7, 20, 4)
```
> Element-wise squared error between predicted and clean trajectory tokens.

```
6.2  flow_planner.py:156  →  torch.sum(batch_loss, dim=-1).mean()    →  ego_planning_loss
```
> Sums over state dims `(x, y, cos_h, sin_h)`, then averages over
> all samples, chunks, and steps → single scalar.

```
6.3  flow_planner.py:160  →  MSE(overlap regions)                    →  consistency_loss
```
> For each pair of adjacent chunks, the 10 overlapping steps should agree.
> ```
> MSE( prediction[i, last 10 steps], prediction[i+1, first 10 steps] )
> ```
> Averaged over all 6 adjacent pairs. Prevents discontinuous jumps at boundaries.

```
6.4  flow_matching_core.py:29  →  total_loss = 1.0 × planning + 0.5 × consistency
```

---

### ── BACKWARD ──

```
7.1  trainer.py:126  →  optimizer.zero_grad()
```
> Clears accumulated gradients from the previous batch.

```
7.2  trainer.py:127  →  total_loss.backward()
```
> PyTorch walks the computation graph, computing `∂loss/∂weight`.
> **DDP intercepts this**: as gradients are computed per layer, `all_reduce`
> is called in the background - gradients are summed across all 8 GPUs and
> divided by 8. Every GPU ends up with the same average gradient.

```
7.3  trainer.py:129  →  clip_grad_norm_(params, max_norm=5)
```
> If the global gradient norm exceeds 5, all gradients are scaled down
> proportionally. Guards against instability during early training.

```
7.4  trainer.py:131  →  optimizer.step()
```
> AdamW updates every parameter. All 8 GPUs do this identically
> (same averaged gradient, same weights) - they stay in sync.

```
7.5  trainer.py:133  →  ema.update(model)
```
> `ema_weight = decay × ema_weight + (1 - decay) × current_weight`
> EMA weights change slowly, averaging out per-batch noise.
> These are the weights used at inference / simulation time.

---

### ── END OF EPOCH ──

```
8.1  trainer.py:142  →  scheduler.step()
```
> Advances the cosine annealing curve by 1 epoch. New LR takes effect
> from the next epoch onward.

```
8.2  trainer.py:145  →  epoch_loss = average of all batch losses
     trainer.py:148  →  reduce_and_average_losses()  [ddp.py:92]
                         dist.all_reduce(loss_tensor, op=SUM)
```
> Each GPU accumulated losses over its own data slice; `all_reduce` sums
> across all 8 GPUs then divides by 8 → true dataset-average loss.

```
8.3  trainer.py:153–156  →  recorder.record_loss()   [rank 0 only]
```
> Writes `ego_planning_loss`, `consistency_loss`, `total_loss`, and
> current LR to TensorBoard as scalars for this epoch.

```
8.4  trainer.py:159–164  →  save_model()  [save_model.py:5]   [rank 0, every 20 epochs]
```
> Writes `latest.pth` (always overwritten, for resuming) containing:
> ```python
> {
>     'epoch':          epoch + 1,
>     'model':          model.state_dict(),      # raw DDP weights
>     'ema_state_dict': ema.state_dict(),        # ← used at inference
>     'optimizer':      optimizer.state_dict(),
>     'schedule':       scheduler.state_dict(),
>     'loss':           train_loss,
> }
> ```
> Also writes a permanent snapshot `model_epoch_N_trainloss_X.pth`.
