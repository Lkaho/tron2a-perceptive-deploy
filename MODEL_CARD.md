# Model Card — TRON2 RL deployment policies

> **Status:** every entry below is a **template** with `⚠ TO CONFIRM`
> placeholders. The model owner and legal must complete each field
> before the first public release. Do **not** cut a public tag while
> any `⚠ TO CONFIRM` remains.

This document covers the six ONNX weight files checked into
`controllers/model/` in this repository, and the two of the terrain
policy on this branch. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) §2 for the
license-status summary; this file is the operational / behavioral
model card.

## Model index

| ID | Path | Size (bytes) | SHA-256 | Role |
|----|------|-------------:|---------|------|
| `SF_TRON2A/policy.onnx`  | `controllers/model/SF_TRON2A/policy.onnx`  | 791 050 | `0b353a087c912c33b9ba690560f3501cf7bf2bf25fde91c07ee2bdfb36502d3a` | Policy network for `SF_TRON2A` (sole-ankle biped) |
| `SF_TRON2A/encoder.onnx` | `controllers/model/SF_TRON2A/encoder.onnx` | 588 998 | `5f7e2b8865fda7c284f0dd98b79f5c1d78935c83cbf43bf311d768154937111e` | Observation encoder for `SF_TRON2A` |
| `WF_TRON2A/policy.onnx`  | `controllers/model/WF_TRON2A/policy.onnx`  | 770 148 | `3000df452681056738a15b46fa67f4f8436b34bbb6dcc6b22fa08b1b1f8dd071` | Policy network for `WF_TRON2A` (wheeled-foot biped) |
| `WF_TRON2A/encoder.onnx` | `controllers/model/WF_TRON2A/encoder.onnx` | 503 276 | `507d0630d78873f7aabfeab4eae9d7669610d709fcc903c4296d1908da54b3e7` | Observation encoder for `WF_TRON2A` |
| `DASF_TRON2A/policy.onnx`  | `controllers/model/DASF_TRON2A/policy.onnx`  | 863 234 | `473bae82c4b09420f1013c37b234ab7475c0183b0e7f79df50c72f744b5fa0ca` | Policy network for `DASF_TRON2A` (dual-arm sole-foot humanoid) |
| `DASF_TRON2A/encoder.onnx` | `controllers/model/DASF_TRON2A/encoder.onnx` | 852 848 | `31ff1f3f756298421c3d88e075103e5e9ada560573200f1ab42644ca7d14be51` | Observation encoder for `DASF_TRON2A` |
| `WF_TRON2A_PERCEPTIVE/policy.onnx` | `controllers/model/WF_TRON2A_PERCEPTIVE/policy.onnx` | 2 176 495 | `e9abafd170f3bd0e4d2d7e6956b0ae2ee68bd1306a15c48a43d3caa057e68858` | Terrain policy for `WF_TRON2A` (this branch only) |
| `WF_TRON2A_PERCEPTIVE/elevation.onnx` | `controllers/model/WF_TRON2A_PERCEPTIVE/elevation.onnx` | 1 913 439 | `74f54f91f1055c9f9cebbcece3154b5d5e8b33b7826026e98e84bca9d776a181` | Depth frame to height map, for the policy above |

SF/WF SHA-256 values were recorded 2026-07-16. Those four blobs are byte-identical to
`tron2-rl-deploy-ros/tron2_controllers/config/{SF,WF}_TRON2A/policy/{policy,encoder}.onnx`
in the sibling repository — this file **and** that repo's
`THIRD_PARTY_NOTICES.md §3` must be updated together.

DASF size and SHA-256 values were recorded from the working tree on
2026-08-20. No sibling-repository equivalence or training provenance
is asserted for those two files.

Consumed by:

- `SF_TRON2A/*` → `controllers/SolefootController.py`
- `WF_TRON2A/*` → `controllers/WheelfootController.py`
- `DASF_TRON2A/*` → `controllers/DASFController.py`
- `WF_TRON2A_PERCEPTIVE/*` → `controllers/PerceptiveWheelfootController.py`

---

## SF_TRON2A/policy.onnx

- **Path:** `controllers/model/SF_TRON2A/policy.onnx`
- **Size / SHA-256:** 791 050 B — `0b353a087c912c33b9ba690560f3501cf7bf2bf25fde91c07ee2bdfb36502d3a`
- **Checkpoint id / hash:** ⚠ TO CONFIRM (map SHA-256 above to the internal training-run checkpoint id)
- **Training run (framework, commit, date):** ⚠ TO CONFIRM
- **Training data description:** ⚠ TO CONFIRM (simulator + domain
  randomization ranges, or real-world logs, or both — with data
  license status)
- **Evaluation:** ⚠ TO CONFIRM (sim benchmark; real-hardware velocity
  tracking, joint-limit safety, thermal envelope)
- **Intended use:** locomotion control for the `SF_TRON2A`
  (sole-ankle) variant, driven at the tick rate configured in
  `controllers/model/SF_TRON2A/params.yaml`, on a robot suspended /
  mounted for initial bring-up.
- **Out-of-scope use:** any hardware variant other than `SF_TRON2A`;
  any operating envelope outside the training / evaluation
  distribution; unsuspended operation before the operator has
  confirmed the target behavior.
- **Known limitations:** ⚠ TO CONFIRM
- **Redistribution status:** Apache-2.0, the same license as the code

## SF_TRON2A/encoder.onnx

- **Path:** `controllers/model/SF_TRON2A/encoder.onnx`
- **Size / SHA-256:** 588 998 B — `5f7e2b8865fda7c284f0dd98b79f5c1d78935c83cbf43bf311d768154937111e`
- **Checkpoint id / hash:** ⚠ TO CONFIRM
- **Training run:** ⚠ TO CONFIRM
- **Training data description:** ⚠ TO CONFIRM
- **Evaluation:** ⚠ TO CONFIRM
- **Intended use:** observation encoding paired with the SF policy
  above; not intended to be used with any other policy.
- **Out-of-scope use:** as above.
- **Known limitations:** ⚠ TO CONFIRM
- **Redistribution status:** Apache-2.0, the same license as the code

## WF_TRON2A/policy.onnx

- **Path:** `controllers/model/WF_TRON2A/policy.onnx`
- **Size / SHA-256:** 770 148 B — `3000df452681056738a15b46fa67f4f8436b34bbb6dcc6b22fa08b1b1f8dd071`
- **Checkpoint id / hash:** ⚠ TO CONFIRM
- **Training run:** ⚠ TO CONFIRM
- **Training data description:** ⚠ TO CONFIRM
- **Evaluation:** ⚠ TO CONFIRM
- **Intended use:** locomotion control for the `WF_TRON2A`
  (wheeled-foot) variant, driven at the tick rate configured in
  `controllers/model/WF_TRON2A/params.yaml`, on a robot suspended /
  mounted for initial bring-up.
- **Out-of-scope use:** any hardware variant other than `WF_TRON2A`;
  operating envelope outside the training / evaluation distribution;
  unsuspended operation before the operator has confirmed behavior.
- **Known limitations:** ⚠ TO CONFIRM
- **Redistribution status:** Apache-2.0, the same license as the code

## WF_TRON2A/encoder.onnx

- **Path:** `controllers/model/WF_TRON2A/encoder.onnx`
- **Size / SHA-256:** 503 276 B — `507d0630d78873f7aabfeab4eae9d7669610d709fcc903c4296d1908da54b3e7`
- **Checkpoint id / hash:** ⚠ TO CONFIRM
- **Training run:** ⚠ TO CONFIRM
- **Training data description:** ⚠ TO CONFIRM
- **Evaluation:** ⚠ TO CONFIRM
- **Intended use:** observation encoding paired with the WF policy
  above; not intended to be used with any other policy.
- **Out-of-scope use:** as above.
- **Known limitations:** ⚠ TO CONFIRM
- **Redistribution status:** Apache-2.0, the same license as the code

## DASF_TRON2A/policy.onnx

- **Path:** `controllers/model/DASF_TRON2A/policy.onnx`
- **Size / SHA-256:** 863 234 B — `473bae82c4b09420f1013c37b234ab7475c0183b0e7f79df50c72f744b5fa0ca`
- **Checkpoint id / hash:** ⚠ TO CONFIRM (map SHA-256 above to the internal training-run checkpoint id)
- **Training run (framework, commit, date):** ⚠ TO CONFIRM
- **Training data description:** ⚠ TO CONFIRM (simulator + domain
  randomization ranges, or real-world logs, or both — with data
  license status)
- **Evaluation:** ⚠ TO CONFIRM (sim benchmark; real-hardware velocity
  tracking, joint-limit safety, thermal envelope, and upper/lower-body
  coordination)
- **Intended use:** locomotion control for the `DASF_TRON2A`
  dual-arm sole-foot variant, driven at the tick rate configured in
  `controllers/model/DASF_TRON2A/params.yaml`, on a robot suspended /
  mounted for initial bring-up.
- **Out-of-scope use:** any hardware variant other than
  `DASF_TRON2A`; any operating envelope outside the training /
  evaluation distribution; unsuspended operation before the operator
  has confirmed the target behavior.
- **Known limitations:** ⚠ TO CONFIRM
- **Redistribution status:** Apache-2.0, the same license as the code

## DASF_TRON2A/encoder.onnx

- **Path:** `controllers/model/DASF_TRON2A/encoder.onnx`
- **Size / SHA-256:** 852 848 B — `31ff1f3f756298421c3d88e075103e5e9ada560573200f1ab42644ca7d14be51`
- **Checkpoint id / hash:** ⚠ TO CONFIRM
- **Training run:** ⚠ TO CONFIRM
- **Training data description:** ⚠ TO CONFIRM
- **Evaluation:** ⚠ TO CONFIRM
- **Intended use:** observation encoding paired with the DASF policy
  above; not intended to be used with any other policy.
- **Out-of-scope use:** as above.
- **Known limitations:** ⚠ TO CONFIRM
- **Redistribution status:** Apache-2.0, the same license as the code

## WF_TRON2A_PERCEPTIVE/policy.onnx

- **Path:** `controllers/model/WF_TRON2A_PERCEPTIVE/policy.onnx`
- **Size / SHA-256:** 2 176 495 B — `e9abafd170f3bd0e4d2d7e6956b0ae2ee68bd1306a15c48a43d3caa057e68858`
- **Checkpoint:** `model_20000.pt` of run
  `2026-12-30_20-55-18_sm31_smooth_grounded_s3_heading_19k_21k`, SHA-256
  `a4ed06261e7f5137b421e48522a36ec51decf3f0a255e9b6ec683cfd5f117209`;
  training commit `1c2ab76`. Exported by
  `tools/export_perceptive_onnx.py`; at most 1.9e-5 off PyTorch on 200
  random inputs.
- **Training:** simulation only (Isaac Lab), a learned world model with
  the policy trained through its imagined rollouts; stairs, gaps, bars
  and rough ground, forward speeds of 0.4-0.8 m/s on obstacles.
- **Input / output:** 1025 observations at 50 Hz (laid out in
  `perceptive/policy.py`) to 8 leg position and 2 wheel speed targets.
- **Evaluation:** MuJoCo only, [`doc/perceptive_zh.md`](doc/perceptive_zh.md).
  **It has not been run on a robot.**
- **Intended use:** research on `WF_TRON2A` with a waist depth camera,
  hoisted first.
- **Out-of-scope use:** other variants; speeds above 0.8 m/s; ground a
  depth camera cannot see (glass, water, mirrors); running untethered
  before the camera mount has been measured.
- **Known limitations:** creeps backwards at 4-5 cm/s with no speed
  asked for; walks at about 75 % of the speed asked for; often rolls
  into bars lower than about 7 cm with both wheels at once, and falls
  after about 2 % of such runs in simulation.
- **Redistribution status:** not cleared, non-commercial use only
  ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) §2.1)

## WF_TRON2A_PERCEPTIVE/elevation.onnx

- **Path:** `controllers/model/WF_TRON2A_PERCEPTIVE/elevation.onnx`
- **Size / SHA-256:** 1 913 439 B — `74f54f91f1055c9f9cebbcece3154b5d5e8b33b7826026e98e84bca9d776a181`
- **Checkpoint:** `elevation_net_flush_deep_noisefix.pt`, SHA-256
  `36854ec49dc770775576cf530b7848e46190d7e892076e2dc67a301aea2ad3bc`;
  at most 9.5e-6 off PyTorch on 200 random inputs.
- **Training:** simulated depth frames of the policy's terrains, with
  noise and holes; the simulated camera saw the ground only, never the
  robot.
- **Input / output:** four channels on a 41 x 37 grid of 2.5 cm cells
  (`perceptive/elevation_map.py`) to each cell's height and variance.
- **Intended use:** with the policy above and a camera at the trained
  mount; not with any other policy.
- **Redistribution status:** as above

---

## Update procedure

Any change to a `*.onnx` file under `controllers/model/` must, in the
same pull request:

1. Update the size in the "Model index" table above.
2. Update the checkpoint id / hash and training-run fields in the
   corresponding section.
3. Update the matching row in
   [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) §2.
4. Update [`CHANGELOG.md`](CHANGELOG.md) under `[Unreleased]`.

CI enforces (1) and (3): a `*.onnx` addition without a matching
`THIRD_PARTY_NOTICES.md` and `MODEL_CARD.md` reference will fail the
merge.
