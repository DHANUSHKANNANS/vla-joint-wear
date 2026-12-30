# Early warning for gradual joint wear in robot manipulation

Can a robot warn that a joint is wearing out **before** it starts failing its task?
This project explores that question in MuJoCo with a Franka Panda arm.

| Healthy | Elbow worn (severity 0.80) |
|---|---|
| ![healthy](demo_wear00.gif) | ![worn](demo_wear80.gif) |

**Status: stage 1.** The arm is driven by a scripted expert. No VLA is trained yet.

## Results (joint 4, 60 episodes per level)

![results](wear_joint4.png)

- Task success stayed at 60/60 up to severity 0.70, then fell to 4/60 at 0.75.
- A warning based on joint tracking error fired in every episode from severity 0.60.
- False warnings on the healthy arm: 1 in 60.

## Method
- **Task:** pick a red, green or blue block and place it in a tray. Block positions and masses vary.
- **Wear model:** lower servo gain and torque limit, plus added joint friction, scaled by severity.
- **Warning:** RMS difference between commanded and measured joint angle over an episode.
  The threshold is the 99th percentile of 100 healthy episodes with a different seed.

## Run
Tested with MuJoCo 4.2.0; other versions may give slightly different numbers.
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 sweep.py --joint 4
python3 demo.py --severity 0.75
```

## Limitations
- The wear model is a simplification and is not fitted to real hardware data.
- Only the scripted expert is tested, not a learned policy.
- The warning is told which joint is worn. Finding the joint is not yet tested.
- Arm gravity is fully compensated.

## Next
1. Record demonstrations with camera images and instructions.
2. Train a small VLA, then fine-tune SmolVLA on Google Colab.
3. Repeat the wear sweep with each policy and compare where they fail.
4. Detect the worn joint when it is not known in advance.

The Panda model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie);
see `panda/LICENSE`.
