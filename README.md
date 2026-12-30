# Early warning for gradual joint wear in robot manipulation

Can a robot warn that a joint is wearing out **before** it starts failing its task?
This project explores that question in MuJoCo with a Franka Panda arm.

| Healthy | Elbow worn (severity 0.80) |
|---|---|
| ![healthy](demo_wear00.gif) | ![worn](demo_wear80.gif) |

**Status: stage 2.** A scripted expert and a small vision-language-action model trained from scratch.

## Results (joint 4, 60 episodes per level)

![results](wear_joint4.png)

- Task success stayed at 60/60 up to severity 0.70, then fell to 4/60 at 0.75.
- A warning based on joint tracking error fired in every episode from severity 0.60.
- False warnings on the healthy arm: 1 in 60.

## Small VLA results (30 new scenes per level)

![vla](demo_vla.gif)

| Elbow wear | 0.00 | 0.30 | 0.50 | 0.60 | 0.70 | 0.75 |
|---|---|---|---|---|---|---|
| Success | 21/30 | 22/30 | 21/30 | 20/30 | 13/30 | 2/30 |

The model never placed the wrong block. At severity 0.70 it succeeded less than half the time,
while the scripted expert still succeeded in every trial.

It sees two 96x96 camera images, an instruction and the robot state, and predicts 16 future actions.
It was trained on 400 demonstrations. Instructions come from a few fixed templates,
so this does not show understanding of free-form language.

```bash
python3 eval.py --trials 30 --severity 0.7
python3 collect.py --episodes 800 && python3 train.py   # retrain (see COLAB.md)
```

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
- The early warning is calibrated on the scripted expert only, not yet on the VLA.
- 30 trials per level leaves wide uncertainty for the VLA results.
- The warning is told which joint is worn. Finding the joint is not yet tested.
- Arm gravity is fully compensated.

## Next
1. Calibrate and test the warning while the VLA is in control.
2. Fine-tune SmolVLA and compare.
3. Detect the worn joint when it is not known in advance.

The Panda model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie);
see `panda/LICENSE`.
