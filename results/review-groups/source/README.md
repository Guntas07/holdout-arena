# Reproduce from model weights

The parent directory contains the small offline replay. This optional full run requires model downloads, enough storage for one full checkpoint at a time and considerably more compute. Use Linux, Python 3.12, a new virtual environment and the commands below from this source directory. Use 7 instead of 14 in each model command to reproduce the second model.

```sh
git clone https://github.com/Guntas07/holdout-arena.git repo
git -C repo checkout --detach 23a18f19e5854be017a69963a5a68d8bb717c767
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r repo/requirements-models.txt
python fetchmeta.py 14
STUDY_THREADS=8 python stream.py 14
python prepare.py 14 --output rebuilt
```

The downloader checks the immutable revision and the SHA-256 value for each model file. The 14B model needs about 30 GB on disk. The original execution used verified byte ranges, processed one layer at a time, and reclaimed temporary downloads after their last layer. This package retains downloads. Use a clean output directory to avoid accidentally reusing stale features.

The inference runner evaluates each distinct token prefix once with attention only to its ancestors and itself. It checks eight prompts via a second path using complete batched sequences. Evaluation uses the A and B answer rows and temperature 2. The frozen forward pass uses float32 with original checkpoint weights. Adapter fitting and analysis use float64. Small rounding changes can affect a trajectory when its score is very close to the shared random draw.

prepare.py checks reference optimization against the public Holdout implementation, compares logits computed from inner products with the dense adapter and checks both the first and last seed in each arm against the direct decoder scores. It writes a new directory for each model. If you have the earlier Holdout-Qwen-Scale archive, add `--legacy /path/to/Holdout-Qwen-Scale` to compare its 16 reference pairs and saved example adapter. Panel construction is in panel.py and the resulting prompts already appear in the parent directory.
