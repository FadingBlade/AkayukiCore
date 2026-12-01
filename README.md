# AKAYUKI AI coach

A deep-learning coach for the Roblox sword-fighting game **AKAYUKI**. It watches your screen
while you play, reads the fight (your sword, enemy swords, threat arrows, hits, deaths, the kill
feed), learns from your sessions on the GPU, and coaches you live through an in-game HUD and a
report after every session.

- **Vision**: finds your sword and enemy swords with a trained network (BladeNet), follows
  enemy blades frame to frame, reads threat arrows, red hit flashes, death screens and kill-feed
  XP lines, about 30 times a second.
- **Learning**: after each session it trains on everything you've played. Outcomes come from the
  kill feed (wound / sever / kill) and deaths, so advice is about what actually wins.
- **Coaching**: live HUD (best move, sword advice, threat radar, PARRY HERE ring) and a session
  report: mistakes with timestamps, which openings and parry answers win your exchanges, and
  whether last session's advice helped.
- **Laptop mode**: play on a laptop without an NVIDIA GPU (DirectML); the desktop does the training.

## Setup (desktop, NVIDIA GPU)

1. Python 3.15, plus PyTorch with CUDA from pytorch.org.
2. In this folder:
   ```
   pip install -r requirements.txt
   ```
3. Check everything works:
   ```
   python akayuki_check.py
   ```

## Everyday use

| What | Command |
|---|---|
| Play with the coach (Roblox open) | `.venv-live\Scripts\python akayuki_coach.py` (feed prints in the terminal) |
| Practice with the live HUD over the game (dojo / private servers only) | add `--overlay` |
| Old GPU setup (NVENC video, depth helper, advice models on the GPU) | add `--gpu full` |
| Stop a session | F10 (or Ctrl+C in the terminal, or close the overlay). It trains and writes a report |
| See the HUD with fake data | `python akayuki_coach.py --demo` |
| Label swords to improve BladeNet | `python akayuki_label.py` (hardest frames first) |
| Retrain BladeNet after labelling | `python akayuki_bladenet.py train` (or T in the labeller) |
| How good is BladeNet | `python akayuki_bladenet.py check` |
| Redo old sessions with a better BladeNet | `python akayuki_reread.py` |
| Retrain the coach without playing | `python akayuki_coach.py --train-only` |
| **Learn while you're away** (re-read, self-label, retrain everything, laptop bundle) | `python akayuki_night.py` (`--schedule` prints the nightly Windows task) |
| Give enemy swords a distance (N / M / F keys) | `python akayuki_label.py --distance` |
| Enemy distance network (taught by the depth model) | `python akayuki_range.py data`, then `train` / `check` |
| Tracking test: cut a clip, label it, score it | `python akayuki_bladenet.py clip`, `python akayuki_label.py --clip`, `python akayuki_bladenet.py trackcheck` |
| Health check after any change | `python akayuki_check.py` |
| Where does the time go? (coach running) | `python akayuki_check.py --profile` (flame graph in reports/profiles/) |

Useful coach options: `--no-video` (don't save footage), `--no-collect` (don't save frames for
labelling), `--minutes N` (auto-stop).

Since 1 Dec 2026 the coach starts light: no overlay, and only the vision uses the GPU (after
three hard freezes on 30 Nov, see docs/DEVELOPMENT_NOTES.md).

Your key bindings live in `game_knowledge.json`.

### The improvement loop
1. Play sessions with the coach. It saves data, footage and frames with enemies.
2. Label swords in a few hundred frames (`akayuki_label.py`) and retrain BladeNet.
3. `akayuki_reread.py` re-reads old sessions with the better BladeNet, and
   `akayuki_coach.py --train-only` retrains the coach on them.
4. Optional: `python akayuki_bladenet.py selftrain` labels extra frames from your session
   videos automatically (only confident, steady finds; you can review them in the labeller).
5. Or let `python akayuki_night.py` do 3-4 (and RangeNet, and the laptop bundle) while you're
   away. It only installs a new BladeNet / RangeNet when it scores at least as well on held-out
   frames. It never plays the game for you (Roblox forbids automated play).

What the coach reads about you and the enemies: your sword and enemy swords (BladeNet), how
near each enemy sword is (RangeNet; the full depth model helps when it's unsure, desktop only),
enemy name tags (players with no sword out), a second sword on the same player (dual wield),
and your state from the text above the poise bar: **Staggered** (sword won't follow the mouse),
**Weakened** (follows slowly), **Safe zone**. Those moments aren't counted as your mistakes.

## Laptop mode

On a laptop without an NVIDIA GPU, the coach runs the desktop's trained models as FP16 ONNX on
DirectML, never trains, and saves sessions for the desktop:

| Where | Command |
|---|---|
| Desktop: build the laptop bundle | `python akayuki_laptop.py export` → `dist/akayuki_laptop_bundle.zip` |
| Laptop: check DirectML and speed | `python akayuki_laptop.py check` |
| Laptop: play | `python akayuki_coach.py --laptop` |
| Laptop: pack sessions to send back | `python akayuki_laptop.py pack` |
| Desktop: import, re-read, retrain, re-export | `python akayuki_laptop.py import FILE.zip --train` |

Full setup steps: [docs/LAPTOP.md](docs/LAPTOP.md).

## Folder layout

```
Akayuki AI/
│  ── what you run ──
├─ akayuki_coach.py        the coach: HUD, recording, training, reports
├─ akayuki_label.py        the sword labeller (also --distance, --clip)
├─ akayuki_check.py        health check (and --profile)
├─ akayuki_night.py        night school: learn from your footage while you're away
├─ akayuki_laptop.py       laptop mode: export / check / pack / import
│  ── training & tools ──
├─ akayuki_bladenet.py     the sword finder: train / check / selftrain / motion / clip / trackcheck
├─ akayuki_range.py        RangeNet, how near each enemy sword is: data / train / check
├─ akayuki_depth.py        the depth model that teaches RangeNet: label / check
├─ akayuki_reread.py       redo old sessions from their footage
├─ akayuki_autolabel.py    automatic first-guess labels
├─ akayuki_agent.py        an agent that plays from what the coach learned (not for unattended use)
│  ── used by the others ──
├─ akayuki_vision.py       everything it sees on screen, tracking, session video
├─ akayuki_duel.py         the sword-fighting model (outcomes, enemy swings, exchanges)
├─ akayuki_watch.py        flash + cursor watchers (run as separate processes)
├─ akayuki_depthhelp.py    the depth model as a live helper in unsure moments (desktop)
├─ akayuki_onnx.py         ONNX export + DirectML runtime for laptop mode
├─ akayuki_paths.py        where every file lives (change the layout here)
├─ game_knowledge.json     your key bindings / game basics
├─ requirements.txt, requirements_laptop.txt
│
├─ models/                 trained networks: blade_net.pt, range_net.pt, model.pt (coach), duel.pt
│  ├─ depth_anything/      Depth Anything V2 Small (Apache-2.0), RangeNet's teacher
│  └─ laptop/              FP16 ONNX copies for laptop mode
├─ data/
│  ├─ sessions/            one .npz per coach session (training data)
│  ├─ video/               footage of each session (+ frame times) for re-reading
│  ├─ blade_frames/        frames + labels.json (+ clips.json) for BladeNet
│  │  └─ motion/           motion map of each frame
│  └─ range/               distance learning: depth_teacher.json, RangeNet samples,
│                          video/ (frames from footage), helper/ (unsure live moments)
├─ reports/                session reports + advice_log.json
│  ├─ night/               night-school reports
│  └─ profiles/            flame graphs from  akayuki_check.py --profile
├─ assets/
│  ├─ calib/               calibration screenshots + expected.json
│  └─ templates/           image templates: death screen, Staggered / Weakened / Safe zone
├─ docs/                   DEVELOPMENT_NOTES.md (what changed and why, with measurements), LAPTOP.md
├─ backups/                previous models and label files
├─ dist/                   laptop bundle / packed laptop sessions
└─ debug/                  check images and candidates the tools write (safe to delete)
```

## Current numbers (26/11/2026)

| | |
|---|---|
| Your labels | 628 frames (incl. a 60-frame tracking clip), 346 enemy swords |
| BladeNet, held-out (96 frames, 41 enemy swords: +-0.05 is noise) | enemy swords F1 0.52 read like the coach (with close-ups), your sword 93-94% |
| Tracking (labelled clip) | F1 0.55 with name-tag coasting (BladeNet alone 0.45) |
| RangeNet (enemy distance), held-out | rank corr +0.77 with the depth model; same near/mid/far 76% |
| Your state (Staggered / Weakened / Safe zone) | read from the text above the poise bar |
| Vision speed, everything on | 30 readings/s, 12 ms median, 25 ms slowest 5% (desktop); laptop 8 ms a reading |
| Session video | H.264 on NVENC (laptop: AMF), crash-safe |
| Health check | 11/11 |

Details and the reasoning behind every change: [docs/DEVELOPMENT_NOTES.md](docs/DEVELOPMENT_NOTES.md).
