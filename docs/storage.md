# Storage: what takes space, what was changed, what was tried (5 Dec 2026)

Goal: smaller files with no change in speed, reliability or outputs. Rule used for every change:
the data read back must be exactly the same (same arrays, same decoded pixels), the replay bench
must give the same events and rows, and old files must still be read.

## Where the space is

Git LFS on GitHub (`git lfs ls-files -s`, 5 Dec): **6.69 GB of the 10 GiB a free account gets**
([GitHub: Git LFS billing](https://docs.github.com/en/billing/concepts/product-billing/git-lfs)).

| What | Size | Notes |
| --- | --- | --- |
| `data/video/raw_*__crf14.mkv` (2 bench clips) | 3.60 GB | the 10.5 GB raw originals stay only on the PC |
| `data/video/session_*.mp4` + held-out mp4 | 1.76 GB | session videos (x264, 960 wide) |
| JPEG frames (`data/pose`, `data/range`, `data/blade_frames`, `bench/runs`) | 0.45 GB | |
| session `.npz` (`data/sessions`, `data/heldout`) | 0.43 GB | coach frames 64x112 + vision rows |
| weights / models / backups | 0.35 GB | yolo26x-pose 126 MB, depth_anything 99 MB, anticip_v0_synth(_2) 46 MB each |

**Removing or rewriting a file already in LFS does not give the quota back**: GitHub only frees
LFS storage when the repository is deleted and made again
([GitHub: removing files from Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/removing-files-from-git-large-file-storage)).
Re-compressing old files in place would *add* new LFS objects next to the old ones, so the
savings below are for files written from now on.

Per 30 minutes of recording (recorder v2 on): session video ~100-600 MB, attack clips ~110-120 MB,
hard frames up to 59 MB, session `.npz` ~70 MB, `states.npz` ~2 MB.

## Changed (on by default; old files still read)

### 1. Attack clip JPEGs: optimised Huffman tables (`CLIP_JPEG_OPTIMIZE`)

libjpeg's `optimize_coding` (OpenCV `IMWRITE_JPEG_OPTIMIZE`) builds Huffman tables for each image
instead of the standard ones. It only changes the entropy coding, not the quantised DCT data, so
the decoded pixels are identical ([jpegtran manual](https://man.archlinux.org/man/extra/libjpeg-turbo/jpegtran.1.en):
"optimization of entropy encoding parameters"). Checked here pixel by pixel:

- replay bench, 3319 real clip crops: 0 crops with any pixel different, JPEG bytes **-11.6%**
- cost: +0.05 ms per 96x96 crop, on the recorder's writer thread (not the vision thread)

### 2. Attack clip shards: one stored zip per clip (`--clip-pack zip`, default)

A tar file pads every member to 512 bytes and adds a 512-byte header: ~770 bytes on a ~2.6 KB crop.
Now each clip's JPEGs go into ONE tar member, `clip_XXXXXX.zip` (stored, not re-compressed; the
same JPEG bytes). It is still a tar written clip by clip, so a crash (the PC's Kernel-Power reboots)
still keeps every finished clip; a plain zip shard would lose its whole index.

- `akayuki_recorder.iter_clip_shard(path)` reads both layouts and gives the old names
  (`clip_XXXXXX/0000123.jpg`, `clip_XXXXXX.json`). `anticip/dataset.py`, `akayuki_reccheck.py`
  and t24 use it. Clip json gains `"pack": "zip"`; meta.json `clips` gains `pack` and `jpeg_optimize`.
- `--clip-pack files` (coach and replay bench) writes the old layout.

### Replay bench, before / after (CPU, this cloud machine; 4 threads, no GPU)

`session_20261130_212108.mp4`, 5100 frames, `--record`, Python 3.13. Results in `bench/storage_replay.json`.

| Run | events_sha1 | rows_sha1 | record p50 / p95 ms | read p50 / p95 ms | clip shard | per 30 min |
| --- | --- | --- | --- | --- | --- | --- |
| before (HEAD 64b8c03) | 89158c200eb5 | 135d74375594 | 0.05 / 0.09 | 91.5 / 189.2 | 11.84 MB | 120 MB |
| after, `--clip-pack files` | 89158c200eb5 | 135d74375594 | 0.05 / 0.08 | 94.0 / 190.7 | 10.79 MB (-8.8%) | 110 MB |
| **after (default)** | 89158c200eb5 | 135d74375594 | 0.05 / 0.09 | 87.8 / 183.4 | **8.60 MB (-27.3%)** | **88 MB** |

Same 58 events, same 708 rows, same 64 clips / 3319 frames / 16 hard frames, same `states.npz`.
`read` moves ±4% between runs of the same code on this shared CPU; the recorder isn't in it.
The recorder's own stage (`record`, vision thread) is unchanged. (`read` here is CPU BladeNet,
~5x the live GPU number: speeds are only comparable within this table.)

Tests: t24, t25, t27 (old tar layout still read by the dataset), t28, t11, t6 and the new
**t30** (both packs give the same JPEG bytes and the same `read_clips`; reccheck passes on both;
optimised JPEGs decode to identical pixels) pass on Python 3.13; t24, t27 and t30 also on Python 3.15.0b4. t26 needs CUDA (skipped here).

### On the PC (RTX 4070 SUPER, Python 3.13, 5 Dec)

`session_20261130_212108.mp4`, 5100 frames, `--record`, each pack run twice. Results in `bench/storage_replay_pc.json`.

| Run | events_sha1 | rows_sha1 | read p50 / p95 ms | record p50 / p95 ms | clip shards |
| --- | --- | --- | --- | --- | --- |
| `--clip-pack files`, run 1 | 20783bd3bb65 | 4b886761254b | 8.41 / 11.60 | 0.052 / 0.070 | 11.03 MB |
| `--clip-pack files`, run 2 | 20783bd3bb65 | 4b886761254b | 8.43 / 11.67 | 0.050 / 0.070 | 11.03 MB |
| `zip` (default), run 1 | 20783bd3bb65 | 4b886761254b | 8.50 / 11.76 | 0.050 / 0.072 | 8.82 MB |
| `zip` (default), run 2 | 20783bd3bb65 | 4b886761254b | 8.42 / 11.69 | 0.051 / 0.070 | 8.82 MB (**-20%**) |

Same events and rows in every run; 63 clips / 3376 JPEGs with identical bytes in both packs (only the
clip json's `pack` field differs). `states.npz` identical except in zip run 1, whose `keys`/`mouse` rows
held real input from the PC's own mouse during that run (the recorder logs physical input even on the
bench); zip run 2 is identical to both files runs. Speed is unchanged within run-to-run noise
(read p95 11.60-11.76 ms for both packs; the recorder isn't in `read`). t6, t11, t24, t24_hud, t25,
t27, t28, t30 pass on .venv-live (3.13) and .venv-lab (3.15); t26 passes on .venv-lab (it needs
torchvision, which only the training venv has).

## Tried and not adopted

`bench/storage_bench.py` reruns these on any PC (reads only). Results: `bench/storage.json`.

| Idea | Saving | Why not |
| --- | --- | --- |
| session `.npz`: deflate level 9 (same format) | 0.3% | 30% slower to write at the session end |
| session `.npz`: LZMA or bzip2 inside the same zip (np.load reads it unchanged, 10 files, 428 MB) | 24% | LZMA: 317 s to write (vs 25 s), 3.5x slower to load (12.4 s vs 3.6 s); bzip2: 8.7x slower to load |
| session `.npz`: frames as lossless WebP | 37% (identical pixels) | 11x slower to write (~20 s per session at the end), 1.8x slower to load, and a new format every reader would need |
| zstd inside the `.npz` zip | | needs Python 3.14+ (`zipfile.ZIP_ZSTANDARD`, [Python docs](https://docs.python.org/library/zipfile.html)): .venv-live (3.13) could not read it |
| frame-to-frame delta before deflate | 1-9% bigger | frames 0.25 s apart differ too much |
| `IMWRITE_JPEG_OPTIMIZE` on full frames (hard frames, pose, range, blade frames) | 1.3-3.4% | too small; for files already in LFS a rewrite adds quota instead of saving it |
| progressive JPEG for clips | -4% | 6x slower encode, 1.6x slower decode |
| session video: x264 `faster` / `medium` instead of `veryfast` (CRF 20, 60 s at 960x538) | 19.2 MB -> 19.6 / 19.3 MB | no smaller at the same CRF, 1.5x / 2.4x the CPU while Roblox runs |
| raw clip `crf14` instead of raw (already in `bench/shrink_raw_20261201_193435.json`) | 5.4x | lossy: 3 events and the rows changed. FFV1 re-encode: the raw clip already IS FFV1 level 3; re-encoding the whole clip on the PC (5 Dec) gave a file of exactly the same size (8,033,239,700 B). The 1.27-1.31x in the 600-frame trial compared against an *estimated* original size |
| fp16 model files | ~2x | changes outputs. The checkpoints hold weights only (no optimiser state), so nothing to strip |

## Your call (not done: these change or delete your data)

1. **GitHub LFS is at 6.7 of 10 GB.** Each new crf14 bench clip is ~1.8 GB and each session video
   0.1-1 GB. Options: keep new raw/crf14 clips and session videos out of git (`.gitignore`) and back
   them up elsewhere; or buy an LFS data pack. Deleting old ones from git does not free quota
   unless the repository is recreated.
2. `models/anticip_v0_synth` and `_synth_2` (46 MB each, synthetic-only proof models with the same
   numbers): one could be dropped from future commits (quota is already spent).
3. `bench/runs/rec_*` holds 5 copies of the same 10 hard frames (LFS stores them once; 5x on disk).
4. Existing v2 clip shards can be re-packed to the zip layout losslessly (-19%), but on your PC
   only; in git it adds quota. Not written: ask if you want a `--repack` tool.

Could not measure on your PC (DESKTOP-HDVBNRR didn't answer a folder listing), so local disk use
outside git (raw mkv originals, `debug/`, caches) isn't in this report. To see it:

```powershell
Get-ChildItem "C:\Users\korpf\Downloads\Akayuki AI" -Directory | ForEach-Object {
  [pscustomobject]@{Folder=$_.Name; GB=[math]::Round((Get-ChildItem $_.FullName -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum/1GB,2)} } | Sort-Object GB -Descending
.venv-live\Scripts\python bench\storage_bench.py --out bench\storage_pc.json
```
