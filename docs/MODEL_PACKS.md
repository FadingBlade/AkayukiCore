# Model packs (the launcher's model picker)

A **model pack** is one entry in the launcher's model picker: a set of trained networks with a
name and a version, like choosing between model tiers. Packs let you ship new trained models with
each release of AKAYUKI while people keep the ones they trained themselves.

## What a pack is

A folder in `models/` with a `model.json` next to its network files:

```
models/akayuki_v2/
  model.json      the manifest (below)
  model.pt        coach network       any of the five roles; leave out a role that didn't change
  duel.pt         sword-fight model   (that role then comes from models/ as before)
  metrics.json    optional
```

```json
{
  "id": "akayuki-2",
  "name": "Akayuki 2",
  "version": "2.0",
  "tagline": "Newest coach and sword-fight models",
  "description": "Longer text, shown as the tooltip.",
  "badge": "New",
  "released": "2027-01-10",
  "requires": "1.0.0",
  "order": 1,
  "locked": true,
  "files": {"coach": "model.pt", "duel": "duel.pt"}
}
```

| key | meaning |
|---|---|
| `id`, `name`, `version` | required. `id` must be unique; it is what `models/active.json` stores |
| `files` | role -> file name in the folder. Roles: `coach` (model.pt), `duel` (duel.pt), `blade` (blade_net.pt), `range` (range_net.pt), `agent` (agent.pt) |
| `requires` | lowest AKAYUKI version (`APP_VERSION` in `tools/akayuki_models.py`) that can load these networks. An older program shows the pack greyed out with "update the program" |
| `locked` | default `true`: the shipped files are never overwritten (see below) |
| `order` | smaller = higher in the picker (default 100); then newest version first |
| `tagline`, `badge`, `description`, `released` | shown in the picker |

"Your models" (id `local`) is always listed last: the files right in `models/`, trained on your own
sessions. It is the default.

## Releasing a new pack

1. Train as usual; the new networks are in `models/`.
2. If the network *shapes* changed in this release, bump `APP_VERSION` in `tools/akayuki_models.py`.
3. `python tools/akayuki_models.py new akayuki_v2 --name "Akayuki 2" --version 2.0 --tagline "..." [--roles coach,duel] [--badge New]`
   copies those networks into `models/akayuki_v2/` and writes `model.json` (it refuses a folder that already exists).
4. `python tools/akayuki_models.py` lists every pack and any problem (missing file, not downloaded
   from Git LFS, unknown role, duplicate id, needs a newer program).
5. Commit the folder (the `.pt` files go through Git LFS like the other models).

## How the tools use it

`tools/akayuki_paths.py` resolves `COACH_NET`, `DUEL_NET`, `BLADE_NET`, `RANGE_NET` and `AGENT_NET`
for the pack in use: `$AKAYUKI_MODEL` if set, else `models/active.json` (written by the picker or by
`python tools/akayuki_models.py use <id>`; not in git), else `local`. The launcher also sets
`AKAYUKI_MODEL` for the tools it starts and prints `model: <id>` at the top of their console.

Training on top of a locked pack (a coach session, BladeNet train, ...) saves to the pack's `mine/`
folder through `P.save_path()`, and that copy is used from then on; the picker marks the pack
"Trained further on your sessions". Delete `mine/` to go back to the shipped networks.

Laptop mode keeps using its own ONNX copies in `models/laptop/` (exported from your own models).
