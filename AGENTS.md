# AGENTS.md

Add data, never change viewer layout or format without Vat's approval.

## Worktree and identity

From the main checkout, add this worktree and set the worktree identity before using it:

```bash
cd /home/boeing/umi_ft_ws/UMI-FT
git worktree add ../worktrees/UMI-FT-viewer_lock -b viewer_lock surface_frame
cd ../worktrees/UMI-FT-viewer_lock
git config extensions.worktreeConfig true
git config --worktree user.name "Vattanary Tevy"
git config --worktree user.email vtevy@uw.edu
git config --worktree --get user.email
```

`git config --worktree --get user.email` must print `vtevy@uw.edu`.

## Read-only

Do not touch:

- the main checkout (`/home/boeing/umi_ft_ws/UMI-FT`)
- the `standard_bc` worktree or branch
- `ffs_depth`
- rajitzg's remote
- `stash@{0}`

Do not edit existing viewers, configs, zarrs, labels, normalizers, sidecars, extrinsics yamls, or golden npz files.

`surface/viewers/layout_spec.yaml` is the layout lock. `surface/tests/test_viewer_layout_lock.py` rebuilds each page or figure offline and fails if panels, axes, or trace format move. A new data trace inside an existing panel still passes.
