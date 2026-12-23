# Persistent ext4 disks and qcow2 snapshots

A native build with `cargo build --features fstool` can use a whole ext4
filesystem in a qcow2 file. nixvm reads and writes it through fstool 0.6.
No host mount, loop device or root privileges are needed.

Keep the images, journals, VM snapshots and control socket in a private
host directory outside any guest-writable share, including the default
`/work`. In this example the working directory contains the read-only
`./alpine` root, and the VM files live under a separate directory.

```sh
vm="$HOME/.local/state/myvm"
mkdir -p -m 700 "$vm"
nixvm run --root ./alpine --overlay-qcow2 "$vm/root.qcow2:4G" \
  --qcow2 "$vm/data.qcow2:/data:8G" --control "$vm/control" -- /bin/sh
```

| Run option | Behavior |
| --- | --- |
| `--qcow2 FILE:/GUEST[:MAX]` | Mount persistent ext4 at an absolute guest directory. Repeat for other disks. Create the file if absent. |
| `--overlay-qcow2 FILE[:MAX]` | Keep changes to a read-only root such as `--root` or `--image` in a persistent upper. Reuse the same lower on each boot. Create the upper if absent. |
| `--root-qcow2 FILE[:MAX]` | Run directly on an existing writable ext4 image containing the guest programs. Omit other root options. Equivalent to mounting at `/`. |

Fresh disks use ext4 with 4 KiB blocks and grow on demand as files or
inodes are allocated. Existing images retain their layout. A fixed-size
ext4 volume stays fixed. Use a whole filesystem without a partition
table. Booting a prepopulated image works with, for example,
`fstool create -t ext4 -O autogrow=true ./alpine -o "$vm/base.qcow2"`.
The usual separate mounts including `/tmp`, `/proc`, `/dev` and `/work`
still hide those directories in the root image.

`MAX` is an optional cap on virtual disk bytes, including filesystem
metadata. Use bytes or a binary suffix (`K`, `M`, `G`). Reapply it on
every fresh run. A VM snapshot preserves it. Shrinking an existing
volume below its current virtual size fails. The guest sees available
growth through `statfs`, and the current virtual disk size in
`/proc/partitions` and sysfs. The host also needs space for qcow2
metadata, the sparse journal and each backing layer. Allow for those
costs when budgeting space. The data in a volume survives guest exit.

File times on a volume are kept in whole seconds: a new file's, a write's, a
directory's when a name comes or goes, and the ones `touch` or `utimensat`
set, all there on the next run. fstool, which reads and writes the
filesystem, stores no nanoseconds, no creation time and no inode flags, so a
`stat` shows `.000000000`, `statx` reports no birth time, `chattr` and
`lsattr` get `ENOTTY`, and a time before 1970 or past 2106 is stored as the
nearest it can hold. A read does not move a file's access time. `make`
therefore compares whole seconds on a volume, as on ext3: build in `/tmp` or
`/work` when edits and builds follow each other within a second. An overlay
whose upper is a volume (`--overlay-qcow2`) has the same limits for the files
it has changed.

## Live checkpoints

From another terminal, with the same `vm` directory as above, run

```sh
nixvm ctl --control "$vm/control" disks
parent=$(nixvm ctl --control "$vm/control" disk-snapshot /data)
nixvm snapshot take --control "$vm/control" "$vm/machine.nxs"
nixvm snapshot info "$vm/machine.nxs"
```

`disks` prints one line per volume, starting with `qcow2`, then the quoted
guest mount and host path, current virtual bytes and configured cap
(`-` if omitted). `disk-snapshot` accepts the guest mount point, including
`/` for the root or its persistent upper. It returns the absolute path
of the frozen parent. It pauses guest execution while settling the ext4
journal and switching to a fresh writable qcow2 child at the original
path. A paused VM stays paused. This captures filesystem state. Have
applications flush their own buffers first for application consistency.

A VM snapshot performs that operation on every qcow2 mount. The
`.nxs` records the frozen files and all their backing layers **by
reference**. Keep them available at the same paths, including when
moving a snapshot to another machine. The VM snapshot also records the
overlay's lower if there is one. Each `nixvm restore "$vm/machine.nxs"`
branches into its own new `nixvm-restore-*.qcow2` files beside the frozen
parents. Use `disks` on the restored VM to find those files. Use
`snapshot take --image-digests` and `restore --verify` to hash and verify
each entire backing file. The default checks each file's size, modification
time and the digest of its first and last 64 KiB. Continued
writes on the source VM and on other restorations stay separate.

For a disk-only rollback, start a new child from the frozen parent with
`fstool snapshot "$parent" -o "$vm/retry.qcow2"`, then use the child as
the disk on the next run. Preserve **every ancestor** while a dependent
child or VM checkpoint exists. A failed VM snapshot may already have
rolled disks forward. The source VM can keep using its live paths.
Fstool limits backing-chain depth. To start a short chain again, stop
the VM and flatten the closed writable leaf into an independent image
with `fstool convert`.

## Host requirements and recovery

- Use trusted image paths and backing chains in a stable directory. Live
  rotation needs hard links and atomic rename in that directory. A
  writable image must be a regular file with one name.
- Unix and fullrust use advisory locks for one writer per leaf and
  shared reads of parent files. Keep other tools and mounts away while
  running. On other hosts coordinate access externally.
- Each new growing filesystem uses a sparse `FILE.journal` while open.
  Normal close settles and removes it. After an interruption keep the
  journal beside the image and reopen writable to recover. Never edit,
  rename or delete a frozen parent. Use a fresh branch instead.

## Library

`SandboxBuilder::mount_qcow2(guest, path, max_bytes)`,
`root_qcow2(path, max_bytes)` and `overlay_qcow2(path, max_bytes)`
correspond to the CLI options. `Controller::disks` and
`Controller::disk_snapshot` work on a running VM. For direct filesystem
use, `FsToolMount::open_qcow2` creates or reopens,
`open_existing_qcow2` only reopens, `snapshot_qcow2` freezes a parent,
and `branch_qcow2` creates a new writable branch at a chosen path.
Call `close` to report journal or sync errors.
