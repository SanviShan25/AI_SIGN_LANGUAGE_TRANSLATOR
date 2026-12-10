"""Dataset symlinks that survive moving the project folder.

A target inside the project (e.g. datasets/asl_citizen_raw/x.mp4) is linked with a RELATIVE
path, so moving or renaming the project never breaks the link. A target outside the project
(e.g. the kagglehub cache in ~/.cache) is linked with an ABSOLUTE path: it does not move with
the project, so a relative link would be the one that breaks.
"""

from __future__ import annotations

import os
from pathlib import Path

from core.config import ROOT


def link_target(dst: Path, target: Path, root: Path = ROOT) -> str:
    """The string to store in the symlink dst -> target."""
    target = Path(os.path.abspath(target))
    root = Path(os.path.abspath(root))
    if target.is_relative_to(root):
        return os.path.relpath(target, Path(os.path.abspath(dst)).parent)
    return str(target)


def needs_relink(dst: Path, root: Path = ROOT) -> bool:
    """True for a broken link, or a link whose target is in the project but stored absolutely."""
    if not dst.is_symlink():
        return False
    if not dst.exists():
        return True
    stored = os.readlink(dst)
    return os.path.isabs(stored) and Path(stored).is_relative_to(os.path.abspath(root))


def make_link(dst: Path, target: Path, root: Path = ROOT) -> str:
    """Create or repair dst -> target. Returns 'linked', 'relinked' or 'already there'."""
    if dst.is_symlink() and not needs_relink(dst, root) and Path(os.path.realpath(dst)) == Path(os.path.realpath(target)):
        return "already there"
    if dst.exists() and not dst.is_symlink():
        return "already there"  # a real file (e.g. a trimmed copy): leave it alone
    status = "relinked" if dst.is_symlink() else "linked"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp-link")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(link_target(dst, target, root))
    tmp.replace(dst)
    return status
