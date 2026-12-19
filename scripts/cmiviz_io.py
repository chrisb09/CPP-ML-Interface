#!/usr/bin/env python3
"""cmiviz_io — transparent CSV access for CMI results (loose dirs or archives).

The h2 result trees contain thousands of tiny per-rank CSV files
(ml_timing_rank<N>.csv, aix_diagnostics/aix_rank_<N>.csv,
p2p_timeline/aix_p2p_timeline_rank_<N>.csv, ...).  One file per MPI rank
means ~50-1600 inodes per run, which is what exhausts the Lustre inode
quota.  Finished runs are therefore packed (see results/<tree>/README.md):

    <run_dir>/                  run dir: non-CSV files stay loose
    <run_dir>.csv.tar.gz        ALL *.csv of that run, members prefixed
                                "<basename(run_dir)>/<relpath>"

This module reads those CSVs for the render/plot scripts — loose files if
present, else straight from the archive in RAM (tarfile.extractfile ->
TextIOWrapper -> csv.DictReader).  No extraction to disk, no temp dirs.

API (module level — `rundir` is the run directory path):

    glob_csvs(rundir, pattern)   sorted relpaths (relative to rundir)
                                 matching pattern; pattern is matched
                                 against the relative path AND the basename
    open_csv(rundir, relpath)    text file object (loose file or archive
                                 member); csv.DictReader-compatible
    csv_exists(rundir, relpath)  True if loose or in the archive
    has_archive(rundir)          True if <rundir>.csv.tar.gz exists

CMIVIZ_PREFER environment variable: "auto" (default) = loose files if
present, else archive; "dir" = loose only; "archive" = archive only.

A ResultsReader(root) facade (root + run name) is kept for callers that
address runs as <root>/<run>.
"""
import fnmatch
import glob
import io
import os
import tarfile

ARCHIVE_SUFFIX = ".csv.tar.gz"
_PREFER = os.environ.get("CMIVIZ_PREFER", "auto")
if _PREFER not in ("auto", "dir", "archive"):
    raise ValueError(f"CMIVIZ_PREFER must be auto|dir|archive, got {_PREFER!r}")

_TARS = {}


def _pref(prefer):
    return _PREFER if prefer is None else prefer


def archive_path(rundir):
    return rundir.rstrip("/") + ARCHIVE_SUFFIX


def has_archive(rundir):
    return os.path.isfile(archive_path(rundir))


def _tar(rundir):
    path = archive_path(rundir)
    if path not in _TARS:
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        _TARS[path] = tarfile.open(path, "r:gz")
    return _TARS[path]


def close_all():
    for tf in _TARS.values():
        tf.close()
    _TARS.clear()


def glob_csvs(rundir, pattern, prefer=None):
    """Sorted member names (paths relative to rundir) matching `pattern`,
    from the loose run dir or from <rundir>.csv.tar.gz."""
    rundir = rundir.rstrip("/")
    prefer = _pref(prefer)
    if prefer != "archive":
        loose = sorted(glob.glob(os.path.join(rundir, pattern)))
        # Only consult the archive when one exists: a genuinely empty glob
        # (this kind of CSV simply was never produced) must stay empty.
        if loose or prefer == "dir" or not has_archive(rundir):
            return [os.path.relpath(p, rundir) for p in loose]
    tf = _tar(rundir)
    run = os.path.basename(rundir)
    names = []
    for m in tf.getmembers():
        if not m.isfile() or not m.name.endswith(".csv"):
            continue
        rel = os.path.relpath(m.name, run)
        if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(os.path.basename(rel), pattern):
            names.append(rel)
    return sorted(names)


def open_csv(rundir, relpath, prefer=None):
    """Text file object for <rundir>/<relpath> — loose file or archive
    member read in RAM.  Compatible with csv.DictReader."""
    rundir = rundir.rstrip("/")
    prefer = _pref(prefer)
    if prefer != "archive":
        loose = os.path.join(rundir, relpath)
        if os.path.isfile(loose):
            return open(loose)
        if prefer == "dir":
            raise FileNotFoundError(loose)
    tf = _tar(rundir)
    member = tf.extractfile(os.path.basename(rundir) + "/" + relpath)
    if member is None:
        raise KeyError(f"{relpath!r} not found in {archive_path(rundir)}")
    return io.TextIOWrapper(member, encoding="utf-8")


def csv_exists(rundir, relpath, prefer=None):
    rundir = rundir.rstrip("/")
    prefer = _pref(prefer)
    if prefer != "archive":
        if os.path.isfile(os.path.join(rundir, relpath)):
            return True
        if prefer == "dir":
            return False
    try:
        tf = _tar(rundir)
    except FileNotFoundError:
        return False
    return (os.path.basename(rundir) + "/" + relpath) in tf.getnames()


class ResultsReader:
    """Facade over the module functions for callers that address runs as
    <root>/<run>:  glob_csv(run, pattern), open_text(run, relpath),
    exists(run, relpath)."""

    def __init__(self, root, prefer=None):
        self.root = root.rstrip("/")
        self.prefer = _pref(prefer)

    def glob_csv(self, run, pattern):
        return glob_csvs(os.path.join(self.root, run), pattern, self.prefer)

    def open_text(self, run, relpath):
        return open_csv(os.path.join(self.root, run), relpath, self.prefer)

    def exists(self, run, relpath):
        return csv_exists(os.path.join(self.root, run), relpath, self.prefer)

    def close(self):
        close_all()
