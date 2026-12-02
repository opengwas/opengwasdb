"""`scripts/release.py`: the releases `main` is owed (issue #333).

Every merge to `main` is a version, so the script has to answer three things
that the workflow must not decide itself:

* **What each merge is**, from the fragment types it added: the bump rule.
* **Which merges are owed a release**, from the tags and the Releases that
  exist: reconciliation. A concurrency queue cannot be relied on to hand every
  merge a run -- GitHub keeps one pending run per group and drops the rest --
  so each run publishes every first-parent commit after the newest tag that has
  no tag yet, and any tagged commit that never got its Release, oldest first.
* **What publication still needs doing** for each of those, so a run that dies
  between pushing a tag and creating its Release is finished by the next one
  instead of leaving half a release behind.

The tests here hold a case of each that must fail loudly. The discovery and
publication tests use throwaway git repositories and a stub `gh` on `PATH`,
because the bugs they guard against (a git failure read as "no tag yet", a tag
read as a finished release) are exactly the ones a stubbed subprocess would
hide.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from script_modules import load_script

release = load_script("release")

REPO = "opengwas/opengwasdb"


def _fragment(tmp_path: Path, name: str, text: str = "- Something changed.\n") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ── The bump rule ───────────────────────────────────────────────────────────


def test_the_strongest_fragment_type_wins() -> None:
    assert release.next_version("v0.3.0", ["fixed", "added", "internal"]) == "0.4.0"


def test_an_unknown_fragment_type_is_refused() -> None:
    with pytest.raises(release.ReleaseError, match="security"):
        release.next_version("v0.3.0", ["security"])


@pytest.mark.parametrize("tag", ["v0.3.0-rc1"])
def test_a_tag_that_is_not_a_release_is_refused(tag: str) -> None:
    """One tag convention, and it is checked: the bump needs real numbers."""
    with pytest.raises(release.ReleaseError):
        release.next_version(tag, ["fixed"])


# ── The fragments ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name", ["333.fixed.txt"]
)
def test_a_name_that_is_not_slug_dot_type_dot_md_is_refused(
    tmp_path: Path, name: str
) -> None:
    path = _fragment(tmp_path, name)
    with pytest.raises(release.ReleaseError, match=name):
        release.read_fragments([path])


# ── The notes ───────────────────────────────────────────────────────────────


def _merge(
    *,
    commit: str = "a" * 40,
    subject: str = "Merge #12",
    fragments: list[Path] = (),
    pr_number: int | None = 12,
    tag: str | None = None,
) -> object:
    return release.Merge(
        commit=commit,
        subject=subject,
        fragments=release.read_fragments(list(fragments)),
        pr_number=pr_number,
        tag=tag,
    )


def test_the_notes_keep_every_fragment_of_one_type(tmp_path: Path) -> None:
    first = _fragment(tmp_path, "333-a.fixed.md", "- First fix.\n")
    second = _fragment(tmp_path, "333-b.fixed.md", "- Second fix.\n")
    (planned,) = release.plan_releases(
        tags={"v0.2.0": "0" * 40},
        merges=[_merge(fragments=[first, second])],
        repository=REPO,
    )
    assert planned.notes.count("### Fixed") == 1
    assert "- First fix." in planned.notes and "- Second fix." in planned.notes


# ── Reconciliation: which merges are owed a release ─────────────────────────


def test_three_untagged_merges_are_three_versions_in_ancestry_order(
    tmp_path: Path,
) -> None:
    """One run publishes every merge whose run was lost, oldest first."""
    fix = _fragment(tmp_path, "1-a.fixed.md", "- Fixed one.\n")
    feature = _fragment(tmp_path, "2-b.added.md", "- Added two.\n")
    internal = _fragment(tmp_path, "3-c.internal.md", "- Internal three.\n")
    planned = release.plan_releases(
        tags={"v0.3.0": "0" * 40},
        merges=[
            _merge(commit="1" * 40, fragments=[fix], pr_number=1),
            _merge(commit="2" * 40, fragments=[feature], pr_number=2),
            _merge(commit="3" * 40, fragments=[internal], pr_number=3),
        ],
        repository=REPO,
    )
    assert [(p.commit, p.version) for p in planned] == [
        ("1" * 40, "0.3.1"),
        ("2" * 40, "0.4.0"),
        ("3" * 40, "0.4.1"),
    ]
    assert all(p.needs_tag and p.needs_release for p in planned)


def test_a_version_whose_tag_already_exists_is_refused() -> None:
    """Never publish a version twice.

    `plan_releases` numbers from the highest tag, so it cannot collide with one;
    this is the guard on the step that could — a caller that names the previous
    tag (the `next` command, or a later reconciliation) — and `publish` checks
    the tags actually present before it moves anything.
    """
    with pytest.raises(release.ReleaseError, match="v0.3.1"):
        release._plan_one(
            previous_tag="v0.3.0",
            merge=_merge(commit="1" * 40, fragments=[]),
            tags={"v0.3.0": "0" * 40, "v0.3.1": "9" * 40},
            repository=REPO,
        )


# ── Discovery: the tags, the commits and their fragments ────────────────────


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(root: Path, message: str) -> str:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clone with an `origin`, because the remote's tags are the truth."""
    root = tmp_path / "repo"
    (root / "changelog.d").mkdir(parents=True)
    (root / "changelog.d" / "README.md").write_text("how to write one\n", encoding="utf-8")
    (root / "opengwasdb").mkdir()
    (root / "opengwasdb" / "pkg.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    for name, value in (
        ("user.email", "test@example.com"),
        ("user.name", "Test"),
        ("tag.gpgSign", "false"),
    ):
        _git(root, "config", name, value)
    _commit(root, "base")
    (root / "opengwasdb" / "pkg.py").write_text("VALUE = 2\n", encoding="utf-8")
    _commit(root, "second")
    remote = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    _git(root, "remote", "add", "origin", str(remote))
    _git(root, "push", "-q", "-u", "origin", "main")
    _tag(root, "v0.3.0")
    monkeypatch.chdir(root)
    return root


def _tag(root: Path, name: str, commit: str = "HEAD") -> None:
    """Tag `commit` and push the tag, so the remote carries it."""
    _git(root, "tag", "--annotate", name, "--message", f"Release {name}", commit)
    _git(root, "push", "-q", "origin", "refs/tags/" + name)


def _add(root: Path, name: str, text: str, message: str) -> str:
    path = root / "changelog.d" / name
    path.write_text(text, encoding="utf-8")
    return _commit(root, message)


def test_a_git_failure_is_an_error_not_an_empty_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`|| true` in the shell reads this as "no tag yet" and releases 0.0.1."""
    outside = tmp_path / "not-a-repo"
    outside.mkdir()
    monkeypatch.chdir(outside)
    with pytest.raises(release.ReleaseError, match="git"):
        release.remote_tags()


def test_a_tagged_commit_in_the_middle_is_not_published_again(repo: Path) -> None:
    """A merge that already has its tag is not re-released, and the merges after
    it are numbered from it."""
    first = _add(repo, "1-a.fixed.md", "- Fixed one.\n", "fix one")
    _tag(repo, "v0.3.1", first)
    second = _add(repo, "2-b.fixed.md", "- Fixed two.\n", "fix two")
    tags = release.remote_tags()

    assert release.pending(tags=tags, released={"v0.3.0", "v0.3.1"}) == [second]
    planned = release.plan_releases(
        tags=tags,
        merges=[release.Merge(commit=second, subject="fix two", fragments=[])],
        repository=REPO,
    )
    assert [p.version for p in planned] == ["0.3.2"], first


# ── End to end: the `plan` and `publish` commands ───────────────────────────


@pytest.fixture
def stub_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A `gh` on `PATH` that answers from a JSON file and logs what it was asked.

    The state lives in a file rather than the environment so a test can change
    it between two runs of the same command, which is how the resumption case
    is written.
    """
    state = tmp_path / "gh-state.json"
    state.write_text(
        json.dumps({"releases": ["v0.3.0"], "prs": {}, "fail_create": False})
    )
    log = tmp_path / "gh.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(
        f"""#!{sys.executable}
import json, os, sys

state = json.loads(open(os.environ["FAKE_GH_STATE"]).read())
args = sys.argv[1:]
with open(os.environ["FAKE_GH_LOG"], "a") as handle:
    handle.write(" ".join(args) + "\\n")
if args[:2] == ["release", "list"]:
    print(json.dumps([{{"tagName": tag}} for tag in state["releases"]]))
elif args[:2] == ["release", "create"]:
    if state["fail_create"]:
        print("could not create the release", file=sys.stderr)
        sys.exit(1)
    print("created")
elif args[:1] == ["api"]:
    sha = args[1].split("/commits/")[1].split("/")[0]
    number = state["prs"].get(sha)
    print(json.dumps([{{"number": number, "merged_at": "2026-10-29"}}] if number else []))
else:
    print("unexpected gh invocation: " + " ".join(args), file=sys.stderr)
    sys.exit(2)
""",
        encoding="utf-8",
    )
    (bin_dir / "gh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GH_STATE", str(state))
    monkeypatch.setenv("FAKE_GH_LOG", str(log))
    return state


def _gh_calls(state_file: Path) -> list[str]:
    log = Path(os.environ["FAKE_GH_LOG"])
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def _set_gh_state(state_file: Path, **changes: object) -> None:
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state.update(changes)
    state_file.write_text(json.dumps(state), encoding="utf-8")


def _plan(repo: Path, out: Path) -> list[dict[str, object]]:
    assert release.main(["plan", "--repository", REPO, "--json-out", str(out)]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_the_plan_refuses_to_release_a_history_before_a_cutover(
    repo: Path, stub_gh: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cutover replays a whole merged branch, and that is not 64 versions.

    `dev` is 571 commits ahead of the last tag; the first push of it into `main`
    would make every first-parent commit after `v0.2.0` "owed a release". The
    plan refuses a burst larger than `--max-releases` and says what to do: tag
    the merge commit before pushing `main`.
    """
    for index in range(3):
        _add(repo, f"{index}-a.fixed.md", "- Fixed one.\n", f"fix {index}")

    assert release.main(
        ["plan", "--repository", REPO, "--max-releases", "2"]
    ) == 1
    error = capsys.readouterr().err
    assert "cutover" in error
    assert "3" in error


def test_publish_finishes_a_release_the_previous_run_could_not_create(
    repo: Path, stub_gh: Path, tmp_path: Path
) -> None:
    """The tag is pushed, `gh release create` fails, and the next run completes it.

    This is the partial publication the reviews found: "tag exists" was read as
    "released", so the Release could never be created afterwards.
    """
    commit = _add(repo, "1-a.fixed.md", "- Fixed one.\n", "Fix one (#1)")
    out = tmp_path / "plan.json"
    _plan(repo, out)

    _set_gh_state(stub_gh, fail_create=True)
    assert release.main(["publish", "--plan", str(out)]) == 1
    assert _git(repo, "rev-parse", "v0.3.1^{commit}") == commit

    _set_gh_state(stub_gh, fail_create=False)
    (entry,) = _plan(repo, out)
    assert (entry["needs_tag"], entry["needs_release"]) == (False, True)

    assert release.main(["publish", "--plan", str(out)]) == 0
    assert _git(repo, "rev-parse", "v0.3.1^{commit}") == commit, "the tag did not move"
    assert any(call.startswith("release create v0.3.1") for call in _gh_calls(stub_gh))


def _handwritten_plan(out: Path, **overrides: object) -> Path:
    entry = {
        "commit": "9" * 40,
        "subject": "elsewhere",
        "pr_number": None,
        "version": "0.3.1",
        "tag": "v0.3.1",
        "notes": "- Something.\n",
        "needs_tag": True,
        "needs_release": True,
    }
    entry.update(overrides)
    out.write_text(json.dumps([entry]), encoding="utf-8")
    return out


def test_publish_refuses_a_local_tag_on_another_commit(
    repo: Path, stub_gh: Path, tmp_path: Path
) -> None:
    """A stale local tag is pushed only when it names the planned commit."""
    _add(repo, "1-a.fixed.md", "- Fixed one.\n", "Fix one (#1)")
    _git(repo, "tag", "--annotate", "v0.3.1", "--message", "already here")

    out = _handwritten_plan(tmp_path / "plan.json")

    assert release.main(["publish", "--plan", str(out)]) == 1
    assert "v0.3.1" not in release.remote_tags()
    assert not any(call.startswith("release create") for call in _gh_calls(stub_gh))
