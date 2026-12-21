#!/usr/bin/env bash
# Runs a cargo command on the GPU test machine, on a copy of this working tree.
#
#   DIFFUSE_REMOTE=user@host scripts/remote.sh run --release -p diffuse-vk --example probe
#
# The tree (tracked or not, .gitignore respected) is copied to <root>/src there, and built into <root>/target:
# never into a CI runner's folders. DIFFUSE_REMOTE_ROOT moves the root (default C:/diffuse-rs-dev). The remote shell
# is Git Bash; where it is PowerShell, DIFFUSE_REMOTE_BASH names a bash there ("C:/Program Files/Git/bin/bash.exe")
# and the commands go through it. Nothing GPU-heavy belongs on a workstation whose GPU drives its display; that is
# what this is for.
set -euo pipefail
: "${DIFFUSE_REMOTE:?set DIFFUSE_REMOTE to the test machine (user@host)}"
root="${DIFFUSE_REMOTE_ROOT:-/c/diffuse-rs-dev}"
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here"
command -v tar >/dev/null && command -v ssh >/dev/null && command -v git >/dev/null || { echo "tar, ssh and git are needed" >&2; exit 1; }
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR)
# The files git knows or would add: the tree without build output, weights or editor folders.
# Runs one line of shell there. PowerShell takes it in single quotes (a quote inside is doubled) and hands it to bash.
remote() {
    if [ -n "${DIFFUSE_REMOTE_BASH:-}" ]; then
        local q="'"
        ssh "${ssh_opts[@]}" "$DIFFUSE_REMOTE" "& '$DIFFUSE_REMOTE_BASH' -c '${1//$q/$q$q}'; exit \$LASTEXITCODE"
    else
        ssh "${ssh_opts[@]}" "$DIFFUSE_REMOTE" "$1"
    fi
}
# Cargo builds again what is newer than the last build. The dates of this tree say nothing there: a file that another tree sent
# last, and this one has older, would stay built as the other's. So the copy there is brought up to date in place: what
# differs is written anew, with the date of now, and the rest keeps the date it was last written there.
update="cd $root && if [ -f src/.dated ]; then diff -rq src src.new | while IFS= read -r line; do case \$line in
    Files*) f=\${line#Files src/}; f=\${f%% and src.new/*}; cp src.new/\$f src/\$f;;
    *src.new*) f=\${line#Only in src.new}; f=\${f%%: *}/\${f#*: }; cp -r src.new\$f src\$f;;
    *) f=\${line#Only in src}; f=\${f%%: *}/\${f#*: }; [ \$f = /.dated ] || rm -rf src\$f;;
    esac || exit 1; done && rm -rf src.new; else rm -rf src && mv src.new src && find src -type f -exec touch {} + && touch src/.dated; fi"
git ls-files -z --cached --others --exclude-standard |
    tar czf - --null -T - |
    remote "rm -rf $root/src.new && mkdir -p $root/src.new && tar xzf - -C $root/src.new && $update"
quoted=""
for a in "$@"; do quoted+=" $(printf '%q' "$a")"; done
remote "cd $root/src && CARGO_TARGET_DIR=$root/target cargo$quoted"
