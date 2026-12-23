#!/bin/sh
# Real tools on file times and flags, in each directory given.
#
# With busybox alone (an Alpine image as it comes) its applets make the
# checks they can: stat, ls, touch, cp, tar and find work in whole seconds,
# and chattr and lsattr set and read the flags. With GNU coreutils, rsync,
# GNU tar, findutils, GNU make and e2fsprogs installed as well
# (tests/root_images.rs installs them when the guest has the network), the
# rest: times set, copied, archived and compared to the nanosecond, and make
# rebuilding after an edit within the same second.
#
# It passes on a Linux machine too (as root, for the immutable and
# append-only part; a filesystem without inode flags is told of in a note).
fail=0
check() { # name got want
    if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: got '$2' want '$3'"; fail=1; fi
}
have() { command -v "$1" >/dev/null 2>&1; }
gnu() { "$1" --version 2>/dev/null | grep -q GNU; }
for d in "$@"; do
    echo "== $d"
    rm -rf "$d/t"; mkdir -p "$d/t"; cd "$d/t" || exit 1
    echo hello > a

    if have busybox; then
        busybox touch -d '2021-03-04 05:06:07' a
        check "busybox touch -d + stat" "$(busybox stat -c %y a)" "2021-03-04 05:06:07.000000000 +0000"
        check "busybox ls --full-time" "$(busybox ls --full-time a | awk '{print $6, $7}')" "2021-03-04 05:06:07"
        busybox cp -p a b2
        check "busybox cp -p" "$(busybox stat -c %Y b2)" "1614834367"
        mkdir bsrc; busybox cp -p a bsrc/a
        busybox tar -cf b.tar bsrc; mkdir unb; busybox tar -xf b.tar -C unb
        check "busybox tar round trip" "$(busybox stat -c %Y unb/bsrc/a)" "1614834367"
        busybox touch -d '2021-03-04 05:06:09' later
        check "busybox find -newer" "$(busybox find . -maxdepth 1 -newer a -name later)" "./later"
        check "busybox find -newer (not the other way)" "$(busybox find . -maxdepth 1 -newer later -name a)" ""
        # A write is stamped finer than the second: two of them a twentieth
        # of a second apart have different times, the later one later.
        echo 1 > n1; sleep 0.05; echo 2 > n2
        t1=$(busybox stat -c %y n1); t2=$(busybox stat -c %y n2)
        if [ "$t1" != "$t2" ] && [ "$(printf '%s\n%s\n' "$t1" "$t2" | sort | tail -n 1)" = "$t2" ]; then
            echo "ok   writes moments apart have times apart"
        else
            echo "FAIL writes moments apart: '$t1' then '$t2'"; fail=1
        fi
        rm -rf b2 bsrc b.tar unb later n1 n2
    fi

    if gnu stat && gnu touch && gnu cp; then
        touch -d '2021-03-04 05:06:07.123456789' a
        check "touch -d + stat" "$(stat -c %y a)" "2021-03-04 05:06:07.123456789 +0000"
        check "ls --full-time" "$(ls --full-time a | awk '{print $6, $7}')" "2021-03-04 05:06:07.123456789"
        have busybox && check "busybox stat" "$(busybox stat -c %y a)" "2021-03-04 05:06:07.123456789 +0000"
        touch -a -d '2019-01-02 03:04:05.000000042' a
        check "touch -a" "$(stat -c '%x|%y' a)" "2019-01-02 03:04:05.000000042 +0000|2021-03-04 05:06:07.123456789 +0000"
        born=$(stat -c %w a)
        case "$born" in -) echo "note birth time: none reported";; 20*) echo "ok   birth time $born";; *) echo "FAIL birth '$born'"; fail=1;; esac
        cp -p a b
        check "cp -p" "$(stat -c %y b)" "2021-03-04 05:06:07.123456789 +0000"
        mkdir src; cp -p a src/a; ln -s a src/l; touch -h -d '2018-05-06 07:08:09.5' src/l
        touch -d '2020-01-01 00:00:00.500000001' src
        if have rsync; then
            rsync -a src/ dst/
            check "rsync -a file" "$(stat -c %y dst/a)" "2021-03-04 05:06:07.123456789 +0000"
            check "rsync -a dir" "$(stat -c %y dst)" "2020-01-01 00:00:00.500000001 +0000"
            check "rsync -a symlink" "$(stat -c %y dst/l)" "2018-05-06 07:08:09.500000000 +0000"
            check "rsync -a again sends nothing" "$(rsync -ai src/ dst/ | wc -l)" "0"
        fi
        if gnu tar; then
            tar --format=posix -cf p.tar src; mkdir un; tar -xf p.tar -C un
            check "tar (pax) round trip file" "$(stat -c %y un/src/a)" "2021-03-04 05:06:07.123456789 +0000"
            check "tar (pax) round trip dir" "$(stat -c %y un/src)" "2020-01-01 00:00:00.500000001 +0000"
        fi
        touch -d '2021-03-04 05:06:07.123456790' c
        if gnu find; then
            check "find -newer (1 ns)" "$(find . -maxdepth 1 -newer a -name c)" "./c"
            check "find -newer (not the other way)" "$(find . -maxdepth 1 -newer c -name a)" ""
        fi
        # coreutils' test: busybox's compares whole seconds.
        /usr/bin/test c -nt a && echo "ok   test -nt (1 ns)" || { echo "FAIL test -nt"; fail=1; }
        check "cp --reflink=auto copies" "$(cp --reflink=auto a r && cat r)" "hello"
        cp --reflink=always a r2 2>/dev/null && echo "note cp --reflink=always worked" || echo "ok   cp --reflink=always refused (no reflinks)"
    fi

    # make: an edit within the same second as the build must rebuild.
    if gnu make; then
        printf 'out: in\n\tcp in out\n\t@echo built\n' > Makefile
        echo 1 > in
        check "make builds" "$(make 2>&1 | tail -n 1)" "built"
        check "make is up to date" "$(make 2>&1 | tail -n 1)" "make: 'out' is up to date."
        i=0; rebuilt=0
        while [ $i -lt 5 ]; do
            echo "edit $i" > in
            [ "$(make 2>&1 | tail -n 1)" = built ] && rebuilt=$((rebuilt + 1))
            i=$((i + 1))
        done
        check "make after 5 sub-second edits" "$rebuilt" "5"
        check "make is up to date again" "$(make 2>&1 | tail -n 1)" "make: 'out' is up to date."
    fi

    # chattr and lsattr: e2fsprogs' where installed, busybox's otherwise.
    echo x > imm
    if chattr +i imm 2>err; then
        check "lsattr +i" "$(lsattr imm | cut -c1-6)" "----i-"
        ( echo y > imm ) 2>/dev/null && { echo "FAIL immutable written"; fail=1; } || echo "ok   immutable refuses a write"
        rm -f imm 2>/dev/null && { echo "FAIL immutable removed"; fail=1; } || echo "ok   immutable refuses rm"
        mv imm imm2 2>/dev/null && { echo "FAIL immutable renamed"; fail=1; } || echo "ok   immutable refuses mv"
        chmod 600 imm 2>/dev/null && { echo "FAIL immutable chmod"; fail=1; } || echo "ok   immutable refuses chmod"
        ln imm imml 2>/dev/null && { echo "FAIL immutable linked"; fail=1; } || echo "ok   immutable refuses ln"
        touch imm 2>/dev/null && { echo "FAIL immutable touched"; fail=1; } || echo "ok   immutable refuses touch"
        check "immutable still reads" "$(cat imm)" "x"
        chattr -i imm && rm imm && echo "ok   chattr -i, then rm"
        echo one > app
        chattr +a app
        check "lsattr +a" "$(lsattr app | cut -c1-6)" "-----a"
        echo two >> app && echo "ok   append-only appends"
        ( echo three > app ) 2>/dev/null && { echo "FAIL append-only truncated"; fail=1; } || echo "ok   append-only refuses truncation"
        rm -f app 2>/dev/null && { echo "FAIL append-only removed"; fail=1; } || echo "ok   append-only refuses rm"
        check "append-only contents" "$(cat app | tr '\n' ' ')" "one two "
        chattr -a app && rm app
        mkdir ad; chattr +a ad; touch ad/new && echo "ok   append-only dir takes a new name"
        rm ad/new 2>/dev/null && { echo "FAIL append-only dir lost a name"; fail=1; } || echo "ok   append-only dir keeps its names"
        chattr -a ad; rm -r ad
    else
        echo "note chattr +i here: $(cat err)"
        rm -f imm
    fi
    echo x > nd
    if chattr +d nd 2>err; then
        check "lsattr +d" "$(lsattr nd | cut -c1-7)" "------d"
        chattr +A nd && check "lsattr +dA" "$(lsattr nd | cut -c1-8)" "------dA"
        chattr -dA nd
        check "lsattr none" "$(lsattr nd | cut -c1-8)" "--------"
    else
        echo "note chattr +d here: $(cat err)"
    fi
    cd /; rm -rf "$d/t"
done
[ $fail = 0 ] && echo "ALL OK" || echo "SOME FAILED"
exit $fail
