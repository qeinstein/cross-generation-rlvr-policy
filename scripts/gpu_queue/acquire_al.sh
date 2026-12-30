#!/usr/bin/env bash
# Ask for an A100 and an L4 in turn. Writes the name of the session we got to $1/got. Exit 2 = non-capacity error, 3 = unknown session, 4 = sign-in asked for 60 times in a row (~30 min).
export COLUMNS=200; L="$1/acquire_al.log"; i=0; other=0; rm -f "$1/got"
while :; do
  t0=$SECONDS; i=$((i+1)); s=$(timeout 60 colab sessions 2>&1)
  for n in step1b step1c; do grep -q "$n" <<<"$s" && { echo "HELD: $s"; echo $n >"$1/got"; exit 0; }; done
  if grep -qiE "authorize colab-cli|authorization code" <<<"$s"; then
    # The CLI sometimes asks for a sign-in and works again a minute later. Its link holds random letters ("g4"), so never search it for card names.
    auth=$((${auth:-0}+1)); echo "$(date +%T) #$i sign-in asked for ($auth in a row)" >>"$L"
    [ $auth -ge 60 ] && { echo "SIGN-IN NEEDED: asked $auth times in a row"; exit 4; }
    sleep 30; continue
  fi
  auth=0
  if ! grep -q "No active sessions" <<<"$s"; then
    echo "$(date +%T) #$i sessions check unclear: $(tail -c 300 <<<"$s")" >>"$L"
    grep -qiE "A100|L4|G4" <<<"$s" && { echo "UNEXPECTED SESSION: $s"; exit 3; }
    sleep 30; continue   # network trouble: never allocate blind
  fi
  case $((i%4)) in 1) n=step1b; a=(--gpu A100 --high-mem);; 3) n=step1b; a=(--gpu A100);; *) n=step1c; a=(--gpu L4);; esac
  o=$(timeout 240 colab new -s $n "${a[@]}" 2>&1); rc=$?
  echo "$(date +%T) #$i ${a[*]} rc=$rc $(tr '\n' ' ' <<<"$o" | tail -c 500)" >>"$L"
  [ $rc = 0 ] && { echo "ACQUIRED ${a[*]} after $i tries"; echo $n >"$1/got"; exit 0; }
  if [ $rc != 0 ] && grep -qiE "authorize colab-cli|authorization code|accounts\.google\.com|googleapis\.com%2Fauth" <<<"$o"; then
    sleep 30; continue   # the same passing sign-in question (after the laptop slept); the check above counts it when it stays
  fi
  if grep -qE "HTTP 503" <<<"$o"; then other=0; elif [ $rc != 124 ] && ! grep -qiE "503|unavailab|capacity|timed? ?out|connection|temporar|50[024]|429|ssl|resolve" <<<"$o"; then
    other=$((other+1)); [ $other -ge 3 ] && { echo "NON-CAPACITY ERROR: $o"; exit 2; }
  fi
  [ $rc = 124 ] && sleep 120   # a request that timed out may still be granted late: look again before asking
  w=$((30-SECONDS+t0)); sleep $((w>2?w:2))
done
