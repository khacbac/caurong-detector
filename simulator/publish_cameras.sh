#!/bin/sh
# Publish NUM_CAMERAS simulated IP cameras to an RTSP server (Lab 2).
# Each camera replays the same recording at real-time pace, starting at a
# different offset so the eight streams do not show the same frame at once.
#   VIDEO         recording to replay                  (default /media/sample_caurong.mp4;
#                 the Lab 2 stack uses /media/caurong_live.mp4, 5 min of real footage)
#   RTSP_SERVER   rtsp://host:port                     (default rtsp://rtsp-server:8554)
#   NUM_CAMERAS   number of streams cam1..camN          (default 8)
#   OFFSET_S      seconds between start points          (default 17)
# Drift demo (monitoring): make some cameras go dark, as at dusk or with a dirty lens.
#   DARK_CAMERAS  camera numbers, e.g. "8" or "7,8"     (default none)
#   DARK_AFTER_S  seconds before they darken            (default 120)
#   DARK_LEVEL    brightness shift, -1..0               (default -0.35)
set -eu
VIDEO="${VIDEO:-/media/sample_caurong.mp4}"
RTSP_SERVER="${RTSP_SERVER:-rtsp://rtsp-server:8554}"
NUM_CAMERAS="${NUM_CAMERAS:-8}"
OFFSET_S="${OFFSET_S:-17}"
DARK_CAMERAS="$(echo "${DARK_CAMERAS:-}" | tr ',' ' ')"
DARK_AFTER_S="${DARK_AFTER_S:-120}"
DARK_LEVEL="${DARK_LEVEL:--0.35}"

is_dark() {
  for d in $DARK_CAMERAS; do
    [ "$d" = "$1" ] && return 0
  done
  return 1
}

# Loop with the concat demuxer rather than -stream_loop: it keeps timestamps rising across
# repeats, so stream copy stays valid (no "non-monotonic DTS" on every frame after the first loop).
playlist() {  # $1 camera number, $2 first-pass start offset in seconds
  list="/tmp/cam$1.ffconcat"
  echo "ffconcat version 1.0" > "$list"
  printf "file '%s'\ninpoint %s\n" "$VIDEO" "$2" >> "$list"
  n=0
  while [ "$n" -lt 2000 ]; do
    printf "file '%s'\n" "$VIDEO" >> "$list"
    n=$(( n + 1 ))
  done
  echo "$list"
}

i=1
while [ "$i" -le "$NUM_CAMERAS" ]; do
  start=$(( (i - 1) * OFFSET_S ))
  list="$(playlist "$i" "$start")"
  if is_dark "$i"; then
    # Re-encode this stream only: the eq filter shifts the brightness once DARK_AFTER_S have passed.
    ffmpeg -hide_banner -loglevel error -re -f concat -safe 0 -i "$list" \
           -vf "eq=brightness='if(gte(t\\,$DARK_AFTER_S)\\,$DARK_LEVEL\\,0)':eval=frame" \
           -c:v libx264 -preset ultrafast -tune zerolatency -g 30 -pix_fmt yuv420p -an \
           -rtsp_transport tcp -f rtsp "$RTSP_SERVER/cam$i" &
    echo "cam$i -> $RTSP_SERVER/cam$i (starts at ${start}s, darkens by $DARK_LEVEL after ${DARK_AFTER_S}s)"
  else
    ffmpeg -hide_banner -loglevel error -re -f concat -safe 0 -i "$list" \
           -c copy -an -rtsp_transport tcp -f rtsp "$RTSP_SERVER/cam$i" &
    echo "cam$i -> $RTSP_SERVER/cam$i (starts at ${start}s)"
  fi
  i=$(( i + 1 ))
done
# Exit (and let docker restart the service) as soon as any publisher dies.
wait -n 2>/dev/null || wait
