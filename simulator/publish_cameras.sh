#!/bin/sh
# Publish NUM_CAMERAS simulated IP cameras to an RTSP server (Lab 2).
# Each camera replays the same recording at real-time pace, starting at a
# different offset so the eight streams do not show the same frame at once.
#   VIDEO         recording to replay                  (default /media/sample_caurong.mp4)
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

i=1
while [ "$i" -le "$NUM_CAMERAS" ]; do
  start=$(( (i - 1) * OFFSET_S ))
  if is_dark "$i"; then
    # Re-encode this stream only: the eq filter shifts the brightness once DARK_AFTER_S have passed.
    ffmpeg -hide_banner -loglevel warning -re -stream_loop -1 -ss "$start" -i "$VIDEO" \
           -vf "eq=brightness='if(gte(t\\,$DARK_AFTER_S)\\,$DARK_LEVEL\\,0)':eval=frame" \
           -c:v libx264 -preset ultrafast -tune zerolatency -g 50 -pix_fmt yuv420p -an \
           -rtsp_transport tcp -f rtsp "$RTSP_SERVER/cam$i" &
    echo "cam$i -> $RTSP_SERVER/cam$i (starts at ${start}s, darkens by $DARK_LEVEL after ${DARK_AFTER_S}s)"
  else
    ffmpeg -hide_banner -loglevel warning -re -stream_loop -1 -ss "$start" -i "$VIDEO" \
           -c copy -rtsp_transport tcp -f rtsp "$RTSP_SERVER/cam$i" &
    echo "cam$i -> $RTSP_SERVER/cam$i (starts at ${start}s)"
  fi
  i=$(( i + 1 ))
done
# Exit (and let docker restart the service) as soon as any publisher dies.
wait -n 2>/dev/null || wait
