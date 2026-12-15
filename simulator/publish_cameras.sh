#!/bin/sh
# Publish NUM_CAMERAS simulated IP cameras to an RTSP server (Lab 2).
# Each camera replays the same recording at real-time pace, starting at a
# different offset so the eight streams do not show the same frame at once.
#   VIDEO        recording to replay         (default /media/sample_caurong.mp4)
#   RTSP_SERVER  rtsp://host:port            (default rtsp://rtsp-server:8554)
#   NUM_CAMERAS  number of streams cam1..camN (default 8)
#   OFFSET_S     seconds between start points (default 17)
set -eu
VIDEO="${VIDEO:-/media/sample_caurong.mp4}"
RTSP_SERVER="${RTSP_SERVER:-rtsp://rtsp-server:8554}"
NUM_CAMERAS="${NUM_CAMERAS:-8}"
OFFSET_S="${OFFSET_S:-17}"

i=1
while [ "$i" -le "$NUM_CAMERAS" ]; do
  start=$(( (i - 1) * OFFSET_S ))
  ffmpeg -hide_banner -loglevel warning -re -stream_loop -1 -ss "$start" -i "$VIDEO" \
         -c copy -rtsp_transport tcp -f rtsp "$RTSP_SERVER/cam$i" &
  echo "cam$i -> $RTSP_SERVER/cam$i (starts at ${start}s)"
  i=$(( i + 1 ))
done
# Exit (and let docker restart the service) as soon as any publisher dies.
wait -n 2>/dev/null || wait
