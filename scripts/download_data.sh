#!/usr/bin/env bash
# Downloads the input dataset into data/input.
#
# Dataset: Berkeley Segmentation Dataset BSDS500 (500 natural images, 481x321),
#          a classic benchmark for edge/contour detection.
#          https://github.com/BIDS/BSDS500
# The image list is in scripts/bsds500_images.txt; files are fetched one by one
# (8 in parallel) so only the ~40 MB of images is downloaded and any git
# version works.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=data/input
LIST=scripts/bsds500_images.txt
RAW=https://raw.githubusercontent.com/BIDS/BSDS500/master/BSDS500/data/images
mkdir -p "$DEST"

echo "Downloading $(wc -l < "$LIST") BSDS500 images..."
# Each line looks like "train/100075.jpg" -> saved as data/input/train_100075.jpg
xargs -P 8 -n 1 sh -c 'f="$1"; out="'"$DEST"'/$(echo "$f" | tr / _)";
  [ -s "$out" ] || curl -fsSL --retry 3 -o "$out" "'"$RAW"'/$f"' _ < "$LIST"

COUNT=$(ls "$DEST" | wc -l)
echo "Done: $COUNT images in $DEST"
[ "$COUNT" -gt 0 ]
