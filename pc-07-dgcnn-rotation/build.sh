#!/bin/bash
# Сборка PDF из slides.html через headless Chrome.
cd "$(dirname "$0")"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu \
  --no-pdf-header-footer --run-all-compositor-stages-before-draw --virtual-time-budget=3000 \
  --print-to-pdf="PC07_Chashchin.pdf" "file://$PWD/slides.html" 2>/dev/null
ls -lh PC07_Chashchin.pdf
