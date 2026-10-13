#!/bin/bash
# Та же цепочка арифметики, что в GUI (Edit > Scalar fields > Arithmetic),
# но командной строкой CloudCompare — для воспроизводимости и резерва к демонстрации.
# Вход: data/source.txt. Выход: results/cc_dz.txt (все промежуточные поля)
# и results/cc_dz_rgb.txt (dz, переведённое в RGB шкалой dz_bwr.xml — проверка шкалы).
set -e
cd "$(dirname "$0")/.."
CC=/Applications/CloudCompare.app/Contents/MacOS/CloudCompare
OUT="$PWD/results"; mkdir -p "$OUT"
COMMON=(-SILENT -NO_TIMESTAMP -AUTO_SAVE OFF -C_EXPORT_FMT ASC -PREC 6 -SEP SPACE -ADD_HEADER)

"$CC" "${COMMON[@]}" -O data/source.txt \
  -COORD_TO_SF X -RENAME_SF LAST X_coord \
  -COORD_TO_SF Z -RENAME_SF LAST Z_coord \
  -SF_ADD_CONST a_X 0.1 -SF_OP_SF a_X MULT X_coord \
  -SF_ADD_CONST plane_z 1 -SF_OP_SF plane_z ADD a_X \
  -SF_ADD_CONST dz 0 -SF_OP_SF dz ADD Z_coord -SF_OP_SF dz SUB plane_z \
  -SAVE_CLOUDS FILE "$OUT/cc_dz.txt" > "$OUT/cc_log.txt" 2>&1

"$CC" "${COMMON[@]}" -O "$OUT/cc_dz.txt" \
  -SET_ACTIVE_SF dz -SF_COLOR_SCALE cloudcompare/dz_bwr.xml -SF_CONVERT_TO_RGB FALSE \
  -SAVE_CLOUDS FILE "$OUT/cc_dz_rgb.txt" >> "$OUT/cc_log.txt" 2>&1

grep -q "saved successfully" "$OUT/cc_log.txt" && echo "CloudCompare: results/cc_dz.txt, results/cc_dz_rgb.txt"
