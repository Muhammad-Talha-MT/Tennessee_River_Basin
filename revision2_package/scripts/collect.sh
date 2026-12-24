#!/usr/bin/env bash
# Copy the revision-2 results into one folder, revision2_package/ (copies; the originals stay). Run again after any change.
cd "$(dirname "$0")/../.."; D=revision2_package
mkdir -p $D/figures $D/tables $D/scripts
cp figures/revision2/*.{pdf,png} $D/figures/
cp figures/figS7_top_gauges.{pdf,png} $D/figures/          # unchanged figure whose companion is figS7b
cp reports/revision2/*.csv $D/tables/
cp scripts/revision2/*.{py,sh,md} $D/scripts/
sed -e 's#figures/revision2/#figures/#g' -e 's#reports/revision2/#tables/#g' reports/revision2_facts.md > $D/revision2_facts.md
sed -i 's#^- Code is in `scripts/revision2/`.*#- This folder: figures in `figures/`, tables in `tables/`, a copy of the new code in `scripts/`. Paths that start with `scripts/` or `src/` are those of the repository.#' $D/revision2_facts.md
