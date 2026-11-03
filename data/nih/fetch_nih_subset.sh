cat << 'EOF' > ~/cxr_project/data/fetch_nih_subset.sh
#!/bin/bash
set -e

# Target paths
DATA_DIR="$HOME/cxr_project/data/nih"
mkdir -p "${DATA_DIR}/images"
cd "${DATA_DIR}"

KAGGLE_BIN="$HOME/cxr_env/bin/kaggle"

echo "=== 1. Downloading Master Labels & Metadata ==="
${KAGGLE_BIN} datasets download -d nih-chest-xrays/data -f Data_Entry_2017.csv

echo "=== 2. Downloading & Extracting Image Archives ==="
# images_001.zip has 4,999 scans; 002 and 003 have 10,000 each -> Total: 24,999 scans
ARCHIVES=("images_001.zip" "images_002.zip" "images_003.zip")

for archive in "${ARCHIVES[@]}"; do
    echo "Downloading ${archive}..."
    ${KAGGLE_BIN} datasets download -d nih-chest-xrays/data -f "${archive}"

    echo "Extracting ${archive} directly into images/..."
    # The archives contain an internal 'images/' subfolder; -j flattens all files directly into the target folder
    unzip -q -j "${archive}" -d images/

    echo "Removing ${archive} to conserve disk space..."
    rm -f "${archive}"
done

echo "=== 3. Download and Extraction Complete ==="
TOTAL_IMAGES=$(ls -1 images/*.png 2>/dev/null | wc -l)
echo "Total extracted images in images/: ${TOTAL_IMAGES}"
EOF

chmod +x ~/cxr_project/data/fetch_nih_subset.sh
