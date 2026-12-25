#!/usr/bin/env bash
set -euo pipefail

DEST_DIR="${1:-data}"
TAR_NAME="VOCtrainval_11-May-2012.tar"
EXPECTED_MD5="6cd6e144f989b92b3379bac3b3de84fd"
URL="https://data.pjreddie.com/files/VOCtrainval_11-May-2012.tar"

mkdir -p "${DEST_DIR}"
cd "${DEST_DIR}"

if [ -d "VOCdevkit/VOC2012/SegmentationClass" ]; then
    echo "PASCAL VOC 2012 already present at $(pwd)/VOCdevkit/VOC2012"
    exit 0
fi

echo "Downloading PASCAL VOC 2012 to $(pwd)/${TAR_NAME} ..."
curl -L --fail --retry 3 -C - -o "${TAR_NAME}" "${URL}"

ACTUAL_MD5=$(md5sum "${TAR_NAME}" | awk '{print $1}')
if [ "${ACTUAL_MD5}" != "${EXPECTED_MD5}" ]; then
    echo "ERROR: MD5 mismatch! Expected ${EXPECTED_MD5}, got ${ACTUAL_MD5}" >&2
    exit 1
fi
echo "MD5 verified: ${ACTUAL_MD5}"

echo "Extracting ${TAR_NAME} ..."
tar -xf "${TAR_NAME}"
echo "Done! VOC 2012 ready at $(pwd)/VOCdevkit/VOC2012"
