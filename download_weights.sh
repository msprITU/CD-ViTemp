#!/bin/bash
# Downloads the COCO base-trained ViT-L model of DE-ViT into weights/ unless it is already there.
WEIGHTS_FOLDER="https://drive.google.com/drive/folders/1m-o6w0yysk1KGLezh4AKrvrkonEAEk1U"
download_weight() {  # download_weight <Google Drive file id> <path>
  if [ ! -f "$2" ]; then
    mkdir -p "$(dirname "$2")"
    echo "Downloading $2"
    gdown "$1" -O "$2" || true
    if [ ! -s "$2" ]; then
      rm -f "$2"
      echo "Could not download $2"
      echo "Download it from $WEIGHTS_FOLDER and place it at this path."
      exit 1
    fi
  fi
}
download_weight 1pYSCOuNfilrS73uVDdzuDWOabdDjk1C4 weights/trained/few-shot/vitl_0089999.pth
download_weight 1M6MqILbuNq_cJ7AP9BVZc5HY6zt8Fouz weights/initial/background/background_prototypes.vitl14.pth
