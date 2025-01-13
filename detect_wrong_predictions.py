import os
import sys
import cv2
import json
import glob
import torch
import numpy as np

from detectron2.config import get_cfg
from maskdino import add_maskdino_config
from detectron2.modeling import build_model
from detectron2.projects.deeplab import add_deeplab_config

device = "cuda"
MASKDINO_IMG_SIZE = (800, 800)
CONFIG_FILE = "/media/argenit/Dataa/Ikra/MaskDINO/configs/coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml"
WEIGHTS = "/media/argenit/Dataa/Ikra/MaskDINO/output-bl-train-val1/model_final.pth"

def setup_model_config(config_file):

    cfg = get_cfg()

    add_deeplab_config(cfg)
    add_maskdino_config(cfg)

    cfg.TEST.DETECTIONS_PER_IMAGE = 50
    cfg.merge_from_file(config_file)
    cfg.MODEL.DEVICE = device

    return cfg

def create_segmentation_model(config, weights):
    
    config = setup_model_config(CONFIG_FILE)
    model = build_model(config) # Detectron2 function

    try:
        checkpoint = torch.load(WEIGHTS, map_location=device)
    
    except Exception:
        raise ValueError("Checkpoint could not load properly!\n.")
    
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model = model.to(device)

    return model

def preprocess_segmentation(image):

    height, width, _ = image.shape

    image_tensor = torch.as_tensor(image.astype("float16").transpose(2, 0, 1))
    image_tensor = image_tensor.to(device)

    inputs = {"image": image_tensor, "height": height, "width": width}

    return inputs

def get_results(fields):
    return fields["pred_masks"], fields["pred_boxes"], fields["scores"], fields["pred_classes"]

def check_contours(contours):
    
    if len(contours) > 1:   
        max_contour = max(contours, key=lambda x: x.shape[0])
        return max_contour
    
    return contours[0]

def adjust_coordinates(contours, image_size):

    return np.squeeze((contours / image_size[0]) , axis=1), np.squeeze((contours) , axis=1)

def inference(image_path, model):

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    input = preprocess_segmentation(image)
    predictions = model([input])[0]
    
    instances = predictions["instances"].to("cpu")

    masks, boxes, scores, classes = get_results(instances._fields)

    scores = scores.detach().cpu().numpy()

    """chromo_scores = np.sort(scores[:47])"""
    
    if scores.any():
        print(scores)
        print(scores.mean())
        return np.mean(scores)

    return 0

def check_is_folder(arg):
    
    if not os.path.exists(arg):
        raise FileNotFoundError(f"The path '{arg}' does not exist.")
    
    elif not os.path.isdir(arg):
        raise NotADirectoryError(f"The path '{arg}' not a directory.")
    
    else:
        print(f"The directory '{arg}' exists and is valid.")

    return arg

def main(dataset_path):

    try: 
        model = create_segmentation_model(CONFIG_FILE, WEIGHTS)
    except ValueError as e:
        print("Error: ", e)

    images = glob.glob(os.path.join(dataset_path, "*.jpg"))
    images.sort()

    print(images[0])
    scores = []
    
    for idx, image_path in enumerate(images):
        score = inference(image_path, model)

        break
        if score == 0:
            continue

        scores.append(score)
        if idx % 100 == 0:
            print(f"Processed {idx} images", end="\r")

    """print(scores)
    scores = np.array(scores)
    print(scores.mean())"""

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(f"Usage: {os.path.basename(__file__)}. <path_to_dataset_folder>")
        sys.exit(1)
    
    try:
        dataset_path = check_is_folder(sys.argv[1])
        print(f"Folder '{dataset_path}' is valid.")

    except (NotADirectoryError, FileNotFoundError) as e:
        print(f"{type(e).__name__}: {e}")
        sys.exit(1)

    main(dataset_path)

