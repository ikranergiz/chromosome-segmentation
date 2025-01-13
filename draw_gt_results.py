import os
import sys
import cv2
import glob
import torch
import numpy as np


rectangle_color = (0, 0, 0)
text_color = (255, 255, 255)
font = cv2.FONT_HERSHEY_DUPLEX
font_scale = 0.6
thickness = 1

def validate_folder(arg):
    if not arg:
        raise ValueError("No folder path provided. Please provide an image folder path as an argument.")
    
    if not os.path.isdir(arg):
        raise FileNotFoundError(f" '{arg}' is not a valid folder.")
    
    return arg

def get_x_y_coords(coords):
    return np.array(coords[::2]), np.array(coords[1::2])

def adjust_coords(coord_list, image_shape):

    for coord in coord_list:
        
        coord[::2] = [element * image_shape[1] for element in coord[::2]]
        coord[1::2] = [element * image_shape[0] for element in coord[1::2]]
    
    return coord_list

def get_real_data(label):

    with open(label, 'r') as label_file:
        label_data = label_file.readlines()
        label_file.close()

    class_list, coord_list, angle_list = [], [], []

    for label in label_data:
        class_id, angle, *coords = map(float, label.strip().split())

        class_list.append(int(class_id))
        coord_list.append(coords)
        angle_list.append(int(angle))
    
    return class_list, angle_list, coord_list

def get_data(image_path):

    images = glob.glob(os.path.join(image_path, "*.jpg"))
    labels = glob.glob(os.path.join(image_path, "*.txt"))

    images.sort()
    labels.sort()

    return images, labels

def plot_gt_and_pred(image, gt_coords, gt_classes, gt_bboxes):

    for gt_bbox, gt_coord, gt_class in zip(gt_bboxes, gt_coords, gt_classes):

        x1, y1, x2, y2 = gt_bbox

        #cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 1)
        #cv2.rectangle(image, (x1, y1), (x1 + 60, y1 - 20), rectangle_color, -1)

        #image = cv2.putText(image, f"{gt_class}", (x1, y1 - 3), font, font_scale, text_color, thickness, cv2.LINE_AA)

        gt_coord = np.array(gt_coord).reshape((-1, 1, 2)).astype(np.int32)
        
        for c in gt_coord:
            cv2.polylines(image, pts=[c], isClosed=True, color=(255, 0, 0), thickness=2)

    return image

def classification(model, cropped_chromosomes, LP_object):
        
    with torch.no_grad():
        pred_class_outputs, angle_outputs = model(cropped_chromosomes)

    pred_class_outputs = pred_class_outputs.cpu().numpy()

    pred_classes = LP_object(pred_class_outputs).numpy().reshape(-1)

    return pred_classes

def save_cropped_chromosomes(cropped_chromosomes, crop_image_folder):

    for idx, cropped_image in enumerate(cropped_chromosomes):

        cropped_save_path = os.path.join(crop_image_folder, f"cropped_{idx}.png") 
        cv2.imwrite(cropped_save_path, cropped_image)

def main(image_folder):

    images, labels = get_data(image_folder)

    gt_folder = os.path.join(image_folder, "gt_results")
    os.makedirs(gt_folder, exist_ok=True)

    for image_path, label_path in zip(images, labels):
    
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (1024, 1024))

        image_file = image_path.split("/")[-1]
        image_name, _ = os.path.splitext(image_file)

        gt_classes, gt_angles, coord_list = get_real_data(label_path)
        coord_list = adjust_coords(coord_list, image_shape=image.shape)

        gt_bboxes, gt_coords = [], []

        for coords in coord_list:

            x_coords, y_coords = get_x_y_coords(coords)
            
            bbox = tuple(map(int, (min(x_coords), min(y_coords), max(x_coords), max(y_coords))))
            
            coords = np.array(coords).reshape((-1, 1, 2)).astype(np.int32)

            gt_bboxes.append(bbox)
            gt_coords.append(coords)

        image = plot_gt_and_pred(image, gt_coords, gt_classes, gt_bboxes)
    
        save_folder = os.path.join(gt_folder, image_file)
        cv2.imwrite(save_folder, image)
        
       
if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(f"Usage: {os.path.basename(__file__)}. <path_to_image_folder>")
        sys.exit(1)
    
    try:
        image_folder = validate_folder(sys.argv[1])
        print(f"File '{image_folder}' is valid.")

    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}")
        sys.exit(1)

    try:
        main(image_folder)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


