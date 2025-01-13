import os
import json
import shutil
import pandas as pd

def main():
    """      Variables below should modify before running!          """
    PRED_DATA_PATH = "/media/argenit/Dataa/Ikra/MaskDINO/map_maskdino/record_jsons"
    dataset_path = "/media/argenit/Dataa/Ikra/chromo_datasets/bl/Kan3_v2"
    dest_path = "/media/argenit/Dataa/Ikra/chromo_datasets/bl/Kan3_low_acc"

    threshold = 0.8
    trial_name = "kan3_v2"

    json_file = os.path.join(PRED_DATA_PATH, trial_name, "gt.json")
    csv_file = os.path.join(PRED_DATA_PATH, trial_name, "accuracy_from_iou.csv")

    os.makedirs(dest_path, exist_ok=True)

    score_df = pd.read_csv(csv_file)
    
    with open(json_file, "r") as f:
        gt_data = json.load(f)
        images = (gt_data["images"])

    file_names = []
    for image_data in images:
        file_names.append((image_data["file_name"] + ".jpg"))
        
    score_df["file_names"] = file_names

    num_of_images = len(score_df[score_df["score_filtered_out"] < threshold])
    print(f"{num_of_images} of images found below {threshold} in {dataset_path}")

    low_score_images = score_df[score_df["score_filtered_out"] < threshold][["file_names", "score_filtered_out"]]

    for file_name in low_score_images["file_names"]:
        image_source = os.path.join(dataset_path, file_name)
        image_dest = os.path.join(dest_path, file_name)

        txt_file = os.path.splitext(file_name)[0] + ".txt"

        txt_source = os.path.join(dataset_path, txt_file)
        txt_dest = os.path.join(dest_path, txt_file)
        
        shutil.copy(image_source, image_dest)
        shutil.copy(txt_source, txt_dest)

    print(f"{num_of_images} images moved to {dest_path}")

if __name__ == "__main__":
    main()