import os
import glob
import shutil
import random

def main():
    path = "/media/argenit/Dataa/Ikra/chromo_datasets/bl/Kan1_v2_Kan3_v2"

    dataset_path = os.path.join(path)
    dest_path = os.path.join(path, "val")

    num_of_images = 1000
    seed = 4

    os.makedirs(dest_path, exist_ok=True)

    images = glob.glob(os.path.join(dataset_path, "*.jpg"))
    random.Random(seed).shuffle(images)

    val_images = images[:num_of_images]
    
    for image_source in val_images:
        file_name = os.path.splitext(image_source.split("/")[-1])[0]

        image_dest = os.path.join(dest_path, (file_name + ".jpg"))

        txt_source = os.path.join(dataset_path, (file_name + ".txt"))
        txt_dest = os.path.join(dest_path, (file_name + ".txt"))
        
        shutil.move(image_source, image_dest)
        shutil.move(txt_source, txt_dest)
        
    print(f"{num_of_images} of randomly selected images in {dataset_path} moved to {dest_path}")






if __name__ == "__main__":
    main()