import os
import shutil

def main():
    """      Variables below should modify before running!          """
    dataset_path = "/media/argenit/Dataa/Ikra/chromo_datasets/bl/Kan3_v2_low_acc"
    dest_path = "/media/argenit/Dataa/Ikra/chromo_datasets/bl/new_dataset"

    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"{dataset_path} does not exists!")
    
    if not os.path.isdir(dest_path):
        raise FileNotFoundError(f"{dest_path} does not exists!")
    
    files = os.listdir(dataset_path)
    for file_name in files:
        
        source = os.path.join(dataset_path, file_name)
        dest = os.path.join(dest_path, file_name)
    
        shutil.copy(source, dest)
        
    print(f"All images in {dataset_path} moved to {dest_path}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")