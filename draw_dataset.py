import os
import matplotlib.pyplot as plt
from PIL import Image

def read_and_save_images(folder_path, output_path):
    image_files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    image_files.sort()
    image_files = image_files[:4]
    
    if len(image_files) < 4:
        return
    
    images = [Image.open(os.path.join(folder_path, img)) for img in image_files]
    
    fig, axes = plt.subplots(1, 4, figsize=(12, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i])
        ax.axis('off')  
        
        ax.set_xlabel(f"Image {i + 1}", fontsize=10, ha='center') 
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)  
    plt.close()

folder_path = "/home/argenit/Desktop/resimler/result_images"  
output_path = "/home/argenit/Desktop/resimler/results.png"  
read_and_save_images(folder_path, output_path)
