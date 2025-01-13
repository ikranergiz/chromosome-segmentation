import pandas as pd
import matplotlib.pyplot as plt

file_path = "/home/argenit/Desktop/resimler/veriler.csv" 
data = pd.read_csv(file_path, skiprows=2) 

data = data.rename(columns={
    "Unnamed: 2": "iteration",
    "Unnamed: 3": "train_loss",
    "Unnamed: 4": "*segm*AP[0.5@0.95]",
    "Unnamed: 7": "*bbox*AP[0.5@0.95]"
})

iteration = data["iteration"]
train_loss = data["train_loss"]
segm_ap = data["*segm*AP[0.5@0.95]"]
bbox_ap = data["*bbox*AP[0.5@0.95]"]

iteration = pd.to_numeric(iteration, errors='coerce')
train_loss = pd.to_numeric(train_loss, errors='coerce')
segm_ap = pd.to_numeric(segm_ap, errors='coerce')
bbox_ap = pd.to_numeric(bbox_ap, errors='coerce')

plt.figure(figsize=(7, 6))
plt.plot(iteration, train_loss, label='Train Loss', color='#92c5de', linewidth=2)
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('Train Loss', fontsize=12)
plt.title('Train Loss vs Iteration', fontsize=14)
plt.xlim(left=0)  
plt.ylim(bottom=0)  
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("train_loss_vs_iteration.png")

plt.figure(figsize=(7, 6))
plt.plot(iteration, segm_ap, label='Segmentation AP[0.5@0.95]', color='#c2a5cf', linewidth=2)
plt.plot(iteration, bbox_ap, label='Bounding box AP[0.5@0.95]', color='#fee08b', linewidth=2)
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('AP Score', fontsize=12)
plt.title('Segmentation & Bounding Box AP vs Iteration', fontsize=14)
plt.xlim(left=0) 
plt.ylim(bottom=0, top=100) 
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("segm_bbox_ap_vs_iteration.png")
