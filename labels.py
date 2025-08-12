import os
import pandas as pd

# Path to your images folder
image_folder = r"D:\sriram - project\image_folder"  # change path if needed
print(f"Looking in: {image_folder}")

# Check if folder exists
if not os.path.exists(image_folder):
    print(f"❌ Folder does not exist: {image_folder}")
    exit()

# Get all image files
image_files = [
    f for f in os.listdir(image_folder)
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
]

if not image_files:
    print("⚠️ No image files found in the folder.")
else:
    print(f"✅ Found {len(image_files)} images.")

# Save to CSV
if image_files:
    df = pd.DataFrame(image_files, columns=['image_name'])
    output_path = r"D:\sriram - project\image_list.csv"
    df.to_csv(output_path, index=False)
    print(f"📄 CSV saved at: {output_path}")
