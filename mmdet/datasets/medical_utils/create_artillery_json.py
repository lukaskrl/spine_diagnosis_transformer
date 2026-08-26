#%%
import SimpleITK as sitk
import os
import numpy as np
import pandas as pd
import json
import random


#%% Functions to handle ARTILLERY dataset

def resize_image(image, new_size):
    """
    Resize a SimpleITK image to a new size.
    
    Args:
        image: SimpleITK image object`
        new_size: Tuple of new dimensions (width, height, depth)
    
    Returns:
        resized_image: Resized SimpleITK image
    """
    # Get original image dimensions
    original_size = image.GetSize()
    
    # Calculate scaling factors for each dimension
    scale_factors = [new_size[i] / original_size[i] for i in range(len(new_size))]
    
    # Set up resampling filter
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing([image.GetSpacing()[i] / scale_factors[i] for i in range(len(scale_factors))])
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)
    
    # Resample the image
    resized_image = resampler.Execute(image)
    
    return resized_image

#%% Set up paths
base_path = '/home/lukas/data/ARTILLERY'
annotations_path = os.path.join(base_path, 'artillery_combined.xlsx')

data_path = os.path.join(base_path, 'images_full')
save_binary_path = os.path.join(base_path, 'binary_images_128x128x128')

# # Create directory if it doesn't exist
# os.makedirs(save_binary_path, exist_ok=True)

#%% Create JSON structure
data = {
    "info": {
        "description": "ARTILLERY dataset for BMD regression",
        "version": "1.0",
        "year": 2026,
        "contributor": "Lukas",
        "date_created": "2025/01/01"
    },
    "images": []
}


try:
    metadata_df = pd.read_excel(annotations_path, engine='openpyxl')
except ImportError:
    print("Warning: openpyxl not installed. Trying with default engine...")
    metadata_df = pd.read_excel(annotations_path)

print(f"Loaded {len(metadata_df)} records from Excel file")
print(f"Columns: {list(metadata_df.columns)}")

# Determine the ART ID column name (could be 'ART ID', 'art_id', 'ART_ID', etc.)
art_id_col = None
for col in metadata_df.columns:
    if 'art' in col.lower() and 'id' in col.lower():
        art_id_col = col
        break

if art_id_col is None:
    # Try to find it by checking if column values match the image file names
    for col in metadata_df.columns:
        sample_val = str(metadata_df[col].iloc[0])
        if sample_val.startswith('ART') and len(sample_val) >= 7:
            art_id_col = col
            break

if art_id_col is None:
    raise ValueError("Could not find ART ID column in Excel file. Please check column names.")

print(f"Using '{art_id_col}' as ART ID column")

# Process each CT scan
image_id = 0

for idx, row in metadata_df.iterrows():
    # Get ART ID
    art_id = str(row[art_id_col]).strip()
    
    # Skip if ART ID is empty or NaN
    if pd.isna(art_id) or art_id == '' or art_id == 'nan':
        print(f"Skipping row {idx}: empty ART ID")
        continue
    
    # Ensure ART ID has proper format (e.g., ART0001)
    if not art_id.startswith('ART'):
        # Try to format it
        if art_id.isdigit():
            art_id = f"ART{art_id.zfill(4)}"
        else:
            print(f"Warning: Unexpected ART ID format: {art_id}")
    
    image_id += 1
    print(f"Processing [{image_id}]: {art_id}")
    
    # Find the .nii.gz file for this ART ID
    nii_file = os.path.join(data_path, f"{art_id}.nii.gz")
    
    # Skip if the .nii.gz file doesn't exist
    if not os.path.exists(nii_file):
        print(f"Warning: .nii.gz file not found for {art_id}: {nii_file}")
        continue
    
    # Load and process the CT image
    try:
        ct_image = sitk.ReadImage(nii_file)
        image_size = ct_image.GetSize()
        image_spacing = ct_image.GetSpacing()
        image_origin = ct_image.GetOrigin()
        image_direction = ct_image.GetDirection()
        
        # Resize image to 128x128x128
        new_size = (128, 128, 128)
        resized_image = resize_image(ct_image, new_size)
        resized_image_array = sitk.GetArrayFromImage(resized_image)
        
        # Save resized image as numpy array
        np.save(os.path.join(save_binary_path, f"{art_id}.npy"), resized_image_array)
        
    except Exception as e:
        print(f"Error loading/processing image {art_id}: {e}")
        continue
    
    # Extract metadata from the row
    # Common column names (case-insensitive matching)
    bmd = None
    age = None
    t_score = None
    z_score = None
    time_gap = None
    

    age = float(row['Age'])
    bmd1 = float(row['BMD1 Value'])
    t_score1 = float(row['BMD1 T-score'])
    z_score1 = float(row['BMD1 Z-score'])
    bmd1_date = row['BMD1 Date']
    bmd2 = float(row['BMD2 Value'])
    t_score2 = float(row['BMD2 T-score'])
    z_score2 = float(row['BMD2 Z-score'])
    bmd2_date = row['BMD2 Date']

    ct_date = row['CT Date']

    # Skip if ct_date or bmd1_date are missing/invalid (required fields)
    if pd.isna(ct_date) or ct_date == '' or str(ct_date).strip() == '':
        print(f"Skipping {art_id}: missing CT date")
        continue
    if pd.isna(bmd1_date) or bmd1_date == '' or str(bmd1_date).strip() == '':
        print(f"Skipping {art_id}: missing BMD1 date")
        continue
    
    try:
        ct_date = pd.to_datetime(ct_date, dayfirst=True)
        bmd1_date = pd.to_datetime(bmd1_date, dayfirst=True)
        # bmd2_date is optional
        if pd.notna(bmd2_date) and str(bmd2_date).strip() != '':
            bmd2_date = pd.to_datetime(bmd2_date, dayfirst=True)
        else:
            bmd2_date = None
    except Exception as e:
        print(f"Skipping {art_id}: error converting dates - {e}")
        continue

    time_gap = (ct_date - bmd1_date).days / 30
    
    image_entry = {
        "id": image_id,
        "file_name": f"{art_id}.nii.gz",
        "art_id": art_id,
        "image_size": list(image_size),
        "image_spacing": list(image_spacing),
        "image_origin": list(image_origin),
        "image_direction": list(image_direction),
        "binary_path": f"binary_images_128x128x128/{art_id}.npy",
        "bmd1": bmd1,
        "bmd2": bmd2,
        "age": age,
        "t_score1": t_score1,
        "z_score1": z_score1,
        "t_score2": t_score2,
        "z_score2": z_score2,
        "time_gap": time_gap,
        "ct_date": ct_date,
        "bmd1_date": bmd1_date,
        "bmd2_date": bmd2_date
    }

    
    data["images"].append(image_entry)

print(f"\nProcessed {len(data['images'])} images")





#%% Save JSON file
# convert ct_date and bmd_date to string so it is JSON serializable

for img in data["images"]:
    print(img["art_id"])
    print(img["ct_date"], img["bmd1_date"], img["bmd2_date"])
    img["ct_date"] = pd.to_datetime(img["ct_date"]).strftime("%Y-%m-%d")
    img["bmd1_date"] = pd.to_datetime(img["bmd1_date"]).strftime("%Y-%m-%d")
    if img["bmd2_date"] is not None:
        img["bmd2_date"] = pd.to_datetime(img["bmd2_date"]).strftime("%Y-%m-%d")
    print(img["ct_date"], img["bmd1_date"], img["bmd2_date"])

output_path = os.path.join(base_path, 'annotations')
os.makedirs(output_path, exist_ok=True)


output_file = os.path.join(output_path, 'artillery_all_128x128x128.json')
with open(output_file, 'w') as f:
    json.dump(data, f, indent=4)

print(f"JSON saved to {output_file}")

#%% Create train and test splits
# Shuffle the list of image ids
# image_ids = [img["id"] for img in data["images"]]
# if time_gap is less than 6 months, skip
# check time_gap
# number of ids
print(f"Number of ids: {len(data['images'])}")

image_ids = [img["id"] for img in data["images"] if img["time_gap"] <= 6]
# number of image ids
print(f"Number of image ids: {len(image_ids)}")

random.shuffle(image_ids)

# Calculate split indices (80% train, 20% validation)
train_size = int(0.8 * len(image_ids))
train_ids = set(image_ids[:train_size])
val_ids = set(image_ids[train_size:])

# Create train and validation data
train_data = {
    "info": data["info"],
    "images": [img for img in data["images"] if img["id"] in train_ids]
}

val_data = {
    "info": data["info"],
    "images": [img for img in data["images"] if img["id"] in val_ids]
}

# Save train and validation JSON files
train_file = os.path.join(output_path, 'artillery_train_6months.json')
val_file = os.path.join(output_path, 'artillery_val_6months.json')

with open(train_file, 'w') as f:
    json.dump(train_data, f, indent=4)

with open(val_file, 'w') as f:
    json.dump(val_data, f, indent=4)

print(f"Train JSON saved with {len(train_data['images'])} images")
print(f"Validation JSON saved with {len(val_data['images'])} images")
print(f"Train JSON: {train_file}")
print(f"Validation JSON: {val_file}")

#%% Print summary statistics
if data["images"]:
    bmd_values = [img.get("bmd") for img in data["images"] if img.get("bmd") is not None]
    if bmd_values:
        print(f"\nBMD Statistics:")
        print(f"  Count: {len(bmd_values)}")
        print(f"  Mean: {np.mean(bmd_values):.3f}")
        print(f"  Std: {np.std(bmd_values):.3f}")
        print(f"  Min: {np.min(bmd_values):.3f}")
        print(f"  Max: {np.max(bmd_values):.3f}")

#%% create a fair representation dataset, by calculating the number of images in each class and then oversampling the classes with lower representation so they are the same number
path_to_json = os.path.join(base_path, 'annotations', 'artillery_all_128x128x128.json')
with open(path_to_json, 'r') as f:
    data = json.load(f)
    
# thresholds for the classes are based on the T/ Z score for osteoporosis, normal and osteopenia, check the age and bmd
# of the patinent and assign a class based on the T and Z score
for subject in data["images"]:
    age = subject["age"]
    bmd1 = subject["bmd1"]
    bmd2 = subject["bmd2"]
    t_score1 = subject["t_score1"]
    z_score1 = subject["z_score1"]
    t_score2 = subject["t_score2"]
    z_score2 = subject["z_score2"]
    if subject["age"] > 50:

        if t_score1 < -2.5:
            subject["class"] = "osteoporosis"
        elif t_score1 > -1:
            subject["class"] = "normal"
        else:
            subject["class"] = "osteopenia"
    else:
        if z_score1 < -2.5:
            subject["class"] = "osteoporosis"
        elif z_score1 > -1:
            subject["class"] = "normal"
        else:
            subject["class"] = "osteopenia" 

    print(subject["class"])

# save to json
with open(path_to_json, 'w') as f:
    json.dump(data, f, indent=4)

#%% oversample the classes with lower representation so they are the same number of images

#%% count the number of images in each class
# First, restrict to samples with time_gap <= 6 months (like above)
filtered_images = [img for img in data["images"] if abs(img["time_gap"]) <= 6]

class_counts = {}
for subject in filtered_images:
    class_name = subject["class"]
    if class_name not in class_counts:
        class_counts[class_name] = 0
    class_counts[class_name] += 1

print("Class counts (time_gap <= 6 months):", class_counts)

#%% oversample the classes with lower representation so they are the same number of images
# We will oversample (with replacement) minority classes up to the size of the majority class.
output_path = os.path.join(base_path, 'annotations')
# Group images by class
images_by_class = {}
for subject in filtered_images:
    cls = subject["class"]
    if cls not in images_by_class:
        images_by_class[cls] = []
    images_by_class[cls].append(subject)

# Determine target number of samples per class (max class size)
max_count = max(class_counts.values()) if class_counts else 0
print(f"Target samples per class after oversampling: {max_count}")

balanced_images = []
new_id = 10000

for cls, imgs in images_by_class.items():
    n = len(imgs)
    if n == 0:
        continue

    # Keep original images (copy to avoid modifying original dicts)
    for img in imgs:
        new_img = img.copy()
        new_id += 1
        new_img["id"] = new_id
        balanced_images.append(new_img)

    # Oversample with replacement until we reach max_count
    needed = max_count - n
    for _ in range(needed):
        sampled = random.choice(imgs)
        new_img = sampled.copy()
        new_id += 1
        new_img["id"] = new_id
        balanced_images.append(new_img)

print(f"Total images after oversampling: {len(balanced_images)}")

# Shuffle balanced images
random.shuffle(balanced_images)

# Recreate train/val split (80/20) on the balanced, time_gap <= 6 dataset
balanced_ids = [img["id"] for img in balanced_images]
train_size_balanced = int(0.8 * len(balanced_ids))
train_ids_balanced = set(balanced_ids[:train_size_balanced])
val_ids_balanced = set(balanced_ids[train_size_balanced:])

balanced_train_data = {
    "info": data["info"],
    "images": [img for img in balanced_images if img["id"] in train_ids_balanced]
}

balanced_val_data = {
    "info": data["info"],
    "images": [img for img in balanced_images if img["id"] in val_ids_balanced]
}

# Save balanced JSONs
balanced_all_file = os.path.join(output_path, 'artillery_all_192x192x192_balanced.json')
balanced_train_file = os.path.join(output_path, 'artillery_train_192x192x192_balanced.json')
balanced_val_file = os.path.join(output_path, 'artillery_val_192x192x192_balanced.json')



print(f"Balanced ALL JSON saved with {len(balanced_images)} images: {balanced_all_file}")
print(f"Balanced TRAIN JSON saved with {len(balanced_train_data['images'])} images: {balanced_train_file}")
print(f"Balanced VAL JSON saved with {len(balanced_val_data['images'])} images: {balanced_val_file}")

with open(balanced_all_file, 'w') as f:
    json.dump({"info": data["info"], "images": balanced_images}, f, indent=4)

with open(balanced_train_file, 'w') as f:
    json.dump(balanced_train_data, f, indent=4)

with open(balanced_val_file, 'w') as f:
    json.dump(balanced_val_data, f, indent=4)


#%% add the subject class for the individual dataset to the json
path_to_json = os.path.join(base_path, 'annotations', 'artillery_individual_all.json')
with open(path_to_json, 'r') as f:
    data = json.load(f)

for subject in data["images"]:
    age = subject["age"]
    bmd = subject["bmd"]
    t_score = subject["t_score"]
    z_score = subject["z_score"]
    if subject["age"] > 50:

        if t_score < -2.5:
            subject["class"] = "osteoporosis"
        elif t_score > -1:
            subject["class"] = "normal"
        else:
            subject["class"] = "osteopenia"
    else:
        if z_score < -2.5:
            subject["class"] = "osteoporosis"
        elif z_score > -1:
            subject["class"] = "normal"
        else:
            subject["class"] = "osteopenia" 

    print(subject["class"])

#%%
with open(path_to_json, 'w') as f:
    json.dump(data, f, indent=4)

# now create train and val splits from this json
image_ids = [img["id"] for img in data["images"]]
random.shuffle(image_ids)

# Calculate split indices (80% train, 20% validation)
train_size = int(0.8 * len(image_ids))
train_ids = set(image_ids[:train_size])
val_ids = set(image_ids[train_size:])

train_data = {
    "info": data["info"],
    "images": [img for img in data["images"] if img["id"] in train_ids]
}

val_data = {
    "info": data["info"],
    "images": [img for img in data["images"] if img["id"] in val_ids]
}

train_file = os.path.join(base_path, 'annotations', 'artillery_individual_train_6months.json')
val_file = os.path.join(base_path, 'annotations', 'artillery_individual_val_6months.json')

with open(train_file, 'w') as f:
    json.dump(train_data, f, indent=4)

with open(val_file, 'w') as f:
    json.dump(val_data, f, indent=4)

print(f"Train JSON saved with {len(train_data['images'])} images")
print(f"Validation JSON saved with {len(val_data['images'])} images")
print(f"Train JSON: {train_file}")
print(f"Validation JSON: {val_file}")

#%% Check the statistics of splits
path_to_json = os.path.join(base_path, 'annotations', 'folds_6months_128x128x128', 'fold_1_test.json')
with open(path_to_json, 'r') as f:
    data = json.load(f)

# count the number of images in each class, and also count how many ids have time_gap <= 6 and higher than 6
class_counts = {}
for subject in data["images"]:
    class_name = subject["class"]
    if class_name not in class_counts:
        class_counts[class_name] = 0
    class_counts[class_name] += 1

print("Class counts:", class_counts)

time_gap_counts = {}
for subject in data["images"]:
    time_gap = subject["time_gap"]
    if time_gap not in time_gap_counts:
        time_gap_counts[time_gap] = 0
    time_gap_counts[time_gap] += 1

print("Time gap counts:", time_gap_counts)
# number of subjects with time_gap <= 6
number_of_subjects_with_time_gap_less_than_6 = len([img for img in data["images"] if img["time_gap"] <= 6])
print("Number of subjects with time_gap <= 6:", number_of_subjects_with_time_gap_less_than_6)
# number of subjects with time_gap > 6
number_of_subjects_with_time_gap_greater_than_6 = len([img for img in data["images"] if img["time_gap"] > 6])
print("Number of subjects with time_gap > 6:", number_of_subjects_with_time_gap_greater_than_6)

#%% Create 5-fold stratified splits with 80% train and 20% test maintaining class distribution
from sklearn.model_selection import StratifiedKFold

path_to_json = os.path.join(base_path, 'annotations', 'artillery_all_128x128x128.json')
with open(path_to_json, 'r') as f:
    data = json.load(f)

# Prepare data for stratified k-fold
images = data["images"]
class_labels = np.array([img["class"] for img in images])

# Create stratified k-fold splitter (5 folds, 80/20 split per fold)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Create a directory for fold splits
folds_output_path = os.path.join(base_path, 'annotations', 'folds')
os.makedirs(folds_output_path, exist_ok=True)

fold_num = 0
for train_indices, test_indices in skf.split(images, class_labels):
    fold_num += 1
    print(f"\n--- Fold {fold_num} ---")
    
    # Get train and test sets for this fold
    train_images = [images[i] for i in train_indices]
    test_images = [images[i] for i in test_indices]
    
    # Calculate and print class distribution for this fold
    train_classes = [img["class"] for img in train_images]
    test_classes = [img["class"] for img in test_images]
    
    train_class_counts = {}
    for cls in train_classes:
        train_class_counts[cls] = train_class_counts.get(cls, 0) + 1
    
    test_class_counts = {}
    for cls in test_classes:
        test_class_counts[cls] = test_class_counts.get(cls, 0) + 1
    
    print(f"Train set: {len(train_images)} images")
    print(f"  Class distribution: {train_class_counts}")
    print(f"Test set: {len(test_images)} images")
    print(f"  Class distribution: {test_class_counts}")
    
    # Create train and test data dictionaries
    fold_train_data = {
        "info": data["info"],
        "images": train_images
    }
    
    fold_test_data = {
        "info": data["info"],
        "images": test_images
    }
    
    # Save fold train and test files
    fold_train_file = os.path.join(folds_output_path, f'fold_{fold_num}_train.json')
    fold_test_file = os.path.join(folds_output_path, f'fold_{fold_num}_test.json')
    
    with open(fold_train_file, 'w') as f:
        json.dump(fold_train_data, f, indent=4)
    
    with open(fold_test_file, 'w') as f:
        json.dump(fold_test_data, f, indent=4)
    
    print(f"  Saved: {fold_train_file}")
    print(f"  Saved: {fold_test_file}")

print(f"\n✓ Created 5-fold stratified splits in {folds_output_path}")
print("Each fold maintains the same class distribution as the original dataset")

#%% Create 5-fold stratified splits with time_gap <= 6 months filter
from sklearn.model_selection import StratifiedKFold

path_to_json = os.path.join(base_path, 'annotations', 'artillery_all_128x128x128.json')
with open(path_to_json, 'r') as f:
    data = json.load(f)

# Filter data to only include images with time_gap <= 6 months
filtered_images = [img for img in data["images"] if np.abs(img["time_gap"]) <= 6]
print(f"\nFiltered to {len(filtered_images)} images with time_gap <= 6 months")
print(f"(Original dataset had {len(data['images'])} images)")

# Prepare data for stratified k-fold
class_labels = np.array([img["class"] for img in filtered_images])

# Print class distribution of filtered data
filtered_class_counts = {}
for img in filtered_images:
    cls = img["class"]
    filtered_class_counts[cls] = filtered_class_counts.get(cls, 0) + 1
print(f"Filtered class distribution: {filtered_class_counts}")

# Create stratified k-fold splitter (5 folds, 80/20 split per fold)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Create a directory for fold splits with 6-month filter
folds_6m_output_path = os.path.join(base_path, 'annotations', 'folds_6months_128x128x128')
os.makedirs(folds_6m_output_path, exist_ok=True)

fold_num = 0
for train_indices, test_indices in skf.split(filtered_images, class_labels):
    fold_num += 1
    print(f"\n--- Fold {fold_num} (6 months) ---")
    
    # Get train and test sets for this fold
    train_images = [filtered_images[i] for i in train_indices]
    test_images = [filtered_images[i] for i in test_indices]
    
    # Calculate and print class distribution for this fold
    train_classes = [img["class"] for img in train_images]
    test_classes = [img["class"] for img in test_images]
    
    train_class_counts = {}
    for cls in train_classes:
        train_class_counts[cls] = train_class_counts.get(cls, 0) + 1
    
    test_class_counts = {}
    for cls in test_classes:
        test_class_counts[cls] = test_class_counts.get(cls, 0) + 1
    
    print(f"Train set: {len(train_images)} images")
    print(f"  Class distribution: {train_class_counts}")
    print(f"Test set: {len(test_images)} images")
    print(f"  Class distribution: {test_class_counts}")
    
    # Create train and test data dictionaries
    fold_train_data = {
        "info": data["info"],
        "images": train_images
    }
    
    fold_test_data = {
        "info": data["info"],
        "images": test_images
    }
    
    # Save fold train and test files
    fold_train_file = os.path.join(folds_6m_output_path, f'fold_{fold_num}_train.json')
    fold_test_file = os.path.join(folds_6m_output_path, f'fold_{fold_num}_test.json')
    
    with open(fold_train_file, 'w') as f:
        json.dump(fold_train_data, f, indent=4)
    
    with open(fold_test_file, 'w') as f:
        json.dump(fold_test_data, f, indent=4)
    
    print(f"  Saved: {fold_train_file}")
    print(f"  Saved: {fold_test_file}")

print(f"\n✓ Created 5-fold stratified splits (6 months filter) in {folds_6m_output_path}")
print("Each fold maintains the same class distribution and includes only time_gap <= 6 months") 