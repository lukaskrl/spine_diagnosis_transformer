#%%
import SimpleITK as sitk
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import json


# get bounding box
# sitk_image = sitk.ReadImage('/home/lukas/data/spine/VerSe2020/02_validation/verse024/verse024_CT-sag.nii.gz')
# sitk_seg = sitk.ReadImage('/home/lukas/data/spine/VerSe2020/02_validation/verse024/verse024_CT-sag_seg.nii.gz')
# landmarks_json = json.load(open('/home/lukas/data/spine/VerSe2020/02_validation/verse024/verse024_CT-sag_iso-ctd.json'))


# L6
# sitk_image = sitk.ReadImage('/home/lukas/data/VerSe2020/01_training/verse519/verse519_CT-iso.nii.gz')
# sitk_seg = sitk.ReadImage('/home/lukas/data/VerSe2020/01_training/verse519/verse519_CT-iso_seg.nii.gz')
# landmarks_json = json.load(open('/home/lukas/data/VerSe2020/01_training/verse519/verse519_CT-iso_iso-ctd.json'))

# sitk_image = sitk.ReadImage('/home/lukas/data/VerSe2020/01_training/verse406/verse406_verse214_CT-sag.nii.gz')
# sitk_seg = sitk.ReadImage('/home/lukas/data/VerSe2020/01_training/verse406/verse406_verse214_CT-sag_seg.nii.gz')
# landmarks_json = json.load(open('/home/lukas/data/VerSe2020/01_training/verse514/verse514_iso-ctd.json'))

# T13
sitk_image = sitk.ReadImage('/home/lukas/data/VerSe2020/01_training/verse588/verse588_CT-sag.nii.gz')
sitk_seg = sitk.ReadImage('/home/lukas/data/VerSe2020/01_training/verse588/verse588_CT-sag_seg.nii.gz')


# sitk_image = sitk.ReadImage('/home/lukas/data/spine/images/1.3.6.1.4.1.9328.50.4.0001.nii.gz')
# sitk_seg = sitk.ReadImage('/home/lukas/data/spine/labels/1.3.6.1.4.1.9328.50.4.0001_seg.nii.gz')


# sitk_image = sitk.ReadImage('/home/lukas/data/amos22/imagesVa/amos_0013.nii.gz')
# sitk_seg = sitk.ReadImage('/home/lukas/data/amos22/labelsVa/amos_0013.nii.gz')


import SimpleITK as sitk
import numpy as np



def get_bounding_box_largest_island(image: sitk.Image):
    """
    Extracts bounding boxes from a segmentation image, keeping only the largest
    connected component (island) for each label.

    Args:
        image: A SimpleITK Image object representing the segmentation map.
               Pixel values are expected to be integer labels.

    Returns:
        A tuple containing:
        - bounding_boxes (list): A list of bounding boxes. Each bounding box
                                 is a list [x_min, y_min, z_min, size_x, size_y, size_z]
                                 in pixel coordinates. Note: Size is calculated as max_coord - min_coord.
        - kept_labels (list): A list of the original integer labels corresponding
                              to the returned bounding boxes.
    """
    image_array = sitk.GetArrayFromImage(image)
    unique_labels = np.unique(image_array)
    # Remove background label 0 if it exists
    labels_to_process = unique_labels[unique_labels != 0]

    bounding_boxes = []
    kept_labels = [] # Store labels for which we found a bbox

    # Prepare filters outside the loop for efficiency
    cc_filter = sitk.ConnectedComponentImageFilter()
    stats_filter = sitk.LabelShapeStatisticsImageFilter()

    for label in labels_to_process:
        # 1. Create binary mask for the current label
        # Ensure mask is uint8 or similar integer type for ConnectedComponent filter
        mask_array = (image_array == label).astype(np.uint8)
        if np.sum(mask_array) == 0: # Skip if label somehow has no pixels
             print(f"Label {label}: No pixels found in initial mask. Skipping.")
             continue
        mask_image = sitk.GetImageFromArray(mask_array)
        # Copy spatial information from original image (important if using physical space later)
        mask_image.CopyInformation(image)

        # 2. Find connected components (islands) within this label's mask
        # The output `connected_components_img` will have islands labeled 1, 2, 3...
        connected_components_img = cc_filter.Execute(mask_image)
        num_islands = cc_filter.GetObjectCount()

        if num_islands == 0:
            # This case should ideally not happen if np.sum(mask_array) > 0, but safety check
            print(f"Label {label}: ConnectedComponentFilter found 0 islands. Skipping.")
            continue
        elif num_islands == 1:
            # If only one island, no need to find the largest, just use the original mask
            largest_island_mask_array = mask_array
        else:
            print(f"Label {label}: Found {num_islands} islands. Finding largest...")
            # 3. Calculate statistics for each island to find the largest
            stats_filter.Execute(connected_components_img)

            largest_island_label_id = 0
            max_pixels = 0
            
            # Iterate through the labels assigned by ConnectedComponentImageFilter (1, 2, ..., num_islands)
            component_labels = stats_filter.GetLabels()
            if not component_labels: # Check if GetLabels() returned empty list
                print(f"Label {label}: LabelShapeStatisticsImageFilter returned no labels. Skipping.")
                continue
                
            for island_id in component_labels: # component_labels usually range from 1 up to num_islands
                num_pixels = stats_filter.GetNumberOfPixels(island_id)
                if num_pixels > max_pixels:
                    max_pixels = num_pixels
                    largest_island_label_id = island_id

            if largest_island_label_id == 0:
                 # Should not happen if num_islands > 0 and GetLabels() is not empty
                 print(f"Label {label}: Could not identify largest island label ID. Skipping.")
                 continue

            # 4. Create a mask containing only the largest island
            connected_components_array = sitk.GetArrayFromImage(connected_components_img)
            largest_island_mask_array = (connected_components_array == largest_island_label_id).astype(np.uint8)

        # 5. Calculate the bounding box from the largest island mask
        indices = np.nonzero(largest_island_mask_array)

        if indices[0].size == 0:
            # Safety check in case the largest island mask is somehow empty
            print(f"Label {label}: Largest island mask is empty after processing. Skipping.")
            continue

        # indices are returned as a tuple of arrays: (z_indices, y_indices, x_indices)
        min_coords = np.min(indices, axis=1) # Array shape (3,) -> [z_min, y_min, x_min]
        max_coords = np.max(indices, axis=1) # Array shape (3,) -> [z_max, y_max, x_max]

        # Calculate size = max_coord - min_coord.
        # Add +1 if you need inclusive size (e.g., a single pixel has size 1,1,1).
        # Sticking to max - min to match original code's likely intent.
        size = (max_coords - min_coords).astype(float) # Array shape (3,) -> [size_z, size_y, size_x]

        # Get the origin (minimum corner)
        origin = min_coords.astype(float) # Array shape (3,) -> [z_min, y_min, x_min]

        # Format the bounding box as [x_min, y_min, z_min, size_x, size_y, size_z]
        # Ensure floating point numbers for consistency if needed, although pixel coords are often int.
        bounding_box = [
            float(origin[2]), float(origin[1]), float(origin[0]), # x_min, y_min, z_min
            float(size[2]), float(size[1]), float(size[0])       # size_x, size_y, size_z
        ]

        bounding_boxes.append(bounding_box)
        kept_labels.append(int(label)) # Keep track of the original label

    # add 1 to labels >= 20 and set 29 to 20
    kept_labels = np.array(kept_labels)

    kept_labels[kept_labels >= 20] += 1
    kept_labels[kept_labels == 29] = 20

    # kept lables to python int so it is jason serializable
    kept_labels = [int(label) for label in kept_labels]

    return bounding_boxes, kept_labels

# Example Usage (assuming you have a sitk.Image called 'segmentation_image'):
# try:
#     bboxes, labels = get_bounding_box_largest_island(segmentation_image)
#     print("Bounding Boxes:")
#     for bbox, label in zip(bboxes, labels):
#         print(f"  Label {label}: {bbox}")
# except Exception as e:
#     print(f"An error occurred: {e}")
bounding_boxes_og, labels = get_bounding_box_largest_island(sitk_seg)

# display image and seg
image = sitk.GetArrayFromImage(sitk_image)
seg = sitk.GetArrayFromImage(sitk_seg)
print("labels: ", labels)

print("labels seg: ", np.unique(seg))
# print type of labels
print(type(labels))

#%% resize both





def resize_image_and_bboxes(image, bboxes, new_size):
    """
    Resize a SimpleITK image and adjust bounding boxes accordingly.
    
    Args:
        image: SimpleITK image object
        bboxes: List of bounding boxes, each as [x_min, y_min, x_max, y_max] or 
                [x_min, y_min, z_min, x_max, y_max, z_max] for 3D
        new_size: Tuple of new dimensions (width, height) or (width, height, depth)
    
    Returns:
        tuple: (resized_image, adjusted_bboxes)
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
    
    # Adjust bounding boxes
    adjusted_bboxes = []
    for bbox in bboxes:
        if len(bbox) == 4:  # 2D bounding box [x_min, y_min, x_max, y_max]
            adjusted_bbox = [
                bbox[0] * scale_factors[0],  # x_min
                bbox[1] * scale_factors[1],  # y_min
                bbox[2] * scale_factors[0],  # x_max
                bbox[3] * scale_factors[1]   # y_max
            ]
        elif len(bbox) == 6:  # 3D bounding box [x_min, y_min, z_min, x_max, y_max, z_max]
            adjusted_bbox = [
                bbox[0] * scale_factors[0],  # x_min
                bbox[1] * scale_factors[1],  # y_min
                bbox[2] * scale_factors[2],  # z_min
                bbox[3] * scale_factors[0],  # x_max
                bbox[4] * scale_factors[1],  # y_max
                bbox[5] * scale_factors[2]   # z_max
            ]
        else:
            raise ValueError(f"Unsupported bounding box format: {len(bbox)} coordinates")
        
        adjusted_bboxes.append(adjusted_bbox)
    
    return resized_image, adjusted_bboxes 


def crop_background_and_rescale_bboxes(image, bboxes, labels, padding=10, percentile_threshold=5.0):
    """
    Crop background out of a medical image and rescale bounding boxes accordingly.
    
    This function finds the minimum bounding box that contains all foreground objects
    using percentile-based thresholding for CT images, crops the image to this region 
    with optional padding, and adjusts all bounding boxes to the new coordinate system.
    
    Args:
        image: SimpleITK image object (3D medical image, typically CT)
        bboxes: List of bounding boxes, each as [x_min, y_min, z_min, size_x, size_y, size_z]
        labels: List of labels corresponding to each bounding box
        padding: Integer padding to add around the cropped region (default: 10)
        percentile_threshold: Percentile threshold to determine foreground vs background (default: 5.0)
                             Lower values = more aggressive background removal
    
    Returns:
        tuple: (cropped_image, adjusted_bboxes, adjusted_labels, crop_offsets)
            - cropped_image: SimpleITK image object of the cropped region
            - adjusted_bboxes: List of bounding boxes adjusted to new coordinate system
            - adjusted_labels: List of labels (same as input, but filtered)
            - crop_offsets: Tuple of (x_offset, y_offset, z_offset) for reference
    """
    # Convert to numpy array for processing
    image_array = sitk.GetArrayFromImage(image)
    
    # Calculate percentile threshold for foreground detection
    threshold_value = np.percentile(image_array, percentile_threshold)
    threshold_value = 0
    
    
    # Create foreground mask using percentile threshold
    foreground_mask = image_array > threshold_value
    
    # Find all foreground pixels
    foreground_indices = np.nonzero(foreground_mask)
    
    if len(foreground_indices[0]) == 0:
        # No foreground found, return original image and boxes
        print("Warning: No foreground pixels found in image with threshold {:.2f}".format(threshold_value))
        return image, bboxes, labels, (0, 0, 0)
    
    # Get the bounding box of all foreground pixels
    z_min, z_max = np.min(foreground_indices[0]), np.max(foreground_indices[0])
    y_min, y_max = np.min(foreground_indices[1]), np.max(foreground_indices[1])
    x_min, x_max = np.min(foreground_indices[2]), np.max(foreground_indices[2])
    
    # Add padding, ensuring we don't go outside image bounds
    z_min = max(0, z_min - padding)
    y_min = max(0, y_min - padding)
    x_min = max(0, x_min - padding)
    z_max = min(image_array.shape[0] - 1, z_max + padding)
    y_max = min(image_array.shape[1] - 1, y_max + padding)
    x_max = min(image_array.shape[2] - 1, x_max + padding)
    
    # Crop the image
    cropped_array = image_array[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]
    
    # Create new SimpleITK image from cropped array
    cropped_image = sitk.GetImageFromArray(cropped_array)
    
    # Copy spatial information from original image
    original_spacing = image.GetSpacing()
    original_origin = image.GetOrigin()
    original_direction = image.GetDirection()
    
    # Calculate new origin based on crop offsets
    crop_offsets = (x_min, y_min, z_min)
    new_origin = [
        original_origin[0] + x_min * original_spacing[0],
        original_origin[1] + y_min * original_spacing[1],
        original_origin[2] + z_min * original_spacing[2]
    ]
    
    cropped_image.SetSpacing(original_spacing)
    cropped_image.SetOrigin(new_origin)
    cropped_image.SetDirection(original_direction)
    
    # Adjust bounding boxes to new coordinate system
    adjusted_bboxes = []
    adjusted_labels = []
    
    for i, bbox in enumerate(bboxes):
        # Convert bbox from [x_min, y_min, z_min, size_x, size_y, size_z] format
        # to [x_min, y_min, z_min, x_max, y_max, z_max] for easier processing
        x_min_bbox, y_min_bbox, z_min_bbox = bbox[0], bbox[1], bbox[2]
        x_max_bbox = x_min_bbox + bbox[3]
        y_max_bbox = y_min_bbox + bbox[4]
        z_max_bbox = z_min_bbox + bbox[5]
        
        # Check if bbox overlaps with cropped region
        if (x_max_bbox > x_min and x_min_bbox < x_max and
            y_max_bbox > y_min and y_min_bbox < y_max and
            z_max_bbox > z_min and z_min_bbox < z_max):
            
            # Clip bbox to cropped region
            new_x_min = max(x_min_bbox, x_min) - x_min
            new_y_min = max(y_min_bbox, y_min) - y_min
            new_z_min = max(z_min_bbox, z_min) - z_min
            new_x_max = min(x_max_bbox, x_max) - x_min
            new_y_max = min(y_max_bbox, y_max) - y_min
            new_z_max = min(z_max_bbox, z_max) - z_min
            
            # Convert back to [x_min, y_min, z_min, size_x, size_y, size_z] format
            adjusted_bbox = [
                float(new_x_min),
                float(new_y_min),
                float(new_z_min),
                float(new_x_max - new_x_min),
                float(new_y_max - new_y_min),
                float(new_z_max - new_z_min)
            ]
            
            # Only keep bboxes with positive sizes
            if all(size > 0 for size in adjusted_bbox[3:]):
                adjusted_bboxes.append(adjusted_bbox)
                adjusted_labels.append(labels[i])
    
    return cropped_image, adjusted_bboxes, adjusted_labels, crop_offsets




# new_image, new_bounding_boxes = sitk_image, bounding_boxes_og

new_image, new_bounding_boxes, adjusted_labels, crop_offsets = crop_background_and_rescale_bboxes(sitk_image, bounding_boxes_og, labels, padding=10, percentile_threshold=90.0)




new_size = (128, 128, 128)
new_image, new_bounding_boxes = resize_image_and_bboxes(new_image, new_bounding_boxes, new_size)





image = sitk.GetArrayFromImage(new_image)
bounding_boxes = new_bounding_boxes
slice = np.array([bounding_boxes[0][0] + 0.5*bounding_boxes[0][3], 
                 bounding_boxes[0][1] + 0.5*bounding_boxes[0][4] , 
                 bounding_boxes[0][2] + 0.5*bounding_boxes[0][5]]).astype(int)


plt.imshow(image[slice[2],:,:], cmap='gray')

for i, box in enumerate(bounding_boxes):
    plt.scatter(box[0], box[1], c='b')
    rect = patches.Rectangle((box[0], box[1]),
                                box[3],
                                box[4],
                                linewidth=1, edgecolor='r', facecolor='none')
    plt.gca().add_patch(rect)
    plt.text(box[0], box[1], int(labels[i]), fontsize=12, color='r')
plt.show()

# # axis 1
plt.imshow(image[:,slice[1],:], cmap='gray')
for i, box in enumerate(bounding_boxes):
    plt.scatter(box[0], box[2], c='b')
    rect = patches.Rectangle((box[0], box[2]),
                                box[3],
                                box[5],
                                linewidth=1, edgecolor='r', facecolor='none')
    plt.gca().add_patch(rect)
    plt.text(box[0], box[2], int(labels[i]), fontsize=12, color='r')
plt.show()


# # axis 2
plt.imshow(image[:,:,slice[0]], cmap='gray')
for i, box in enumerate(bounding_boxes):
    plt.scatter(box[1], box[2], c='b')
    rect = patches.Rectangle((box[1], box[2]),
                                box[4],
                                box[5],
                                linewidth=1, edgecolor='r', facecolor='none')
    plt.gca().add_patch(rect)
    plt.text(box[1], box[2], int(labels[i]), fontsize=12, color='r')
plt.show()



#%%
import json

data_bare = {
    "info": {
        "description": "bounding boxes of CTSpine1K dataset",
        "version": "1.0",
        "year": 2025,
        "contributor": "Lukas",
        "date_created": "2025/01/01"
    },
    "categories": [
        {
            "id": 1,
            "name": "C1",
            "supercategory": "cervical"
        },
        {
            "id": 2,
            "name": "C2",
            "supercategory": "cervical"
        }, 
        {
            "id": 3,
            "name": "C3",
            "supercategory": "cervical"
        },
        {
            "id": 4,
            "name": "C4",
            "supercategory": "cervical"
        },
        {
            "id": 5,
            "name": "C5",
            "supercategory": "cervical"
        },
        {
            "id": 6,
            "name": "C6",
            "supercategory": "cervical"
        },
        {
            "id": 7,
            "name": "C7",
            "supercategory": "cervical"
        },
        {
            "id": 8,
            "name": "T1",
            "supercategory": "thoraic"
        },
        {
            "id": 9,
            "name": "T2",
            "supercategory": "thoraic"
        },
        {
            "id": 10,
            "name": "T3",
            "supercategory": "thoraic"
        },
        {
            "id": 11,
            "name": "T4",
            "supercategory": "thoraic"
        },
        {
            "id": 12,
            "name": "T5",
            "supercategory": "thoraic"
        },
        {
            "id": 13,
            "name": "T6",
            "supercategory": "thoraic"
        },
        {
            "id": 14,
            "name": "T7",
            "supercategory": "thoraic"
        },
        {
            "id": 15,
            "name": "T8",
            "supercategory": "thoraic"
        },
        {
            "id": 16,
            "name": "T9",
            "supercategory": "thoraic"
        },
        {
            "id": 17,
            "name": "T10",
            "supercategory": "thoraic"
        },
        {
            "id": 18,
            "name": "T11",
            "supercategory": "thoraic"
        },
        {
            "id": 19,
            "name": "T12",
            "supercategory": "thoraic"
        },
        {
            "id": 20,
            "name": "T13",
            "supercategory": "thoraic"
        },
        {
            "id": 21,
            "name": "L1",
            "supercategory": "lumbar"
        },
        {
            "id": 22,
            "name": "L2",
            "supercategory": "lumbar"
        },
        {   
            "id": 23,
            "name": "L3",
            "supercategory": "lumbar"
        },
        {   
            "id": 24,
            "name": "L4",
            "supercategory": "lumbar"
        },
        {
            "id": 25,
            "name": "L5",
            "supercategory": "lumbar"
        },
        {
            "id": 26,
            "name": "L6",
            "supercategory": "lumbar"
        },
        
    ],
    "images": [],
    "annotations": [],
    
}
#%%
path_to_images = '/home/lukas/data/VerSe2020/01_training/'
path_to_save_binary = '/home/lukas/data/VerSe2020/binary_images_128x128x128/'

# Create directory if it doesn't exist
os.makedirs(path_to_save_binary, exist_ok=True)
data = data_bare.copy()
print(data)
id = 0
annotation_id = 0
for subfolder in os.listdir(path_to_images):
    for file in os.listdir(path_to_images + subfolder):
        if file.endswith('_seg.nii.gz'):
            id += 1
            print(file)
            segmentation_image = sitk.ReadImage(path_to_images  + subfolder + '/' + file)
            file_name = file.split('_seg')[0]
            original_image = sitk.ReadImage(path_to_images  + subfolder + '/' + file_name + '.nii.gz')


            image_path = "01_training/" + subfolder + '/' + file_name + '.nii.gz'
            binary_path = file_name + '.npy'

            bounding_boxes, labels = get_bounding_box_largest_island(segmentation_image)
            new_size = (128, 128, 128)
            new_image, new_bounding_boxes = resize_image_and_bboxes(original_image, bounding_boxes, new_size)
            new_image_array = sitk.GetArrayFromImage(new_image)
            np.save(path_to_save_binary + binary_path, new_image_array)


            temp_json = {
                "id": id,
                "file_name": image_path,
                "image_size": segmentation_image.GetSize(),
                "image_spacing": segmentation_image.GetSpacing(),
                "image_direction": segmentation_image.GetDirection(),
                "seg_path": subfolder + '/' + file,
                "binary_path": "binary_images_128x128x128/" + binary_path
                }

            data["images"].append(temp_json)

            for i, box in enumerate(new_bounding_boxes):
                annotation_id += 1
                temp_json = {
                    "id": annotation_id,
                    "image_id": id,
                    "category_id": labels[i],
                    "bbox": box,
                    "volume": box[3]*box[4]*box[5],
                    "iscrowd": 0
                }
                data["annotations"].append(temp_json)

path_to_images = '/home/lukas/data/VerSe2020/02_validation/'
for subfolder in os.listdir(path_to_images):
    for file in os.listdir(path_to_images + subfolder):
        if file.endswith('_seg.nii.gz'):
            id += 1
            print(file, id)
            segmentation_image = sitk.ReadImage(path_to_images  + subfolder + '/' + file)
            file_name = file.split('_seg')[0]

            image_path = "02_validation/" + subfolder + '/' + file_name + '.nii.gz'

            original_image = sitk.ReadImage(path_to_images  + subfolder + '/' + file_name + '.nii.gz')

            binary_path = file_name + '.npy'

            bounding_boxes, labels = get_bounding_box_largest_island(segmentation_image)
            new_size = (128, 128, 128)
            new_image, new_bounding_boxes = resize_image_and_bboxes(original_image, bounding_boxes, new_size)
            new_image_array = sitk.GetArrayFromImage(new_image)
            np.save(path_to_save_binary + binary_path, new_image_array)


            temp_json = {
                "id": id,
                "file_name": image_path,
                "image_size": segmentation_image.GetSize(),
                "image_spacing": segmentation_image.GetSpacing(),
                "image_direction": segmentation_image.GetDirection(),
                "seg_path": subfolder + '/' + file,
                "binary_path": "binary_images_128x128x128/" + binary_path
                }

            data["images"].append(temp_json)

            for i, box in enumerate(new_bounding_boxes):
                annotation_id += 1
                temp_json = {
                    "id": annotation_id,
                    "image_id": id,
                    "category_id": labels[i],
                    "bbox": box,
                    "volume": box[3]*box[4]*box[5],
                    "iscrowd": 0
                }
                data["annotations"].append(temp_json)


path_to_save = '/home/lukas/data/VerSe2020/annotations/'

with open(path_to_save + 'verse2020_train_binary_128x128x128.json', 'w') as outfile:
    json.dump(data, outfile, indent=4)
#%%
data = data_bare.copy()
print(data)
path_to_images = '/home/lukas/data/VerSe2020/03_test/'
id = 0
annotation_id = 0
for subfolder in os.listdir(path_to_images):
    for file in os.listdir(path_to_images + subfolder):
        if file.endswith('_seg.nii.gz'):
            id += 1
            print(file, id)
            segmentation_image = sitk.ReadImage(path_to_images  + subfolder + '/' + file)
            file_name = file.split('_seg')[0]
            image_path = '03_test/' + subfolder + '/' + file_name + '.nii.gz'

            original_image = sitk.ReadImage(path_to_images  + subfolder + '/' + file_name + '.nii.gz')

            binary_path = file_name + '.npy'

            bounding_boxes, labels = get_bounding_box_largest_island(segmentation_image)
            new_size = (128, 128, 128)
            new_image, new_bounding_boxes = resize_image_and_bboxes(original_image, bounding_boxes, new_size)
            new_image_array = sitk.GetArrayFromImage(new_image)
            np.save(path_to_save_binary + binary_path, new_image_array)

            temp_json = {
                "id": id,
                "file_name": image_path,
                "image_size": segmentation_image.GetSize(),
                "image_spacing": segmentation_image.GetSpacing(),
                "image_direction": segmentation_image.GetDirection(),
                "seg_path": subfolder + '/' + file,
                "binary_path": "binary_images_128x128x128/" + binary_path
                }

            data["images"].append(temp_json)

            for i, box in enumerate(new_bounding_boxes):
                annotation_id += 1
                temp_json = {
                    "id": annotation_id,
                    "image_id": id,
                    "category_id": labels[i],
                    "bbox": box,
                    "volume": box[3]*box[4]*box[5],
                    "iscrowd": 0
                }
                data["annotations"].append(temp_json)

path_to_save = '/home/lukas/data/VerSe2020/annotations/'

with open(path_to_save + 'verse2020_val_binary_128x128x128.json', 'w') as outfile:
    json.dump(data, outfile, indent=4)

